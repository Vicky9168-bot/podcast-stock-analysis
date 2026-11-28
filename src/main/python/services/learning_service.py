"""Runs one episode through the five-step pipeline and records progress in storage.

Steps: download, transcribe, analyze, stocks, slides. Jobs run on a single background worker, one
at a time, because transcription is heavy. Every step reads its input back from disk and writes its
output to disk, so a failed job resumes at the first unfinished step. ``slides`` belongs to a
later phase and is always skipped for now.
"""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from core.analyzer import Analyzer, create_analyzer
from core.config import Settings
from core.stock_cards import CardBuilder, create_card_builder
from core.transcriber import Transcriber
from models.analysis_data import AnalysisResult
from models.stock_card_data import StockCard
from models.transcript_data import Transcript
from models.video_data import ChannelMode
from providers.twse import TwseProvider
from services.storage import STEPS, Storage, StepState
from services.youtube_service import YoutubeService

logger = logging.getLogger(__name__)

AUDIO_DIR = "audio"
TRANSCRIPT_DIR = "transcripts"
ANALYSIS_DIR = "analysis"
CACHE_DIR = "temp"
DB_NAME = "stock_podcast.db"


class LearningError(Exception):
    """Raised when a request cannot be started or retried."""


class ChannelModeRequired(LearningError):
    """The channel is not recognised; the user must pick how deep the analysis goes."""


class Executor(Protocol):
    def submit(self, fn: Callable[..., Any], *args: Any) -> Any: ...


class LearningService:
    def __init__(
        self,
        storage: Storage,
        youtube: YoutubeService,
        transcriber: Transcriber,
        analyzer: Analyzer,
        card_builder: CardBuilder,
        output_dir: Path,
        executor: Executor | None = None,
    ):
        self._storage = storage
        self._youtube = youtube
        self._transcriber = transcriber
        self._analyzer = analyzer
        self._card_builder = card_builder
        self._output_dir = output_dir
        # One worker: jobs queue up and run one at a time.
        self._executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="learning")
        self._runners: dict[str, Callable[[str], StepState]] = {
            "download": self._download,
            "transcribe": self._transcribe,
            "analyze": self._analyze,
            "stocks": self._stocks,
            "slides": self._slides,
        }

    @property
    def storage(self) -> Storage:
        return self._storage

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    # ------------------------------------------------------------------ starting work
    def submit(self, url: str, channel_mode: ChannelMode | None = None) -> int:
        """Start a job for a video and return its id. Raises right away if the video is unusable.

        One job per episode: submitting a video again returns its existing job, and retries it
        when that job had failed.
        """
        info = self._youtube.fetch_info(url)  # raises YoutubeError for private, live or invalid videos

        existing = self._storage.latest_job_id(info.video_id)
        if existing is not None:
            if self._storage.get_job(existing).status == "failed":
                self.retry(existing)
            return existing

        mode = channel_mode or info.channel_mode
        if mode == ChannelMode.UNKNOWN:
            raise ChannelModeRequired(
                f"The channel {info.channel!r} is not recognised; choose how deep the analysis should go."
            )
        self._storage.save_episode(info, mode)
        job_id = self._storage.create_job(info.video_id)
        self._executor.submit(self.run_job, job_id)
        return job_id

    def retry(self, job_id: int) -> None:
        """Run a failed job again from its first unfinished step."""
        job = self._storage.get_job(job_id)
        if job is None:
            raise LearningError(f"Unknown job: {job_id}")
        if job.status != "failed":
            raise LearningError(f"Only a failed job can be retried; job {job_id} is {job.status}.")
        for step, record in job.steps.items():
            if record.state == "failed":
                self._storage.update_step(job_id, step, "pending")  # also blocks a second retry
        self._executor.submit(self.run_job, job_id)

    def shutdown(self) -> None:
        """Wait for the running job to finish, then stop the worker."""
        shutdown = getattr(self._executor, "shutdown", None)
        if shutdown:
            shutdown(wait=True)

    # ------------------------------------------------------------------ running a job
    def run_job(self, job_id: int) -> None:
        """Run every unfinished step in order; stop at the first failure."""
        job = self._storage.get_job(job_id)
        if job is None:
            raise LearningError(f"Unknown job: {job_id}")

        for step in STEPS:
            if job.steps[step].state in ("done", "skipped"):
                continue
            self._storage.update_step(job_id, step, "running")
            try:
                outcome = self._runners[step](job.video_id)
            except Exception as exc:  # noqa: BLE001 - any failure must end up on the step, not kill the worker
                logger.exception("Step %s failed for %s", step, job.video_id)
                self._storage.update_step(job_id, step, "failed", error=str(exc) or type(exc).__name__)
                return
            self._storage.update_step(job_id, step, outcome)

    # ------------------------------------------------------------------ the steps
    def _download(self, video_id: str) -> StepState:
        self._youtube.download_audio(self._info(video_id), self._output_dir / AUDIO_DIR)
        return "done"

    def _transcribe(self, video_id: str) -> StepState:
        # The download is cached, so this only returns the path unless the file was removed.
        audio = self._youtube.download_audio(self._info(video_id), self._output_dir / AUDIO_DIR)
        transcripts_dir = self._output_dir / TRANSCRIPT_DIR
        self._transcriber.transcribe(audio, transcripts_dir)
        self._storage.update_episode_outputs(
            video_id, transcript_path=(transcripts_dir / f"{audio.stem}.json").relative_to(self._output_dir)
        )
        return "done"

    def _analyze(self, video_id: str) -> StepState:
        transcript = Transcript.model_validate_json(self._read_output(video_id, "transcript_path"))
        result = self._analyzer.analyze(transcript, self._info(video_id))
        path = self._output_dir / ANALYSIS_DIR / f"{video_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        self._storage.update_episode_outputs(
            video_id, headline=result.headline, analysis_path=path.relative_to(self._output_dir)
        )
        return "done"

    def _stocks(self, video_id: str) -> StepState:
        if self._storage.get_episode(video_id).channel_mode != ChannelMode.STOCK_ANALYSIS:
            return "skipped"
        analysis = AnalysisResult.model_validate_json(self._read_output(video_id, "analysis_path"))
        self._storage.replace_cards(video_id, [])  # a retry starts from clean cards

        def save(index: int, card: StockCard) -> None:
            self._storage.upsert_card(video_id, index, card)

        self._card_builder.build_cards(analysis.mentioned_stocks, on_update=save)
        return "done"

    @staticmethod
    def _slides(video_id: str) -> StepState:
        return "skipped"  # the PPT belongs to a later phase

    # ------------------------------------------------------------------ helpers
    def _info(self, video_id: str):
        return self._storage.get_episode(video_id).info

    def _read_output(self, video_id: str, field: str) -> str:
        relative = getattr(self._storage.get_episode(video_id), field)
        if not relative:
            raise LearningError(f"The {field.replace('_path', '')} of {video_id} has not been produced yet.")
        return (self._output_dir / relative).read_text(encoding="utf-8")


def create_learning_service(settings: Settings) -> LearningService:
    """Wire the real components together from the settings."""
    output_dir = settings.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    provider = TwseProvider(cache_dir=output_dir / CACHE_DIR)
    return LearningService(
        storage=Storage(output_dir / DB_NAME),
        youtube=YoutubeService(),
        transcriber=Transcriber(settings.whisper_model),
        analyzer=create_analyzer(settings),
        card_builder=create_card_builder(settings, provider),
        output_dir=output_dir,
    )
