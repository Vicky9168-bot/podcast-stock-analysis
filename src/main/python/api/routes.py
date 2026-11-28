"""HTTP endpoints. Thin on purpose: validate input, map errors, read results.

The work itself lives in ``LearningService``. Errors come back as
``{"detail": {"code": ..., "message": ...}}`` so the page can react to the code and show the message.
"""

import logging
from datetime import date
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

from models.analysis_data import AnalysisResult
from models.stock_card_data import StockCard
from models.transcript_data import Transcript
from models.video_data import ChannelMode
from services.learning_service import ChannelModeRequired, LearningError, LearningService
from services.storage import EpisodeRecord, JobRecord, JobStatus
from services.youtube_service import YoutubeError

logger = logging.getLogger(__name__)

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
# What the user may pick when the channel is not recognised (see design doc section 4).
CHANNEL_CHOICES = [ChannelMode.SUMMARY_ONLY.value, ChannelMode.STOCK_ANALYSIS.value]

T = TypeVar("T", bound=BaseModel)


class SubmitRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)
    channel_mode: ChannelMode | None = None


class SubmitResponse(BaseModel):
    job_id: int
    video_id: str


class EpisodeSummary(BaseModel):
    video_id: str
    title: str
    channel: str
    upload_date: date | None
    channel_mode: ChannelMode
    headline: str | None
    job_status: JobStatus | None


class EpisodeDetail(BaseModel):
    """Everything the page needs to draw one episode; polled while the job runs."""

    video_id: str
    title: str
    channel: str
    url: str
    upload_date: date | None
    duration_seconds: int | None
    channel_mode: ChannelMode
    headline: str | None
    job: JobRecord | None
    analysis: AnalysisResult | None
    cards: list[StockCard]


def _error(status: int, code: str, message: str, **extra) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message, **extra})


def _is_youtube_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    return parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in YOUTUBE_HOSTS


def _read_model(path: Path, model: type[T]) -> T | None:
    """Read a saved JSON output; None if it is missing or no longer valid."""
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None


def create_router(service: LearningService) -> APIRouter:
    router = APIRouter(prefix="/api")
    storage = service.storage

    def latest_job(video_id: str) -> JobRecord | None:
        job_id = storage.latest_job_id(video_id)
        return storage.get_job(job_id) if job_id is not None else None

    def require_episode(video_id: str) -> EpisodeRecord:
        episode = storage.get_episode(video_id)
        if episode is None:
            raise _error(404, "episode_not_found", f"找不到這一集：{video_id}")
        return episode

    # def, not async def: submitting reads the video's metadata, which blocks for a few seconds
    @router.post("/episodes", status_code=202, response_model=SubmitResponse)
    def submit_episode(request: SubmitRequest) -> SubmitResponse:
        if not _is_youtube_url(request.url):
            raise _error(422, "invalid_url", "請貼上 YouTube 影片連結（youtube.com 或 youtu.be）")
        try:
            job_id = service.submit(request.url.strip(), request.channel_mode)
        except ChannelModeRequired as exc:
            raise _error(422, "channel_mode_required", str(exc), choices=CHANNEL_CHOICES) from exc
        except YoutubeError as exc:
            raise _error(400, "video_unavailable", str(exc)) from exc
        except LearningError as exc:
            raise _error(400, "cannot_start", str(exc)) from exc
        return SubmitResponse(job_id=job_id, video_id=storage.get_job(job_id).video_id)

    @router.get("/episodes", response_model=list[EpisodeSummary])
    def list_episodes(channel_mode: ChannelMode | None = Query(default=None)) -> list[EpisodeSummary]:
        summaries = []
        for episode in storage.list_episodes(channel_mode):
            job = latest_job(episode.info.video_id)
            summaries.append(
                EpisodeSummary(
                    video_id=episode.info.video_id,
                    title=episode.info.title,
                    channel=episode.info.channel,
                    upload_date=episode.info.upload_date,
                    channel_mode=episode.channel_mode,
                    headline=episode.headline,
                    job_status=job.status if job else None,
                )
            )
        return summaries

    @router.get("/episodes/{video_id}", response_model=EpisodeDetail)
    def get_episode(video_id: str) -> EpisodeDetail:
        episode = require_episode(video_id)
        analysis = (
            _read_model(service.output_dir / episode.analysis_path, AnalysisResult)
            if episode.analysis_path
            else None
        )
        return EpisodeDetail(
            video_id=video_id,
            title=episode.info.title,
            channel=episode.info.channel,
            url=episode.info.url,
            upload_date=episode.info.upload_date,
            duration_seconds=episode.info.duration_seconds,
            channel_mode=episode.channel_mode,
            headline=episode.headline,
            job=latest_job(video_id),
            analysis=analysis,
            cards=storage.list_cards(video_id),
        )

    # Separate from the episode: a long episode's transcript is large and the page polls the episode.
    @router.get("/episodes/{video_id}/transcript", response_model=Transcript)
    def get_transcript(video_id: str) -> Transcript:
        episode = require_episode(video_id)
        transcript = (
            _read_model(service.output_dir / episode.transcript_path, Transcript)
            if episode.transcript_path
            else None
        )
        if transcript is None:
            raise _error(404, "transcript_not_ready", "逐字稿還沒有產生，或檔案無法讀取")
        return transcript

    @router.post("/jobs/{job_id}/retry", status_code=202, response_model=JobRecord)
    def retry_job(job_id: int) -> JobRecord:
        job = storage.get_job(job_id)
        if job is None:
            raise _error(404, "job_not_found", f"找不到任務：{job_id}")
        if job.status != "failed":
            raise _error(409, "job_not_failed", "只有失敗的任務可以重試")
        try:
            service.retry(job_id)
        except LearningError as exc:
            raise _error(409, "job_not_failed", str(exc)) from exc
        return storage.get_job(job_id)

    return router
