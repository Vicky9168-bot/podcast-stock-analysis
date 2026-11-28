from datetime import date
from types import SimpleNamespace

import pytest

import core.analyzer as analyzer_module
from core.analyzer import AnalyzeError
from core.config import Settings
from core.transcriber import Transcriber
from models.analysis_data import AnalysisResult, MentionedStock
from models.stock_card_data import StockCard
from models.transcript_data import Transcript
from models.video_data import ChannelMode, VideoInfo
from services.learning_service import (
    ChannelModeRequired,
    LearningError,
    LearningService,
    create_learning_service,
)
from services.storage import Storage
from services.youtube_service import YoutubeError

URL = "https://www.youtube.com/watch?v=abc123"


def video(channel="股癌 Gooaye", video_id="abc123"):
    return VideoInfo(
        video_id=video_id, title="EP600", channel=channel, upload_date=date(2026, 11, 27), url=URL
    )


def analysis(stocks=("台積電", "國泰金")):
    return AnalysisResult.model_validate(
        {
            "headline": "盤勢整理",
            "summary": ["一", "二", "三"],
            "market_overview": {"headline": "收斂", "points": ["甲", "乙"]},
            "macro_views": [{"title": "Fed", "detail": "觀望"}, {"title": "匯率", "detail": "貶值"}],
            "industry_trends": [{"title": "AI", "detail": "強"}, {"title": "記憶體", "detail": "回升"}],
            "risks": ["風險一", "風險二"],
            "mentioned_stocks": [{"name": name} for name in stocks],
        }
    )


# ---------------------------------------------------------------- fakes
class FakeYoutube:
    """Writes <video_id>.m4a like the real service and reuses an existing file."""

    def __init__(self, info=None, fetch_error=None, download_errors=()):
        self.info = info or video()
        self.fetch_error = fetch_error
        self.download_errors = list(download_errors)
        self.fetch_calls = []
        self.downloaded = []  # a file counts as downloaded only when it did not exist yet

    def fetch_info(self, url):
        self.fetch_calls.append(url)
        if self.fetch_error:
            raise self.fetch_error
        return self.info

    def download_audio(self, info, audio_dir):
        audio_dir.mkdir(parents=True, exist_ok=True)
        path = audio_dir / f"{info.video_id}.m4a"
        if not path.exists():
            if self.download_errors:
                raise self.download_errors.pop(0)
            path.write_bytes(b"audio")
            self.downloaded.append(path.name)
        return path


class FakeWhisper:
    """Stands in for the faster-whisper model that the real Transcriber drives."""

    def __init__(self, failures=()):
        self.failures = list(failures)
        self.calls = 0

    def transcribe(self, path, **kwargs):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        segments = [SimpleNamespace(start=0.0, end=5.0, text="今天聊台積電")]
        return iter(segments), SimpleNamespace(language="zh", duration=5.0)


class FakeAnalyzer:
    def __init__(self, result=None, errors=()):
        self.result = result or analysis()
        self.errors = list(errors)
        self.calls = []

    def analyze(self, transcript, info=None):
        self.calls.append((transcript, info))
        if self.errors:
            raise self.errors.pop(0)
        return self.result


class FakeCardBuilder:
    def __init__(self, errors_after_emitting=()):
        self.errors = list(errors_after_emitting)
        self.calls = []

    def build_cards(self, mentions, on_update=None):
        self.calls.append(list(mentions))
        cards = [StockCard(mention=mention, status="context_only") for mention in mentions]
        failing = bool(self.errors)
        # A run that fails leaves one more card behind than a successful run would.
        leftover = [StockCard(mention=MentionedStock(name="多出來的"), status="context_only")] if failing else []
        for index, card in enumerate(cards + leftover):
            on_update(index, card)
        if failing:
            raise self.errors.pop(0)
        return cards


class InlineExecutor:
    """Runs the work immediately, in the caller's thread."""

    def submit(self, fn, *args):
        fn(*args)


class DeferredExecutor:
    def __init__(self):
        self.tasks = []

    def submit(self, fn, *args):
        self.tasks.append((fn, args))

    def run_all(self):
        tasks, self.tasks = self.tasks, []
        for fn, args in tasks:
            fn(*args)


class Rig:
    def __init__(self, tmp_path, youtube=None, whisper=None, analyzer=None, builder=None, executor=None):
        self.storage = Storage(":memory:")
        self.youtube = youtube or FakeYoutube()
        self.whisper = whisper or FakeWhisper()
        self.analyzer = analyzer or FakeAnalyzer()
        self.builder = builder or FakeCardBuilder()
        self.executor = executor or InlineExecutor()
        self.output_dir = tmp_path / "output"
        self.service = LearningService(
            storage=self.storage,
            youtube=self.youtube,
            transcriber=Transcriber("medium", model_factory=lambda name: self.whisper),
            analyzer=self.analyzer,
            card_builder=self.builder,
            output_dir=self.output_dir,
            executor=self.executor,
        )

    def job(self, job_id):
        return self.storage.get_job(job_id)

    def states(self, job_id):
        return {step: record.state for step, record in self.job(job_id).steps.items()}


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_storage_and_output_dir_are_exposed_for_the_api(rig):
    assert rig.service.storage is rig.storage
    assert rig.service.output_dir == rig.output_dir


# ---------------------------------------------------------------- the full run
def test_stock_channel_runs_every_step_and_records_outputs(rig):
    job_id = rig.service.submit(URL)

    assert rig.states(job_id) == {
        "download": "done",
        "transcribe": "done",
        "analyze": "done",
        "stocks": "done",
        "slides": "skipped",
    }
    assert rig.job(job_id).status == "done"

    episode = rig.storage.get_episode("abc123")
    assert episode.headline == "盤勢整理"
    assert episode.transcript_path == "transcripts/abc123.json"
    assert episode.analysis_path == "analysis/abc123.json"
    assert Transcript.model_validate_json((rig.output_dir / episode.transcript_path).read_text(encoding="utf-8")).segments
    saved = AnalysisResult.model_validate_json((rig.output_dir / episode.analysis_path).read_text(encoding="utf-8"))
    assert saved == rig.analyzer.result


def test_cards_are_built_from_the_analysis_and_saved_as_they_update(rig):
    rig.service.submit(URL)
    assert [m.name for m in rig.builder.calls[0]] == ["台積電", "國泰金"]
    assert [card.mention.name for card in rig.storage.list_cards("abc123")] == ["台積電", "國泰金"]


def test_the_analyzer_receives_the_transcript_and_the_video_info(rig):
    rig.service.submit(URL)
    transcript, info = rig.analyzer.calls[0]
    assert "今天聊台積電" in transcript.to_text()
    assert info.title == "EP600"


def test_summary_only_channel_skips_the_stock_step(tmp_path):
    rig = Rig(tmp_path, youtube=FakeYoutube(video(channel="游庭皓的財經皓角")))
    job_id = rig.service.submit(URL)
    assert rig.states(job_id)["stocks"] == "skipped"
    assert rig.job(job_id).status == "done"
    assert rig.builder.calls == []
    assert rig.storage.list_cards("abc123") == []


def test_episode_without_stocks_is_still_done(tmp_path):
    rig = Rig(tmp_path, analyzer=FakeAnalyzer(analysis(stocks=())))
    job_id = rig.service.submit(URL)
    assert rig.states(job_id)["stocks"] == "done"
    assert rig.storage.list_cards("abc123") == []


# ---------------------------------------------------------------- starting a job
def test_unrecognised_channel_asks_the_user_to_choose_and_saves_nothing(tmp_path):
    rig = Rig(tmp_path, youtube=FakeYoutube(video(channel="某個頻道")))
    with pytest.raises(ChannelModeRequired):
        rig.service.submit(URL)
    assert rig.storage.get_episode("abc123") is None


def test_the_users_channel_choice_is_used_and_saved(tmp_path):
    rig = Rig(tmp_path, youtube=FakeYoutube(video(channel="某個頻道")))
    job_id = rig.service.submit(URL, channel_mode=ChannelMode.SUMMARY_ONLY)
    assert rig.storage.get_episode("abc123").channel_mode == ChannelMode.SUMMARY_ONLY
    assert rig.states(job_id)["stocks"] == "skipped"


def test_an_unusable_video_fails_immediately_and_saves_nothing(tmp_path):
    rig = Rig(tmp_path, youtube=FakeYoutube(fetch_error=YoutubeError("Private video")))
    with pytest.raises(YoutubeError, match="Private video"):
        rig.service.submit(URL)
    assert rig.storage.list_episodes() == []


def test_submit_returns_before_the_work_is_done(tmp_path):
    rig = Rig(tmp_path, executor=DeferredExecutor())
    job_id = rig.service.submit(URL)
    assert rig.job(job_id).status == "pending"
    assert set(rig.states(job_id).values()) == {"pending"}
    assert rig.youtube.downloaded == []

    rig.executor.run_all()
    assert rig.job(job_id).status == "done"


def test_submitting_the_same_video_again_returns_the_existing_job(rig):
    first = rig.service.submit(URL)
    second = rig.service.submit(URL)
    assert second == first
    assert len(rig.analyzer.calls) == 1  # nothing was analysed twice


# ---------------------------------------------------------------- failures and retry
def test_download_failure_stops_the_job_with_the_reason(tmp_path):
    rig = Rig(tmp_path, youtube=FakeYoutube(download_errors=[YoutubeError("HTTP 403")]))
    job_id = rig.service.submit(URL)
    job = rig.job(job_id)
    assert job.status == "failed"
    assert job.steps["download"].state == "failed"
    assert job.steps["download"].error == "HTTP 403"
    assert [job.steps[s].state for s in ("transcribe", "analyze", "stocks", "slides")] == ["pending"] * 4
    assert rig.whisper.calls == 0


def test_transcription_failure_keeps_the_audio_and_retry_does_not_download_again(tmp_path):
    rig = Rig(tmp_path, whisper=FakeWhisper(failures=[RuntimeError("out of memory")]))
    job_id = rig.service.submit(URL)
    job = rig.job(job_id)
    assert job.steps["download"].state == "done"
    assert job.steps["transcribe"].state == "failed"
    assert "out of memory" in job.steps["transcribe"].error

    rig.service.retry(job_id)
    assert rig.job(job_id).status == "done"
    assert rig.youtube.downloaded == ["abc123.m4a"]  # downloaded once, not again


def test_analysis_failure_retries_from_analyze_without_transcribing_again(tmp_path):
    rig = Rig(tmp_path, analyzer=FakeAnalyzer(errors=[AnalyzeError("The reply did not match")]))
    job_id = rig.service.submit(URL)
    assert rig.states(job_id)["analyze"] == "failed"
    assert rig.states(job_id)["stocks"] == "pending"

    rig.service.retry(job_id)
    assert rig.job(job_id).status == "done"
    assert rig.whisper.calls == 1
    assert len(rig.analyzer.calls) == 2
    assert len(rig.builder.calls) == 1


def test_a_retried_stock_step_starts_from_clean_cards(tmp_path):
    rig = Rig(tmp_path, builder=FakeCardBuilder(errors_after_emitting=[RuntimeError("boom")]))
    job_id = rig.service.submit(URL)
    assert rig.states(job_id)["stocks"] == "failed"
    assert len(rig.storage.list_cards("abc123")) == 3  # the half-built run left an extra card

    rig.service.retry(job_id)
    assert rig.job(job_id).status == "done"
    assert [card.mention.name for card in rig.storage.list_cards("abc123")] == ["台積電", "國泰金"]


def test_the_error_is_cleared_when_the_step_succeeds_on_retry(tmp_path):
    rig = Rig(tmp_path, analyzer=FakeAnalyzer(errors=[AnalyzeError("bad format")]))
    job_id = rig.service.submit(URL)
    rig.service.retry(job_id)
    assert rig.job(job_id).steps["analyze"].error is None


def test_submitting_a_failed_video_again_retries_it(tmp_path):
    rig = Rig(tmp_path, analyzer=FakeAnalyzer(errors=[AnalyzeError("bad format")]))
    first = rig.service.submit(URL)
    assert rig.job(first).status == "failed"
    second = rig.service.submit(URL)
    assert second == first
    assert rig.job(first).status == "done"


def test_an_unexpected_error_fails_the_step_instead_of_killing_the_worker(tmp_path):
    rig = Rig(tmp_path, analyzer=FakeAnalyzer(errors=[ZeroDivisionError("division by zero")]))
    job_id = rig.service.submit(URL)  # does not raise
    assert rig.job(job_id).steps["analyze"].error == "division by zero"


def test_an_error_without_a_message_falls_back_to_its_type(tmp_path):
    rig = Rig(tmp_path, analyzer=FakeAnalyzer(errors=[KeyError()]))
    job_id = rig.service.submit(URL)
    assert rig.job(job_id).steps["analyze"].error == "KeyError"


def test_analyze_without_a_recorded_transcript_explains_what_is_missing(rig):
    rig.storage.save_episode(video(), ChannelMode.STOCK_ANALYSIS)
    job_id = rig.storage.create_job("abc123")
    rig.storage.update_step(job_id, "download", "done")
    rig.storage.update_step(job_id, "transcribe", "done")  # marked done, but nothing was recorded
    rig.service.run_job(job_id)
    assert "transcript of abc123 has not been produced" in rig.job(job_id).steps["analyze"].error


# ---------------------------------------------------------------- retry rules
def test_only_failed_jobs_can_be_retried(rig):
    job_id = rig.service.submit(URL)  # finishes as done
    with pytest.raises(LearningError, match="failed"):
        rig.service.retry(job_id)


def test_retrying_an_unknown_job_is_an_error(rig):
    with pytest.raises(LearningError, match="Unknown job"):
        rig.service.retry(999)


def test_a_second_retry_is_refused_while_the_first_is_queued(tmp_path):
    rig = Rig(tmp_path, analyzer=FakeAnalyzer(errors=[AnalyzeError("bad format")]), executor=DeferredExecutor())
    job_id = rig.service.submit(URL)
    rig.executor.run_all()
    assert rig.job(job_id).status == "failed"

    rig.service.retry(job_id)
    with pytest.raises(LearningError):
        rig.service.retry(job_id)  # the failed step was reset, so the job is no longer failed
    rig.executor.run_all()
    assert rig.job(job_id).status == "done"
    assert len(rig.analyzer.calls) == 2


# ---------------------------------------------------------------- background worker and wiring
def test_default_worker_runs_the_job_in_the_background(tmp_path):
    rig = Rig(tmp_path)
    service = LearningService(
        storage=rig.storage,
        youtube=rig.youtube,
        transcriber=Transcriber("medium", model_factory=lambda name: rig.whisper),
        analyzer=rig.analyzer,
        card_builder=rig.builder,
        output_dir=rig.output_dir,
    )
    job_id = service.submit(URL)
    service.shutdown()  # waits for the queued job
    assert rig.job(job_id).status == "done"


def test_create_learning_service_wires_the_real_components(tmp_path, monkeypatch):
    monkeypatch.setattr(analyzer_module.anthropic, "Anthropic", lambda **kwargs: object())
    settings = Settings(anthropic_api_key="sk-ant-test", output_dir=tmp_path / "out")
    service = create_learning_service(settings)
    try:
        assert isinstance(service, LearningService)
        assert (tmp_path / "out" / "stock_podcast.db").exists()
    finally:
        service.shutdown()
