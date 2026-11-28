from datetime import date

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from models.analysis_data import AnalysisResult
from models.stock_card_data import StockCard
from models.transcript_data import Transcript, TranscriptSegment
from models.video_data import ChannelMode, VideoInfo
from services.learning_service import ChannelModeRequired, LearningError
from services.storage import Storage
from services.youtube_service import YoutubeError

URL = "https://www.youtube.com/watch?v=abc123"


def video(video_id="abc123", channel="股癌 Gooaye", upload=date(2026, 11, 27)):
    return VideoInfo(
        video_id=video_id, title=f"EP {video_id}", channel=channel, upload_date=upload,
        duration_seconds=3600, url=f"https://www.youtube.com/watch?v={video_id}",
    )


def analysis():
    return AnalysisResult.model_validate(
        {
            "headline": "盤勢整理",
            "summary": ["一", "二", "三"],
            "market_overview": {"headline": "收斂", "points": ["甲", "乙"]},
            "macro_views": [{"title": "Fed", "detail": "觀望"}, {"title": "匯率", "detail": "貶值"}],
            "industry_trends": [{"title": "AI", "detail": "強"}, {"title": "記憶體", "detail": "回升"}],
            "risks": ["風險一", "風險二"],
            "mentioned_stocks": [{"name": "台積電"}],
        }
    )


class StubService:
    """The parts of LearningService the routes use. Submitting creates an episode and a job."""

    def __init__(self, storage, output_dir):
        self.storage = storage
        self.output_dir = output_dir
        self.submitted = []
        self.retried = []
        self.shut_down = False
        self.submit_error = None
        self.retry_error = None

    def submit(self, url, channel_mode=None):
        self.submitted.append((url, channel_mode))
        if self.submit_error:
            raise self.submit_error
        info = video()
        self.storage.save_episode(info, channel_mode or ChannelMode.STOCK_ANALYSIS)
        return self.storage.create_job(info.video_id)

    def retry(self, job_id):
        self.retried.append(job_id)
        if self.retry_error:
            raise self.retry_error

    def shutdown(self):
        self.shut_down = True


@pytest.fixture
def stub(tmp_path):
    return StubService(Storage(":memory:"), tmp_path / "output")


@pytest.fixture
def client(stub):
    with TestClient(create_app(stub)) as test_client:
        yield test_client


def error_of(response):
    return response.json()["detail"]


def save_finished_episode(stub, info=None):
    """An episode whose outputs are on disk, with one card."""
    info = info or video()
    stub.storage.save_episode(info, ChannelMode.STOCK_ANALYSIS)
    transcript = Transcript(
        audio_name="abc123.m4a", model="medium", language="zh", duration_seconds=5.0,
        segments=[TranscriptSegment(start=0.0, end=5.0, text="今天聊台積電")],
    )
    (stub.output_dir / "transcripts").mkdir(parents=True, exist_ok=True)
    (stub.output_dir / "analysis").mkdir(parents=True, exist_ok=True)
    (stub.output_dir / "transcripts" / f"{info.video_id}.json").write_text(transcript.model_dump_json(), encoding="utf-8")
    (stub.output_dir / "analysis" / f"{info.video_id}.json").write_text(analysis().model_dump_json(), encoding="utf-8")
    stub.storage.update_episode_outputs(
        info.video_id, headline="盤勢整理",
        transcript_path=f"transcripts/{info.video_id}.json", analysis_path=f"analysis/{info.video_id}.json",
    )
    stub.storage.replace_cards(info.video_id, [StockCard(mention={"name": "台積電"}, status="context_only")])
    return stub.storage.create_job(info.video_id)


# ---------------------------------------------------------------- submitting
def test_submit_starts_a_job_and_returns_its_ids(client, stub):
    response = client.post("/api/episodes", json={"url": URL})
    assert response.status_code == 202
    assert response.json() == {"job_id": 1, "video_id": "abc123"}
    assert stub.submitted == [(URL, None)]


def test_submit_passes_the_chosen_channel_mode(client, stub):
    client.post("/api/episodes", json={"url": URL, "channel_mode": "summary_only"})
    assert stub.submitted == [(URL, ChannelMode.SUMMARY_ONLY)]


def test_submit_trims_the_url(client, stub):
    client.post("/api/episodes", json={"url": f"  {URL}  "})
    assert stub.submitted[0][0] == URL


@pytest.mark.parametrize(
    "url",
    [
        "https://youtu.be/abc123",
        "https://m.youtube.com/watch?v=abc123",
        "http://www.youtube.com/watch?v=abc123",
        "https://YouTube.com/watch?v=abc123",
    ],
)
def test_youtube_links_are_accepted(client, url):
    assert client.post("/api/episodes", json={"url": url}).status_code == 202


@pytest.mark.parametrize(
    "url",
    [
        "https://vimeo.com/123",
        "https://evil.example/youtube.com/watch?v=1",
        "https://www.youtube.com.evil.example/watch?v=1",
        "file:///etc/passwd",
        "ftp://youtube.com/x",
        "not a url",
    ],
)
def test_other_links_are_rejected_without_calling_the_service(client, stub, url):
    response = client.post("/api/episodes", json={"url": url})
    assert response.status_code == 422
    assert error_of(response)["code"] == "invalid_url"
    assert stub.submitted == []


def test_missing_or_empty_url_is_a_validation_error(client):
    assert client.post("/api/episodes", json={}).status_code == 422
    assert client.post("/api/episodes", json={"url": ""}).status_code == 422


def test_unknown_channel_mode_value_is_rejected(client):
    assert client.post("/api/episodes", json={"url": URL, "channel_mode": "everything"}).status_code == 422


def test_unrecognised_channel_asks_the_page_to_offer_a_choice(client, stub):
    stub.submit_error = ChannelModeRequired("The channel is not recognised")
    response = client.post("/api/episodes", json={"url": URL})
    assert response.status_code == 422
    detail = error_of(response)
    assert detail["code"] == "channel_mode_required"
    assert detail["choices"] == ["summary_only", "stock_analysis"]


def test_an_unusable_video_reports_the_reason(client, stub):
    stub.submit_error = YoutubeError("Private video")
    response = client.post("/api/episodes", json={"url": URL})
    assert response.status_code == 400
    assert error_of(response) == {"code": "video_unavailable", "message": "Private video"}


def test_other_start_failures_are_reported(client, stub):
    stub.submit_error = LearningError("something else")
    response = client.post("/api/episodes", json={"url": URL})
    assert response.status_code == 400
    assert error_of(response)["code"] == "cannot_start"


# ---------------------------------------------------------------- listing
def test_empty_history(client):
    assert client.get("/api/episodes").json() == []


def test_history_lists_newest_first_with_job_status(client, stub):
    stub.storage.save_episode(video("old", upload=date(2026, 11, 1)), ChannelMode.STOCK_ANALYSIS)
    stub.storage.save_episode(video("new", upload=date(2026, 11, 27)), ChannelMode.STOCK_ANALYSIS)
    job_id = stub.storage.create_job("new")
    stub.storage.update_step(job_id, "download", "running")
    stub.storage.update_episode_outputs("new", headline="盤勢整理")

    items = client.get("/api/episodes").json()
    assert [item["video_id"] for item in items] == ["new", "old"]
    assert items[0]["headline"] == "盤勢整理"
    assert items[0]["job_status"] == "running"
    assert items[1]["job_status"] is None
    assert items[0]["upload_date"] == "2026-11-27"
    assert items[0]["channel_mode"] == "stock_analysis"


def test_history_can_be_filtered_by_channel_mode(client, stub):
    stub.storage.save_episode(video("a"), ChannelMode.STOCK_ANALYSIS)
    stub.storage.save_episode(video("b"), ChannelMode.SUMMARY_ONLY)
    items = client.get("/api/episodes", params={"channel_mode": "summary_only"}).json()
    assert [item["video_id"] for item in items] == ["b"]


def test_invalid_filter_value_is_rejected(client):
    assert client.get("/api/episodes", params={"channel_mode": "nope"}).status_code == 422


# ---------------------------------------------------------------- one episode
def test_episode_detail_has_analysis_cards_and_progress(client, stub):
    save_finished_episode(stub)
    body = client.get("/api/episodes/abc123").json()
    assert body["video_id"] == "abc123"
    assert body["title"] == "EP abc123"
    assert body["url"].endswith("abc123")
    assert body["duration_seconds"] == 3600
    assert body["headline"] == "盤勢整理"
    assert body["analysis"]["summary"] == ["一", "二", "三"]
    assert [card["mention"]["name"] for card in body["cards"]] == ["台積電"]
    assert list(body["job"]["steps"]) == ["download", "transcribe", "analyze", "stocks", "slides"]
    assert body["job"]["status"] == "pending"


def test_episode_detail_does_not_include_the_transcript(client, stub):
    save_finished_episode(stub)
    assert "segments" not in client.get("/api/episodes/abc123").text


def test_episode_without_outputs_yet_has_empty_results(client, stub):
    stub.storage.save_episode(video(), ChannelMode.STOCK_ANALYSIS)
    body = client.get("/api/episodes/abc123").json()
    assert body["analysis"] is None
    assert body["cards"] == []
    assert body["job"] is None


def test_unreadable_analysis_file_is_treated_as_missing(client, stub):
    save_finished_episode(stub)
    (stub.output_dir / "analysis" / "abc123.json").write_text("{broken", encoding="utf-8")
    response = client.get("/api/episodes/abc123")
    assert response.status_code == 200
    assert response.json()["analysis"] is None


def test_deleted_analysis_file_is_treated_as_missing(client, stub):
    save_finished_episode(stub)
    (stub.output_dir / "analysis" / "abc123.json").unlink()
    assert client.get("/api/episodes/abc123").json()["analysis"] is None


def test_unknown_episode_is_not_found(client):
    response = client.get("/api/episodes/nope")
    assert response.status_code == 404
    assert error_of(response)["code"] == "episode_not_found"


def test_progress_shows_failed_step_and_reason(client, stub):
    job_id = save_finished_episode(stub)
    stub.storage.update_step(job_id, "download", "done")
    stub.storage.update_step(job_id, "transcribe", "failed", error="out of memory")
    job = client.get("/api/episodes/abc123").json()["job"]
    assert job["status"] == "failed"
    assert job["steps"]["transcribe"] == {"state": "failed", "error": "out of memory"}


# ---------------------------------------------------------------- transcript
def test_transcript_has_timestamped_segments(client, stub):
    save_finished_episode(stub)
    body = client.get("/api/episodes/abc123/transcript").json()
    assert body["language"] == "zh"
    assert body["segments"] == [{"start": 0.0, "end": 5.0, "text": "今天聊台積電"}]


def test_transcript_not_ready_yet(client, stub):
    stub.storage.save_episode(video(), ChannelMode.STOCK_ANALYSIS)
    response = client.get("/api/episodes/abc123/transcript")
    assert response.status_code == 404
    assert error_of(response)["code"] == "transcript_not_ready"


def test_unreadable_transcript_is_not_ready(client, stub):
    save_finished_episode(stub)
    (stub.output_dir / "transcripts" / "abc123.json").write_text("nope", encoding="utf-8")
    assert client.get("/api/episodes/abc123/transcript").status_code == 404


def test_transcript_of_unknown_episode_is_not_found(client):
    response = client.get("/api/episodes/nope/transcript")
    assert response.status_code == 404
    assert error_of(response)["code"] == "episode_not_found"


# ---------------------------------------------------------------- retry
def test_retry_a_failed_job(client, stub):
    job_id = save_finished_episode(stub)
    stub.storage.update_step(job_id, "analyze", "failed", error="bad format")
    response = client.post(f"/api/jobs/{job_id}/retry")
    assert response.status_code == 202
    assert response.json()["id"] == job_id
    assert stub.retried == [job_id]


def test_retry_unknown_job_is_not_found(client, stub):
    response = client.post("/api/jobs/99/retry")
    assert response.status_code == 404
    assert error_of(response)["code"] == "job_not_found"
    assert stub.retried == []


def test_retry_a_job_that_did_not_fail_is_a_conflict(client, stub):
    job_id = save_finished_episode(stub)  # all steps pending
    response = client.post(f"/api/jobs/{job_id}/retry")
    assert response.status_code == 409
    assert error_of(response)["code"] == "job_not_failed"
    assert stub.retried == []


def test_retry_refused_by_the_service_is_a_conflict(client, stub):
    job_id = save_finished_episode(stub)
    stub.storage.update_step(job_id, "analyze", "failed", error="bad format")
    stub.retry_error = LearningError("Only a failed job can be retried")
    assert client.post(f"/api/jobs/{job_id}/retry").status_code == 409


def test_non_numeric_job_id_is_a_validation_error(client):
    assert client.post("/api/jobs/abc/retry").status_code == 422


# ---------------------------------------------------------------- lifecycle
def test_shutting_down_the_app_stops_the_service(stub):
    with TestClient(create_app(stub)):
        assert stub.shut_down is False
    assert stub.shut_down is True
