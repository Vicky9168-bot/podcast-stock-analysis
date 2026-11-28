import json
import subprocess
from datetime import date

import pytest

from models.video_data import ChannelMode, VideoInfo, detect_channel_mode
from services.youtube_service import YoutubeError, YoutubeService

URL = "https://www.youtube.com/watch?v=abc123"


def completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class FakeRunner:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if self.error:
            raise self.error
        return self.result


def info_json(**overrides):
    data = {
        "id": "abc123",
        "title": "早晨財經速解讀",
        "channel": "游庭皓的財經皓角",
        "uploader": "uploader name",
        "upload_date": "20261127",
        "duration": 2182,
        "webpage_url": URL,
        "is_live": False,
    }
    data.update(overrides)
    return json.dumps(data)


def video_info(**overrides):
    fields = {"video_id": "abc123", "title": "t", "channel": "c", "url": URL}
    fields.update(overrides)
    return VideoInfo(**fields)


# --- fetch_info -------------------------------------------------------------


def test_fetch_info_parses_metadata():
    service = YoutubeService(runner=FakeRunner(completed(info_json())))
    info = service.fetch_info(URL)
    assert info.video_id == "abc123"
    assert info.title == "早晨財經速解讀"
    assert info.channel == "游庭皓的財經皓角"
    assert info.upload_date == date(2026, 11, 27)
    assert info.duration_seconds == 2182
    assert info.url == URL


def test_fetch_info_falls_back_to_uploader_when_channel_missing():
    service = YoutubeService(runner=FakeRunner(completed(info_json(channel=None))))
    assert service.fetch_info(URL).channel == "uploader name"


def test_fetch_info_tolerates_bad_upload_date():
    service = YoutubeService(runner=FakeRunner(completed(info_json(upload_date="soon"))))
    assert service.fetch_info(URL).upload_date is None


def test_fetch_info_rejects_live_stream():
    service = YoutubeService(runner=FakeRunner(completed(info_json(is_live=True))))
    with pytest.raises(YoutubeError, match="live"):
        service.fetch_info(URL)


def test_fetch_info_rejects_upcoming_stream():
    service = YoutubeService(runner=FakeRunner(completed(info_json(live_status="is_upcoming"))))
    with pytest.raises(YoutubeError, match="live or upcoming"):
        service.fetch_info(URL)


def test_fetch_info_rejects_invalid_json():
    service = YoutubeService(runner=FakeRunner(completed("not json")))
    with pytest.raises(YoutubeError, match="not valid JSON"):
        service.fetch_info(URL)


def test_fetch_info_reports_ytdlp_error_line():
    stderr = "WARNING: something\nERROR: [youtube] abc123: Video unavailable\n"
    service = YoutubeService(runner=FakeRunner(completed(stderr=stderr, returncode=1)))
    with pytest.raises(YoutubeError, match="Video unavailable"):
        service.fetch_info(URL)


def test_missing_binary_gives_install_hint():
    service = YoutubeService(runner=FakeRunner(error=FileNotFoundError()))
    with pytest.raises(YoutubeError, match="brew install yt-dlp"):
        service.fetch_info(URL)


def test_timeout_is_reported():
    error = subprocess.TimeoutExpired(cmd="yt-dlp", timeout=60)
    service = YoutubeService(runner=FakeRunner(error=error))
    with pytest.raises(YoutubeError, match="timed out"):
        service.fetch_info(URL)


def test_command_never_downloads_playlists_or_self_updates():
    runner = FakeRunner(completed(info_json()))
    YoutubeService(runner=runner).fetch_info(URL)
    command = runner.calls[0][0]
    assert command[0] == "yt-dlp"
    assert "--no-playlist" in command
    assert "--no-update" in command
    assert command[-1] == URL


# --- download_audio ---------------------------------------------------------


def test_download_returns_path_printed_by_ytdlp(tmp_path):
    audio = tmp_path / "abc123.m4a"

    class Runner(FakeRunner):
        def __call__(self, command, **kwargs):
            audio.write_bytes(b"audio")
            return super().__call__(command, **kwargs)

    runner = Runner(completed(stdout=f"{audio}\n"))
    path = YoutubeService(runner=runner).download_audio(video_info(), tmp_path)
    assert path == audio
    command = runner.calls[0][0]
    assert str(tmp_path / "%(id)s.%(ext)s") in command
    assert "--no-playlist" in command


def test_download_reuses_existing_audio_without_calling_ytdlp(tmp_path):
    existing = tmp_path / "abc123.m4a"
    existing.write_bytes(b"audio")
    runner = FakeRunner(completed())
    path = YoutubeService(runner=runner).download_audio(video_info(), tmp_path)
    assert path == existing
    assert runner.calls == []


def test_download_ignores_partial_and_empty_files(tmp_path):
    (tmp_path / "abc123.m4a.part").write_bytes(b"half")
    (tmp_path / "abc123.webm").write_bytes(b"")
    new_file = tmp_path / "abc123.m4a"

    class Runner(FakeRunner):
        def __call__(self, command, **kwargs):
            new_file.write_bytes(b"audio")
            return super().__call__(command, **kwargs)

    runner = Runner(completed(stdout=f"{new_file}\n"))
    assert YoutubeService(runner=runner).download_audio(video_info(), tmp_path) == new_file
    assert len(runner.calls) == 1


def test_download_fails_when_file_is_missing_after_success(tmp_path):
    runner = FakeRunner(completed(stdout=str(tmp_path / "ghost.m4a")))
    with pytest.raises(YoutubeError, match="not found"):
        YoutubeService(runner=runner).download_audio(video_info(), tmp_path)


def test_download_creates_missing_directory(tmp_path):
    target = tmp_path / "nested" / "audio"
    runner = FakeRunner(completed(stdout=""))
    with pytest.raises(YoutubeError):
        YoutubeService(runner=runner).download_audio(video_info(), target)
    assert target.is_dir()


# --- channel mode -----------------------------------------------------------


@pytest.mark.parametrize(
    "channel, expected",
    [
        ("游庭皓的財經皓角", ChannelMode.SUMMARY_ONLY),
        ("財金號角", ChannelMode.SUMMARY_ONLY),
        ("股癌 Gooaye", ChannelMode.STOCK_ANALYSIS),
        ("GOOAYE", ChannelMode.STOCK_ANALYSIS),
        ("某個旅遊頻道", ChannelMode.UNKNOWN),
        ("", ChannelMode.UNKNOWN),
    ],
)
def test_detect_channel_mode(channel, expected):
    assert detect_channel_mode(channel) == expected


def test_video_info_exposes_channel_mode():
    assert video_info(channel="游庭皓的財經皓角").channel_mode == ChannelMode.SUMMARY_ONLY
