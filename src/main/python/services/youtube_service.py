"""YouTube access through the yt-dlp command-line tool."""

import json
import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from models.video_data import VideoInfo

Runner = Callable[..., subprocess.CompletedProcess]

AUDIO_FORMAT = "bestaudio[ext=m4a]/bestaudio"
INFO_TIMEOUT_SECONDS = 60
DOWNLOAD_TIMEOUT_SECONDS = 1800
_PARTIAL_SUFFIXES = {".part", ".ytdl", ".temp"}


class YoutubeError(Exception):
    """Raised when a video cannot be inspected or downloaded."""


class YoutubeService:
    def __init__(self, binary: str = "yt-dlp", runner: Runner = subprocess.run):
        self._binary = binary
        self._runner = runner

    def fetch_info(self, url: str) -> VideoInfo:
        """Read title, channel and other metadata without downloading anything."""
        result = self._run(
            ["--skip-download", "--dump-single-json", url], timeout=INFO_TIMEOUT_SECONDS
        )
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise YoutubeError("yt-dlp returned data that is not valid JSON") from exc

        if data.get("is_live") or data.get("live_status") in {"is_live", "is_upcoming"}:
            raise YoutubeError("This is a live or upcoming stream; wait until it has ended.")

        video_id = data.get("id")
        if not video_id:
            raise YoutubeError("yt-dlp did not return a video id")
        return VideoInfo(
            video_id=video_id,
            title=data.get("title") or video_id,
            channel=data.get("channel") or data.get("uploader") or "",
            upload_date=_parse_upload_date(data.get("upload_date")),
            duration_seconds=data.get("duration"),
            url=data.get("webpage_url") or url,
        )

    def download_audio(self, info: VideoInfo, audio_dir: Path) -> Path:
        """Download the audio track to ``audio_dir/<video_id>.<ext>``; reuse it if present."""
        audio_dir.mkdir(parents=True, exist_ok=True)
        cached = self._find_cached(info.video_id, audio_dir)
        if cached:
            return cached

        result = self._run(
            [
                "-f", AUDIO_FORMAT,
                "-o", str(audio_dir / "%(id)s.%(ext)s"),
                "--print", "after_move:filepath",
                "--no-simulate",
                "--no-progress",
                info.url,
            ],
            timeout=DOWNLOAD_TIMEOUT_SECONDS,
        )
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        path = Path(lines[-1]) if lines else None
        if path is None or not path.is_file():
            raise YoutubeError("Download finished but the audio file was not found")
        return path

    def _run(self, args: list[str], timeout: int) -> subprocess.CompletedProcess:
        command = [self._binary, "--no-update", "--no-playlist", "--no-warnings", *args]
        try:
            result = self._runner(command, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as exc:
            raise YoutubeError(
                f"{self._binary} is not installed. Install it with: brew install yt-dlp"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise YoutubeError(f"yt-dlp timed out after {timeout} seconds") from exc
        if result.returncode != 0:
            raise YoutubeError(f"yt-dlp failed: {_last_error_line(result.stderr)}")
        return result

    @staticmethod
    def _find_cached(video_id: str, audio_dir: Path) -> Path | None:
        for path in sorted(audio_dir.glob(f"{video_id}.*")):
            if path.suffix not in _PARTIAL_SUFFIXES and path.stat().st_size > 0:
                return path
        return None


def _parse_upload_date(value: str | None):
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y%m%d").date()
    except ValueError:
        return None


def _last_error_line(stderr: str) -> str:
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith("ERROR")]
    return (errors or lines or ["unknown error"])[-1]
