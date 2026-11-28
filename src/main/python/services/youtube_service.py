"""YouTube access through the yt-dlp command-line tool."""

import json
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from core.captions import CaptionError, parse_vtt
from models.transcript_data import Transcript
from models.video_data import VideoInfo

Runner = Callable[..., subprocess.CompletedProcess]

AUDIO_FORMAT = "bestaudio[ext=m4a]/bestaudio"
# Only the Taiwan Traditional Chinese track. Other Chinese labels are often YouTube's machine
# translation of another language, which is worse than transcribing the audio, and simplified
# captions would need converting. Videos without this track fall back to Whisper.
SUBTITLE_LANGUAGES = ("zh-TW",)
CAPTIONS_MODEL = "youtube-captions"  # stored in Transcript.model, where Whisper writes its model name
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

    def fetch_subtitles(
        self, info: VideoInfo, languages: Sequence[str] = SUBTITLE_LANGUAGES
    ) -> Transcript | None:
        """The video's own captions as a transcript, or None when it has none in ``languages``.

        Languages are tried one at a time, in order, and the first one found wins: asking yt-dlp
        for several at once sends a burst of requests that YouTube answers with HTTP 429. Uploaded
        captions are preferred over auto-generated ones. Network and yt-dlp failures raise
        ``YoutubeError`` rather than returning None, so a failed lookup is never mistaken for
        "no captions".
        """
        for language in languages:
            transcript = self._fetch_caption_track(info, language)
            if transcript is not None:
                return transcript
        return None

    def _fetch_caption_track(self, info: VideoInfo, language: str) -> Transcript | None:
        with tempfile.TemporaryDirectory(prefix="captions-") as folder:
            self._run(
                [
                    "--skip-download",
                    "--write-subs",
                    "--write-auto-subs",
                    "--sub-langs", language,
                    "--sub-format", "vtt",
                    "-o", str(Path(folder) / "%(id)s"),
                    info.url,
                ],
                timeout=INFO_TIMEOUT_SECONDS,
            )
            path = Path(folder) / f"{info.video_id}.{language}.vtt"
            if not path.is_file():
                return None
            try:
                segments = parse_vtt(path.read_text(encoding="utf-8"))
            except CaptionError as exc:
                raise YoutubeError(f"The captions could not be read: {exc}") from exc
        if not segments:
            return None
        return Transcript(
            audio_name=f"{info.video_id}.{language}.vtt",
            model=CAPTIONS_MODEL,
            language=language,
            duration_seconds=max(segment.end for segment in segments),
            segments=segments,
        )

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
