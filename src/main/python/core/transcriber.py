"""Local speech-to-text with faster-whisper, cached as JSON next to the other outputs."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from models.transcript_data import Transcript, TranscriptSegment

LANGUAGE = "zh"
# Whisper tends to answer in Simplified Chinese; a Traditional-Chinese prompt steers it back.
INITIAL_PROMPT = "以下是繁體中文的財經節目逐字稿，內容包含台股、美股、總體經濟與產業分析。"
BEAM_SIZE = 5

ModelFactory = Callable[[str], Any]
ProgressCallback = Callable[[float, float], None]  # (seconds transcribed, total seconds)


class TranscribeError(Exception):
    """Raised when audio cannot be transcribed."""


def _default_model_factory(model_name: str) -> Any:
    from faster_whisper import WhisperModel  # heavy import, only needed when transcribing

    return WhisperModel(model_name, device="cpu", compute_type="int8")


class Transcriber:
    def __init__(self, model_name: str, model_factory: ModelFactory = _default_model_factory):
        self._model_name = model_name
        self._model_factory = model_factory
        self._model: Any = None

    def transcribe(
        self,
        audio_path: Path,
        transcripts_dir: Path,
        on_progress: ProgressCallback | None = None,
    ) -> Transcript:
        """Return the transcript for ``audio_path``, reusing a cached one when it is valid."""
        if not audio_path.is_file():
            raise TranscribeError(f"Audio file not found: {audio_path}")

        cache_path = transcripts_dir / f"{audio_path.stem}.json"
        cached = self._read_cache(cache_path, audio_path)
        if cached:
            return cached

        transcript = self._run_model(audio_path, on_progress)
        transcripts_dir.mkdir(parents=True, exist_ok=True)
        self._write_cache(cache_path, transcript)
        return transcript

    def _run_model(self, audio_path: Path, on_progress: ProgressCallback | None) -> Transcript:
        if self._model is None:
            self._model = self._model_factory(self._model_name)
        try:
            raw_segments, info = self._model.transcribe(
                str(audio_path),
                language=LANGUAGE,
                initial_prompt=INITIAL_PROMPT,
                beam_size=BEAM_SIZE,
                vad_filter=True,
                condition_on_previous_text=False,  # avoids runaway repetition on long audio
            )
            segments = []
            for raw in raw_segments:  # lazy generator: the real work happens here
                text = raw.text.strip()
                if text:
                    segments.append(TranscriptSegment(start=raw.start, end=raw.end, text=text))
                if on_progress:
                    on_progress(raw.end, info.duration)
        except TranscribeError:
            raise
        except Exception as exc:
            raise TranscribeError(f"Transcription failed: {exc}") from exc

        if not segments:
            raise TranscribeError("No speech was detected in the audio")
        return Transcript(
            audio_name=audio_path.name,
            model=self._model_name,
            language=info.language,
            duration_seconds=info.duration,
            segments=segments,
        )

    def _read_cache(self, cache_path: Path, audio_path: Path) -> Transcript | None:
        if not cache_path.is_file():
            return None
        try:
            cached = Transcript.model_validate_json(cache_path.read_text(encoding="utf-8"))
        except (ValidationError, OSError, ValueError):
            return None  # unreadable or outdated cache: transcribe again
        if cached.model != self._model_name or cached.audio_name != audio_path.name:
            return None
        return cached

    @staticmethod
    def _write_cache(cache_path: Path, transcript: Transcript) -> None:
        temp_path = cache_path.with_suffix(".json.tmp")
        temp_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        os.replace(temp_path, cache_path)  # atomic: an interrupted run never leaves a half file
