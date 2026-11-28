"""Timestamped transcript of one audio file."""

from pydantic import BaseModel, ConfigDict, Field


class TranscriptSegment(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str = Field(min_length=1)


class Transcript(BaseModel):
    model_config = ConfigDict(frozen=True)

    audio_name: str
    model: str
    language: str
    duration_seconds: float = Field(ge=0)
    segments: list[TranscriptSegment]

    def to_text(self, with_timestamps: bool = False) -> str:
        if not with_timestamps:
            return "\n".join(segment.text for segment in self.segments)
        return "\n".join(
            f"[{format_timestamp(segment.start)}] {segment.text}" for segment in self.segments
        )


def format_timestamp(seconds: float) -> str:
    """mm:ss, or h:mm:ss for audio longer than an hour."""
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
