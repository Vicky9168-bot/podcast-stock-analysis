"""Video metadata and channel-mode detection."""

from datetime import date
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ChannelMode(str, Enum):
    """Decides how deep the analysis goes (see design doc section 4)."""

    SUMMARY_ONLY = "summary_only"  # 財金號角 / 財經皓角: key points, no per-stock analysis
    STOCK_ANALYSIS = "stock_analysis"  # 股癌: ROIC card for every mentioned stock
    UNKNOWN = "unknown"  # let the user pick in the UI


# Lower-cased substrings of YouTube channel names.
_CHANNEL_KEYWORDS: dict[ChannelMode, tuple[str, ...]] = {
    ChannelMode.SUMMARY_ONLY: ("財經皓角", "財金號角", "財金皓角"),
    ChannelMode.STOCK_ANALYSIS: ("股癌", "gooaye"),
}


def detect_channel_mode(channel_name: str) -> ChannelMode:
    name = channel_name.lower()
    for mode, keywords in _CHANNEL_KEYWORDS.items():
        if any(keyword in name for keyword in keywords):
            return mode
    return ChannelMode.UNKNOWN


class VideoInfo(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    video_id: str = Field(min_length=1)
    title: str
    channel: str
    upload_date: date | None = None
    duration_seconds: int | None = None
    url: str

    @property
    def channel_mode(self) -> ChannelMode:
        return detect_channel_mode(self.channel)
