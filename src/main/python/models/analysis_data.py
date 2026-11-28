"""Shape of the Claude analysis result for one podcast episode.

The same model is used to request structured output from Claude, validate the
reply, and feed the PPT builder. Length limits keep slide text from overflowing.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Sentiment = Literal["bullish", "bearish", "neutral"]
Market = Literal["tw_listed", "tw_otc", "us", "other"]  # other: a company listed outside Taiwan and the US


class _Base(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class ViewItem(_Base):
    """A titled point, used for macro views and industry trends."""

    title: str = Field(min_length=1, max_length=30)
    detail: str = Field(min_length=1, max_length=200)


class MarketOverview(_Base):
    headline: str = Field(min_length=1, max_length=60)
    points: list[str] = Field(min_length=2, max_length=5)


class MentionedStock(_Base):
    """A stock named in the episode. Only the name is required."""

    name: str = Field(min_length=1, max_length=40)
    ticker: str | None = Field(default=None, max_length=12)
    market: Market | None = None
    sentiment: Sentiment = "neutral"
    quote: str | None = Field(default=None, max_length=200)


class StockMentions(_Base):
    """Claude's reply when it is only asked which companies an episode discusses."""

    stocks: list[MentionedStock] = Field(default_factory=list, max_length=40)


class AnalysisResult(_Base):
    headline: str = Field(min_length=1, max_length=40)
    summary: list[str] = Field(min_length=3, max_length=6)
    market_overview: MarketOverview
    macro_views: list[ViewItem] = Field(min_length=2, max_length=4)
    industry_trends: list[ViewItem] = Field(min_length=2, max_length=4)
    risks: list[str] = Field(min_length=2, max_length=5)
    mentioned_stocks: list[MentionedStock] = Field(default_factory=list)
