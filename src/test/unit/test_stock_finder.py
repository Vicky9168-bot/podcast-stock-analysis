from datetime import date
from types import SimpleNamespace

import pytest

import core.stock_finder as finder_module
from core.config import Settings
from core.stock_finder import SYSTEM_PROMPT, StockFindError, StockFinder, build_transcript_prompt, create_stock_finder
from models.analysis_data import MentionedStock, StockMentions
from models.transcript_data import Transcript, TranscriptSegment
from models.video_data import VideoInfo

MODEL = "claude-sonnet-5-5"


def reply(parsed, input_tokens=9000, output_tokens=700):
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    return SimpleNamespace(parsed_output=parsed, stop_reason="end_turn", stop_details=None, usage=usage)


class FakeClient:
    def __init__(self, *outcomes, counted=12345):
        self.outcomes = list(outcomes)
        self.counted = counted
        self.calls = []
        self.count_calls = []
        self.messages = SimpleNamespace(parse=self._parse, count_tokens=self._count)

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        return self.outcomes.pop(0)

    def _count(self, **kwargs):
        self.count_calls.append(kwargs)
        return SimpleNamespace(input_tokens=self.counted)


@pytest.fixture
def transcript():
    return Transcript(
        audio_name="a.vtt", model="youtube-captions", language="zh-TW", duration_seconds=10,
        segments=[TranscriptSegment(start=0, end=5, text="今天聊台積電"), TranscriptSegment(start=5, end=9, text="輝達財報")],
    )


@pytest.fixture
def info():
    return VideoInfo(video_id="v", title="早晨財經速解讀", channel="財經皓角", upload_date=date(2026, 11, 27), url="https://example.com")


def mentions():
    return StockMentions(stocks=[MentionedStock(name="台積電", ticker="2330", market="tw_listed", sentiment="bullish")])


def test_returns_the_stocks_from_the_reply(transcript):
    client = FakeClient(reply(mentions()))
    stocks = StockFinder(client, MODEL).find(transcript)
    assert [s.name for s in stocks] == ["台積電"]
    assert stocks[0].market == "tw_listed"


def test_an_episode_without_stocks_gives_an_empty_list(transcript):
    client = FakeClient(reply(StockMentions()))
    assert StockFinder(client, MODEL).find(transcript) == []


def test_request_asks_for_the_stock_list_with_the_stock_prompt(transcript):
    client = FakeClient(reply(mentions()))
    StockFinder(client, MODEL).find(transcript)
    call = client.calls[0]
    assert call["model"] == MODEL
    assert call["output_format"] is StockMentions
    assert call["system"] == SYSTEM_PROMPT
    assert call["output_config"] == {"effort": "medium"}
    assert "今天聊台積電\n輝達財報" in call["messages"][0]["content"]


def test_video_details_are_in_the_prompt_when_given(transcript, info):
    prompt = build_transcript_prompt(transcript, info)
    assert "影片標題：早晨財經速解讀" in prompt and "頻道：財經皓角" in prompt and "日期：2026-11-27" in prompt
    assert "影片標題" not in build_transcript_prompt(transcript, None)


def test_the_prompt_keeps_foreign_companies_away_from_taiwan_tickers():
    # Korean and Japanese companies (三星, SK海力士, 豐田) must not get a Taiwan code or market.
    assert "韓國" in SYSTEM_PROMPT and "日本" in SYSTEM_PROMPT
    assert "other" in SYSTEM_PROMPT
    assert "不可以填台灣的股票代號" in SYSTEM_PROMPT


def test_a_foreign_market_is_a_valid_answer(transcript):
    stocks = StockMentions(stocks=[MentionedStock(name="三星", ticker="005930", market="other")])
    assert StockFinder(FakeClient(reply(stocks)), MODEL).find(transcript)[0].market == "other"


def test_the_prompt_tells_claude_to_skip_indexes_and_etfs():
    assert "不列大盤指數" in SYSTEM_PROMPT and "ETF" in SYSTEM_PROMPT
    assert "空陣列" in SYSTEM_PROMPT  # an episode without companies is a valid answer


def test_empty_transcript_is_rejected_without_calling_the_api():
    empty = Transcript(audio_name="a", model="m", language="zh", duration_seconds=0, segments=[])
    client = FakeClient(reply(mentions()))
    with pytest.raises(StockFindError, match="empty"):
        StockFinder(client, MODEL).find(empty)
    assert client.calls == []


def test_a_malformed_reply_is_retried_once_then_reported(transcript):
    client = FakeClient(reply(None), reply(None))
    with pytest.raises(StockFindError, match="expected format"):
        StockFinder(client, MODEL).find(transcript)
    assert len(client.calls) == 2


def test_usage_adds_up_across_requests(transcript):
    client = FakeClient(reply(mentions(), 9000, 700), reply(mentions(), 9000, 500))
    finder = StockFinder(client, MODEL)
    assert finder.total_usage == {"input_tokens": 0, "output_tokens": 0}
    finder.find(transcript)
    finder.find(transcript)
    assert finder.total_usage == {"input_tokens": 18000, "output_tokens": 1200}


# ---------------------------------------------------------------- counting tokens first
def test_input_tokens_are_counted_without_running_the_model(transcript, info):
    client = FakeClient(counted=15240)
    assert StockFinder(client, MODEL).count_input_tokens(transcript, info) == 15240
    assert client.calls == []  # no paid request was made
    count = client.count_calls[0]
    assert count["model"] == MODEL and count["system"] == SYSTEM_PROMPT
    assert count["messages"][0]["content"] == build_transcript_prompt(transcript, info)  # the same text find() sends


# ---------------------------------------------------------------- factory
def test_create_stock_finder_uses_settings(monkeypatch):
    captured = {}

    def fake_anthropic(**kwargs):
        captured.update(kwargs)
        return FakeClient()

    monkeypatch.setattr(finder_module.anthropic, "Anthropic", fake_anthropic)
    finder = create_stock_finder(Settings(anthropic_api_key="sk-ant-test", claude_model="claude-sonnet-5-5"))
    assert captured == {"api_key": "sk-ant-test"}
    assert isinstance(finder, StockFinder)
