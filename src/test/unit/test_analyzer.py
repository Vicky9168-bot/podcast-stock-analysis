from datetime import date
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from pydantic import ValidationError

import core.analyzer as analyzer_module
from core.analyzer import SYSTEM_PROMPT, AnalyzeError, Analyzer, create_analyzer
from core.config import Settings
from models.analysis_data import AnalysisResult
from models.transcript_data import Transcript, TranscriptSegment
from models.video_data import VideoInfo

MODEL = "claude-sonnet-5-5"


def valid_result():
    return AnalysisResult.model_validate(
        {
            "headline": "盤勢整理",
            "summary": ["一", "二", "三"],
            "market_overview": {"headline": "收斂", "points": ["甲", "乙"]},
            "macro_views": [{"title": "Fed", "detail": "觀望"}, {"title": "匯率", "detail": "貶值"}],
            "industry_trends": [{"title": "AI", "detail": "強"}, {"title": "記憶體", "detail": "回升"}],
            "risks": ["風險一", "風險二"],
        }
    )


def reply(parsed=None, stop_reason="end_turn", stop_details=None):
    usage = SimpleNamespace(input_tokens=12000, output_tokens=900)
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason, stop_details=stop_details, usage=usage)


def validation_error():
    try:
        AnalysisResult.model_validate({"headline": "x" * 80})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a validation error")


class FakeClient:
    """Replies with the queued items in order; an Exception item is raised."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.messages = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def transcript():
    return Transcript(
        audio_name="a.m4a",
        model="medium",
        language="zh",
        duration_seconds=60,
        segments=[
            TranscriptSegment(start=0, end=5, text="今天聊台積電"),
            TranscriptSegment(start=5, end=9, text="外資這週賣超"),
        ],
    )


def make(*outcomes):
    client = FakeClient(*outcomes)
    return Analyzer(client, MODEL), client


def api_error(cls, status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


# --- success path -----------------------------------------------------------


def test_returns_parsed_result(transcript):
    expected = valid_result()
    analyzer, client = make(reply(expected))
    assert analyzer.analyze(transcript) == expected
    assert len(client.calls) == 1


def test_request_uses_structured_output_with_configured_model(transcript):
    analyzer, client = make(reply(valid_result()))
    analyzer.analyze(transcript)
    call = client.calls[0]
    assert call["model"] == MODEL
    assert call["output_format"] is AnalysisResult
    assert call["output_config"] == {"effort": "medium"}
    assert call["system"] == SYSTEM_PROMPT
    assert call["max_tokens"] == 16000
    assert "tool_choice" not in call  # forced tool use is rejected by this model


def test_transcript_text_is_in_the_user_message(transcript):
    analyzer, client = make(reply(valid_result()))
    analyzer.analyze(transcript)
    content = client.calls[0]["messages"][0]["content"]
    assert "今天聊台積電\n外資這週賣超" in content
    assert "<transcript>" in content


def test_video_details_are_included_when_given(transcript):
    info = VideoInfo(
        video_id="v1", title="早晨財經速解讀", channel="財經皓角",
        upload_date=date(2026, 11, 27), url="https://example.com",
    )
    analyzer, client = make(reply(valid_result()))
    analyzer.analyze(transcript, info)
    content = client.calls[0]["messages"][0]["content"]
    assert "影片標題：早晨財經速解讀" in content
    assert "頻道：財經皓角" in content
    assert "日期：2026-11-27" in content


def test_no_video_header_without_info(transcript):
    analyzer, client = make(reply(valid_result()))
    analyzer.analyze(transcript)
    assert "影片標題" not in client.calls[0]["messages"][0]["content"]


def test_usage_is_recorded(transcript):
    analyzer, _ = make(reply(valid_result()))
    analyzer.analyze(transcript)
    assert analyzer.last_usage == {"input_tokens": 12000, "output_tokens": 900}


# --- retry on bad format ----------------------------------------------------


def test_retries_once_when_reply_fails_validation(transcript):
    expected = valid_result()
    analyzer, client = make(validation_error(), reply(expected))
    assert analyzer.analyze(transcript) == expected
    assert len(client.calls) == 2


def test_retry_prompt_names_the_broken_fields(transcript):
    analyzer, client = make(validation_error(), reply(valid_result()))
    analyzer.analyze(transcript)
    first = client.calls[0]["messages"][0]["content"]
    second = client.calls[1]["messages"][0]["content"]
    assert "未通過格式檢查" not in first
    assert second.startswith(first)
    assert "未通過格式檢查" in second
    assert "headline" in second


def test_retry_when_reply_has_no_parsed_output(transcript):
    analyzer, client = make(reply(parsed=None), reply(valid_result()))
    analyzer.analyze(transcript)
    assert len(client.calls) == 2
    assert "沒有可解析的內容" in client.calls[1]["messages"][0]["content"]


def test_gives_up_after_second_bad_reply(transcript):
    analyzer, client = make(validation_error(), validation_error())
    with pytest.raises(AnalyzeError, match="expected format"):
        analyzer.analyze(transcript)
    assert len(client.calls) == 2


def test_only_one_retry_even_if_more_replies_are_queued(transcript):
    analyzer, client = make(validation_error(), validation_error(), reply(valid_result()))
    with pytest.raises(AnalyzeError):
        analyzer.analyze(transcript)
    assert len(client.calls) == 2


# --- failures that must not be retried --------------------------------------


def test_refusal_is_not_retried_and_reports_category(transcript):
    details = SimpleNamespace(category="general_harms")
    analyzer, client = make(reply(parsed=None, stop_reason="refusal", stop_details=details))
    with pytest.raises(AnalyzeError, match="general_harms"):
        analyzer.analyze(transcript)
    assert len(client.calls) == 1


def test_authentication_error_points_to_env_file(transcript):
    analyzer, client = make(api_error(anthropic.AuthenticationError, 401))
    with pytest.raises(AnalyzeError, match="ANTHROPIC_API_KEY"):
        analyzer.analyze(transcript)
    assert len(client.calls) == 1


def test_server_error_is_wrapped_with_status_code(transcript):
    analyzer, _ = make(api_error(anthropic.InternalServerError, 500))
    with pytest.raises(AnalyzeError, match="500"):
        analyzer.analyze(transcript)


def test_connection_error_is_wrapped(transcript):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    analyzer, _ = make(anthropic.APIConnectionError(request=request))
    with pytest.raises(AnalyzeError, match="network"):
        analyzer.analyze(transcript)


def test_empty_transcript_is_rejected_without_calling_the_api():
    empty = Transcript(audio_name="a.m4a", model="medium", language="zh", duration_seconds=0, segments=[])
    analyzer, client = make(reply(valid_result()))
    with pytest.raises(AnalyzeError, match="empty"):
        analyzer.analyze(empty)
    assert client.calls == []


# --- factory ----------------------------------------------------------------


def test_create_analyzer_uses_settings(monkeypatch):
    captured = {}

    def fake_anthropic(**kwargs):
        captured.update(kwargs)
        return FakeClient()

    monkeypatch.setattr(analyzer_module.anthropic, "Anthropic", fake_anthropic)
    settings = Settings(anthropic_api_key="sk-ant-test", claude_model="claude-sonnet-5-5")
    analyzer = create_analyzer(settings)
    assert captured == {"api_key": "sk-ant-test"}
    assert analyzer._model == "claude-sonnet-5-5"
