from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from pydantic import BaseModel, ValidationError

from core.structured_output import ClaudeRequestError, StructuredRequester


class Answer(BaseModel):
    value: int


class OtherError(ClaudeRequestError):
    pass


def reply(parsed=None, stop_reason="end_turn", stop_details=None):
    usage = SimpleNamespace(input_tokens=100, output_tokens=20)
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason, stop_details=stop_details, usage=usage)


def bad_reply():
    try:
        Answer.model_validate({"value": "abc"})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a validation error")


class FakeClient:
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


def make(*outcomes, **kwargs):
    client = FakeClient(*outcomes)
    return StructuredRequester(client, "model-x", 1234, "low", **kwargs), client


def api_error(cls, status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


def test_returns_the_parsed_model_and_sends_the_request_settings():
    requester, client = make(reply(Answer(value=7)))
    assert requester.request("system text", "user text", Answer) == Answer(value=7)
    call = client.calls[0]
    assert call["model"] == "model-x"
    assert call["max_tokens"] == 1234
    assert call["system"] == "system text"
    assert call["messages"] == [{"role": "user", "content": "user text"}]
    assert call["output_format"] is Answer
    assert call["output_config"] == {"effort": "low"}


def test_usage_is_kept_from_the_last_successful_request():
    requester, _ = make(reply(Answer(value=1)))
    assert requester.last_usage == {}
    requester.request("s", "u", Answer)
    assert requester.last_usage == {"input_tokens": 100, "output_tokens": 20}


def test_total_usage_adds_up_every_reply_received():
    requester, _ = make(reply(Answer(value=1)), reply(Answer(value=2)))
    assert requester.total_usage == {"input_tokens": 0, "output_tokens": 0}
    requester.request("s", "u", Answer)
    requester.request("s", "u", Answer)
    assert requester.total_usage == {"input_tokens": 200, "output_tokens": 40}
    assert requester.last_usage == {"input_tokens": 100, "output_tokens": 20}  # only the latest


def test_a_reply_that_failed_validation_adds_nothing_to_the_total():
    # The SDK raises before it exposes that reply's usage, so only the good reply is counted.
    requester, _ = make(bad_reply(), reply(Answer(value=2)))
    requester.request("s", "u", Answer)
    assert requester.total_usage == {"input_tokens": 100, "output_tokens": 20}


def test_one_retry_with_the_problems_fed_back():
    requester, client = make(bad_reply(), reply(Answer(value=2)))
    assert requester.request("s", "第一次", Answer).value == 2
    assert len(client.calls) == 2
    second = client.calls[1]["messages"][0]["content"]
    assert second.startswith("第一次")
    assert "未通過格式檢查" in second
    assert "value" in second


def test_gives_up_after_two_bad_replies_with_the_default_error():
    requester, client = make(bad_reply(), bad_reply(), reply(Answer(value=3)))
    with pytest.raises(ClaudeRequestError, match="expected format"):
        requester.request("s", "u", Answer)
    assert len(client.calls) == 2


def test_errors_use_the_class_the_caller_asks_for():
    requester, _ = make(bad_reply(), bad_reply(), error_cls=OtherError)
    with pytest.raises(OtherError):
        requester.request("s", "u", Answer)


@pytest.mark.parametrize(
    "outcome, message",
    [
        (api_error(anthropic.AuthenticationError, 401), "ANTHROPIC_API_KEY"),
        (api_error(anthropic.InternalServerError, 500), "500"),
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com")), "network"),
    ],
)
def test_api_failures_use_the_callers_error_class_and_are_not_retried(outcome, message):
    requester, client = make(outcome, error_cls=OtherError)
    with pytest.raises(OtherError, match=message):
        requester.request("s", "u", Answer)
    assert len(client.calls) == 1


def test_refusal_is_not_retried_and_names_the_category():
    details = SimpleNamespace(category="general_harms")
    requester, client = make(reply(parsed=None, stop_reason="refusal", stop_details=details))
    with pytest.raises(ClaudeRequestError, match="general_harms"):
        requester.request("s", "u", Answer)
    assert len(client.calls) == 1


def test_reply_without_parsed_output_is_retried():
    requester, client = make(reply(parsed=None), reply(Answer(value=4)))
    assert requester.request("s", "u", Answer).value == 4
    assert "沒有可解析的內容" in client.calls[1]["messages"][0]["content"]
