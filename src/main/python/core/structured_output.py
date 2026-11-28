"""One Claude request that must come back as a validated pydantic model.

Shared by every step that asks Claude for structured output. A reply that fails validation is
retried once with the problems fed back; refusals and API failures are never retried.
"""

from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

MAX_ATTEMPTS = 2  # one try plus one retry when the reply fails validation
MAX_FEEDBACK_LINES = 10

T = TypeVar("T", bound=BaseModel)


class ClaudeRequestError(Exception):
    """Raised when Claude cannot return a valid structured reply."""


class StructuredRequester:
    def __init__(
        self,
        client: Any,
        model: str,
        max_tokens: int,
        effort: str,
        error_cls: type[ClaudeRequestError] = ClaudeRequestError,
    ):
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._effort = effort
        self._error_cls = error_cls
        self.last_usage: dict[str, int] = {}
        # Tokens of every reply received, for reporting what a run cost. A reply that failed
        # validation and was retried is not included: the SDK raises before exposing its usage.
        self.total_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}

    def request(self, system: str, prompt: str, output_format: type[T]) -> T:
        """Ask for ``output_format``. Retries once with feedback if the reply fails validation."""
        feedback = ""
        problem = ""
        for _ in range(MAX_ATTEMPTS):
            try:
                message = self._call(system, prompt + feedback, output_format)
            except ValidationError as exc:
                problem = _describe_errors(exc)
            else:
                if message.stop_reason == "refusal":
                    raise self._error_cls(_refusal_text(message))
                if message.parsed_output is not None:
                    self.last_usage = {
                        "input_tokens": message.usage.input_tokens,
                        "output_tokens": message.usage.output_tokens,
                    }
                    for name, tokens in self.last_usage.items():
                        self.total_usage[name] += tokens
                    return message.parsed_output
                problem = "回覆裡沒有可解析的內容"
            feedback = f"\n\n上一次的輸出未通過格式檢查，請修正後重新輸出完整結果：\n{problem}"

        raise self._error_cls(
            f"The reply did not match the expected format after {MAX_ATTEMPTS} attempts:\n{problem}"
        )

    def _call(self, system: str, user_text: str, output_format: type[BaseModel]) -> Any:
        try:
            return self._client.messages.parse(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": user_text}],
                output_format=output_format,
                output_config={"effort": self._effort},
            )
        except anthropic.AuthenticationError as exc:
            raise self._error_cls(
                "The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in .env."
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise self._error_cls(
                "Could not reach the Anthropic API. Check the network connection."
            ) from exc
        except anthropic.APIStatusError as exc:
            raise self._error_cls(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc


def _describe_errors(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors()[:MAX_FEEDBACK_LINES]:
        path = ".".join(str(part) for part in error["loc"]) or "(整體)"
        lines.append(f"- {path}：{error['msg']}")
    return "\n".join(lines)


def _refusal_text(message: Any) -> str:
    details = getattr(message, "stop_details", None)
    category = getattr(details, "category", None)
    return f"Claude declined this request (category: {category or 'unspecified'})"
