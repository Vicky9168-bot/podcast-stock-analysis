"""Turns a transcript into a validated AnalysisResult using Claude structured outputs."""

from typing import Any

import anthropic
from pydantic import ValidationError

from core.config import Settings
from models.analysis_data import AnalysisResult
from models.transcript_data import Transcript
from models.video_data import VideoInfo

MAX_TOKENS = 16000
EFFORT = "medium"  # summarising a transcript does not need the deepest reasoning
MAX_ATTEMPTS = 2  # one try plus one retry when the reply fails validation
MAX_FEEDBACK_LINES = 10

SYSTEM_PROMPT = """你是台灣財經 podcast 的重點整理助手，要把逐字稿整理成結構化的分析。

規則：
- 全部使用繁體中文。
- 只根據逐字稿的內容整理，不加入逐字稿沒有提到的事實或數字；沒提到的就不寫。
- 逐字稿由語音辨識產生，公司與股票名稱可能有錯字。名稱明顯是辨識錯誤時，改成正確的名稱。
- 各欄位有長度與數量限制，內容要精簡，寫成能直接放上簡報的短句。
- 不提供你自己的投資建議。風險提醒只寫節目中提到的風險。

提到的股票（mentioned_stocks）：
- 只列節目明確討論的個別公司或股票，包含美股；不列大盤指數、ETF 和總體經濟指標。
- ticker 只在逐字稿提到，或你十分確定時才填，否則填 null。
- market 用 tw_listed（上市）、tw_otc（上櫃）、us（美股）；不確定填 null。
- sentiment 是主持人對該股票的看法，不是你的判斷；沒有明確表態就填 neutral。
- quote 要是逐字稿的原文片段，沒有合適的片段就填 null。"""


class AnalyzeError(Exception):
    """Raised when a transcript cannot be turned into a valid analysis."""


class Analyzer:
    def __init__(
        self,
        client: Any,
        model: str,
        max_tokens: int = MAX_TOKENS,
        effort: str = EFFORT,
    ):
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._effort = effort
        self.last_usage: dict[str, int] = {}

    def analyze(self, transcript: Transcript, info: VideoInfo | None = None) -> AnalysisResult:
        """Analyse one episode. Retries once with feedback if the reply fails validation."""
        if not transcript.segments:
            raise AnalyzeError("The transcript is empty")

        prompt = _build_prompt(transcript, info)
        feedback = ""
        problem = ""
        for _ in range(MAX_ATTEMPTS):
            try:
                message = self._request(prompt + feedback)
            except ValidationError as exc:
                problem = _describe_errors(exc)
            else:
                if message.stop_reason == "refusal":
                    raise AnalyzeError(_refusal_text(message))
                if message.parsed_output is not None:
                    self.last_usage = {
                        "input_tokens": message.usage.input_tokens,
                        "output_tokens": message.usage.output_tokens,
                    }
                    return message.parsed_output
                problem = "回覆裡沒有可解析的內容"
            feedback = f"\n\n上一次的輸出未通過格式檢查，請修正後重新輸出完整結果：\n{problem}"

        raise AnalyzeError(f"The reply did not match the expected format after {MAX_ATTEMPTS} attempts:\n{problem}")

    def _request(self, user_text: str) -> Any:
        try:
            return self._client.messages.parse(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_text}],
                output_format=AnalysisResult,
                output_config={"effort": self._effort},
            )
        except anthropic.AuthenticationError as exc:
            raise AnalyzeError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in .env.") from exc
        except anthropic.APIConnectionError as exc:
            raise AnalyzeError("Could not reach the Anthropic API. Check the network connection.") from exc
        except anthropic.APIStatusError as exc:
            raise AnalyzeError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc


def create_analyzer(settings: Settings) -> Analyzer:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
    return Analyzer(client, settings.claude_model)


def _build_prompt(transcript: Transcript, info: VideoInfo | None) -> str:
    header = ""
    if info:
        lines = [f"影片標題：{info.title}", f"頻道：{info.channel}"]
        if info.upload_date:
            lines.append(f"日期：{info.upload_date.isoformat()}")
        header = "\n".join(lines) + "\n\n"
    return (
        f"{header}以下是逐字稿（語音辨識產生，可能有錯字，尤其是公司與股票名稱）：\n"
        f"<transcript>\n{transcript.to_text()}\n</transcript>"
    )


def _describe_errors(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors()[:MAX_FEEDBACK_LINES]:
        path = ".".join(str(part) for part in error["loc"]) or "(整體)"
        lines.append(f"- {path}：{error['msg']}")
    return "\n".join(lines)


def _refusal_text(message: Any) -> str:
    details = getattr(message, "stop_details", None)
    category = getattr(details, "category", None)
    return f"Claude declined to analyse this transcript (category: {category or 'unspecified'})"
