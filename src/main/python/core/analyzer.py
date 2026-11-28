"""Turns a transcript into a validated AnalysisResult using Claude structured outputs."""

from typing import Any

import anthropic

from core.config import Settings
from core.structured_output import ClaudeRequestError, StructuredRequester
from models.analysis_data import AnalysisResult
from models.transcript_data import Transcript
from models.video_data import VideoInfo

MAX_TOKENS = 16000
EFFORT = "medium"  # summarising a transcript does not need the deepest reasoning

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


class AnalyzeError(ClaudeRequestError):
    """Raised when a transcript cannot be turned into a valid analysis."""


class Analyzer:
    def __init__(
        self,
        client: Any,
        model: str,
        max_tokens: int = MAX_TOKENS,
        effort: str = EFFORT,
    ):
        self._model = model
        self._requester = StructuredRequester(client, model, max_tokens, effort, error_cls=AnalyzeError)

    @property
    def last_usage(self) -> dict[str, int]:
        return self._requester.last_usage

    def analyze(self, transcript: Transcript, info: VideoInfo | None = None) -> AnalysisResult:
        """Analyse one episode. Retries once with feedback if the reply fails validation."""
        if not transcript.segments:
            raise AnalyzeError("The transcript is empty")
        return self._requester.request(SYSTEM_PROMPT, _build_prompt(transcript, info), AnalysisResult)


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
