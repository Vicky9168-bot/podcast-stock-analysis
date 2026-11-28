"""Asks Claude which individual companies an episode discusses.

Only the list of stocks comes back (name, ticker, market, the host's view, a quote), so the reply
is short. The ROIC work for each stock happens afterwards in ``core.stock_cards``.
"""

from typing import Any

import anthropic

from core.config import Settings
from core.structured_output import ClaudeRequestError, StructuredRequester
from models.analysis_data import MentionedStock, StockMentions
from models.transcript_data import Transcript
from models.video_data import VideoInfo

MAX_TOKENS = 8000
EFFORT = "medium"  # picking names out of a transcript does not need the deepest reasoning

SYSTEM_PROMPT = """你是台灣財經 podcast 的股票擷取助手，要從逐字稿找出節目討論的個別公司。

規則：
- 全部使用繁體中文。
- 只列節目明確討論的個別公司或股票，包含美股；不列大盤指數（加權指數、費半、那斯達克等）、ETF、基金和總體經濟指標。
- 逐字稿由語音辨識或自動字幕產生，公司名稱可能有錯字。名稱明顯是辨識錯誤時，改成正確的名稱。
- 同一家公司只列一次。
- 只根據逐字稿的內容，不加入逐字稿沒有提到的事實。
- ticker 只在逐字稿提到，或你十分確定時才填，否則填 null。
- market 用 tw_listed（上市）、tw_otc（上櫃）、us（美股）、other（韓國、日本、中國等其他國家的公司）；不確定填 null。
- 韓國、日本、中國等外國公司（例如三星電子、SK海力士、豐田）market 填 other，ticker 填 null 或該國原本的代號，不可以填台灣的股票代號；名稱跟台灣公司相同也一樣（台灣另有「三星科技」，與三星電子是不同公司）。
- sentiment 是主持人對該股票的看法，不是你的判斷；沒有明確表態就填 neutral。
- quote 要是逐字稿的原文片段，沒有合適的片段就填 null。
- 節目沒有討論任何個別公司時，stocks 回傳空陣列。
- 不提供你自己的投資建議。"""


class StockFindError(ClaudeRequestError):
    """Raised when the stocks of an episode cannot be found."""


class StockFinder:
    def __init__(self, client: Any, model: str, max_tokens: int = MAX_TOKENS, effort: str = EFFORT):
        self._client = client
        self._model = model
        self._requester = StructuredRequester(client, model, max_tokens, effort, error_cls=StockFindError)

    @property
    def total_usage(self) -> dict[str, int]:
        return self._requester.total_usage

    def find(self, transcript: Transcript, info: VideoInfo | None = None) -> list[MentionedStock]:
        """The stocks the episode discusses, possibly none. Retries once if the reply is malformed."""
        if not transcript.segments:
            raise StockFindError("The transcript is empty")
        prompt = build_transcript_prompt(transcript, info)
        return self._requester.request(SYSTEM_PROMPT, prompt, StockMentions).stocks

    def count_input_tokens(self, transcript: Transcript, info: VideoInfo | None = None) -> int:
        """Input tokens of the request ``find`` would send. Free: it does not run the model."""
        prompt = build_transcript_prompt(transcript, info)
        count = self._client.messages.count_tokens(
            model=self._model, system=SYSTEM_PROMPT, messages=[{"role": "user", "content": prompt}]
        )
        return count.input_tokens


def create_stock_finder(settings: Settings) -> StockFinder:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
    return StockFinder(client, settings.claude_model)


def build_transcript_prompt(transcript: Transcript, info: VideoInfo | None) -> str:
    header = ""
    if info:
        lines = [f"影片標題：{info.title}", f"頻道：{info.channel}"]
        if info.upload_date:
            lines.append(f"日期：{info.upload_date.isoformat()}")
        header = "\n".join(lines) + "\n\n"
    return (
        f"{header}以下是逐字稿（語音辨識或自動字幕產生，可能有錯字，尤其是公司與股票名稱）：\n"
        f"<transcript>\n{transcript.to_text()}\n</transcript>"
    )
