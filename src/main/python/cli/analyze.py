"""Command line: a YouTube link in, ROIC cards for the stocks it discusses out.

    python src/main/python/cli/analyze.py <youtube-link>
    python src/main/python/cli/analyze.py <youtube-link> --estimate
    python src/main/python/cli/analyze.py <youtube-link> --refresh
    python src/main/python/cli/analyze.py --stock AAPL MSFT
    python src/main/python/cli/analyze.py --report [DATE|all]

``--stock`` skips YouTube: it looks the US tickers up directly (needs FMP_API_KEY) and has Claude
fill in the cost of capital and write the judgment text. Nothing is saved for it.

``--report`` writes a PDF summary of the saved results (see ``cli/daily_report.py``). It is free.

A finished run is saved under output/results/<video id>.json. Running the same video again reads
that file and spends nothing; ``--refresh`` ignores it and pays for a new run.

``--estimate`` fetches the captions and counts the tokens of the request, which is free, then
prints what a real run is expected to cost. It never calls the paid parts of the API.
"""

import argparse
import json
import re
import sys
from datetime import date, datetime
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

# Running this file as a script puts only cli/ on the import path; the other packages live one up.
PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from core.config import ConfigError, Settings, load_settings  # noqa: E402
from core.stock_cards import CardBuilder, create_card_builder  # noqa: E402
from core.stock_finder import StockFinder, create_stock_finder  # noqa: E402
from core.structured_output import ClaudeRequestError  # noqa: E402
from models.analysis_data import MentionedStock  # noqa: E402
from models.stock_card_data import StockCard  # noqa: E402
from models.transcript_data import format_timestamp  # noqa: E402
from models.video_data import VideoInfo  # noqa: E402
from providers.finmind import FinmindProvider  # noqa: E402
from providers.fmp import FmpProvider  # noqa: E402
from providers.twse import TwseProvider  # noqa: E402
from services.youtube_service import YoutubeError, YoutubeService  # noqa: E402

CACHE_DIR = "temp"
RESULTS_DIR = "results"

# US$ per million tokens (input, output). From the Claude API price table cached on 2026-09-25;
# check it before trusting a cost for money that matters.
PRICES = {"claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00), "claude-haiku-4-5": (1.00, 5.00)}

# Rough output sizes, thinking included, used only by --estimate. Measured numbers replace them
# in the cost printed after a real run.
FINDER_OUTPUT_TOKENS = (1_500, 4_000)
PER_STOCK_COST = (0.02, 0.05)  # one Claude judgment per listed stock, in US$
ESTIMATE_CALL_COST = (0.01, 0.03)  # the single batched estimate for all listed stocks, in US$

TICKER = re.compile(r"[A-Za-z][A-Za-z0-9.\-]{0,9}")

MARKET = {"tw_listed": "上市", "tw_otc": "上櫃", "us": "美股", "other": "外國"}
VIEW = {"bullish": "看多", "bearish": "看空", "neutral": "沒有明確表態"}
COMPANY_TYPE = {"long_term_compounder": "長期複利", "cyclical_value": "價值／景氣循環", "value_trap": "價值陷阱"}
STATUS = {
    "pending": "計算中",
    "context_only": "只有節目脈絡",
    "partial": "判斷文字產生失敗，只顯示數字",
    "insufficient_data": "資料不足",
    "needs_check": "待確認",
    "unsupported": "ROIC 尚未支援",
}


def main(
    argv: Sequence[str] | None = None,
    *,
    load: Callable[..., Settings] = load_settings,
    youtube_factory: Callable[[], YoutubeService] = YoutubeService,
    finder_factory: Callable[[Settings], StockFinder] = create_stock_finder,
    builder_factory: Callable[[Settings], CardBuilder] | None = None,
    render: Callable[[str, Path], None] | None = None,
    today: Callable[[], date] = date.today,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    parser = argparse.ArgumentParser(description="ROIC cards for the stocks a YouTube episode discusses.")
    parser.add_argument("url", nargs="?", help="YouTube video link")
    parser.add_argument("--stock", nargs="+", metavar="TICKER", help="look up US tickers directly, e.g. AAPL MSFT")
    parser.add_argument("--estimate", action="store_true", help="only count tokens and print the expected cost")
    parser.add_argument("--refresh", action="store_true", help="ignore the saved result and run (and pay) again")
    parser.add_argument(
        "--report", nargs="?", const="today", type=_report_day, metavar="DATE|all",
        help="write a PDF of the saved results from a day (default today, YYYY-MM-DD) or all",
    )
    args = parser.parse_args(argv)
    if (args.url is not None) + (args.stock is not None) + (args.report is not None) != 1:
        parser.error("give one of: a YouTube link, --stock with tickers, or --report")
    if (args.stock or args.report) and (args.estimate or args.refresh):
        parser.error("--estimate and --refresh only apply to a YouTube link")
    if args.stock and not all(TICKER.fullmatch(symbol) for symbol in args.stock):
        parser.error("--stock takes plain US tickers such as AAPL or BRK.B")

    try:
        settings = load()
    except ConfigError as exc:
        print(f"Cannot start: {exc}", file=err)
        return 1
    if args.report:
        from cli import daily_report  # imported here: it imports this module for the shared formatting

        return daily_report.run_report(args.report, settings, render or daily_report.render_pdf, today, out, err)
    if args.stock:
        return run_stocks(args.stock, settings, builder_factory or default_builder, out, err)

    youtube = youtube_factory()
    try:
        info = youtube.fetch_info(args.url)
        print(f"{info.title}\n{info.channel}　{info.upload_date or ''}", file=out)
        results_dir = settings.output_dir / RESULTS_DIR
        if not args.estimate and not args.refresh:
            saved = load_result(results_dir, info.video_id, err)
            if saved:
                print_saved(saved, out)
                return 0
        transcript = youtube.fetch_subtitles(info)
        if transcript is None:
            print(
                "這部影片沒有 zh-TW 字幕，這個工具只用字幕當逐字稿，所以無法繼續。\n"
                "（專案裡有本機 Whisper 轉錄，但很慢，這個指令不使用它。）",
                file=err,
            )
            return 1
        caption_line = (
            f"字幕：{len(transcript.segments):,} 句，{len(transcript.to_text()):,} 字，"
            f"{format_timestamp(transcript.duration_seconds)}"
        )
        print(caption_line, file=out)

        finder = finder_factory(settings)
        if args.estimate:
            print_estimate(settings.claude_model, finder.count_input_tokens(transcript, info), out)
            return 0

        print("找出提到的股票…", file=err)
        mentions = finder.find(transcript, info)
        print(f"找到 {len(mentions)} 檔：{'、'.join(m.name for m in mentions) or '（沒有）'}", file=out)
        builder = (builder_factory or default_builder)(settings)
        print("抓財報並做 ROIC 卡片…", file=err)
        cards = builder.build_cards(mentions)
    except (YoutubeError, ClaudeRequestError) as exc:
        print(f"失敗：{exc}", file=err)
        return 1

    for card in cards:
        print("\n" + format_card(card), file=out)
    usage = {
        name: finder.total_usage[name] + builder.total_usage[name] for name in ("input_tokens", "output_tokens")
    }
    print("\n" + format_cost(settings.claude_model, usage), file=out)
    path = save_result(results_dir, info.video_id, settings.claude_model, caption_line, usage, cards, err, info)
    if path:
        print(f"已存檔：{path}（同一部影片再跑會直接讀檔；要重算請加 --refresh）", file=out)
    return 0


def _report_day(text: str) -> str:
    """The value of --report: "all", or a date such as 2026-11-29. Anything else is a usage error."""
    if text in ("all", "today"):  # "today" is what a bare --report stands for
        return text
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date like 2026-11-29 or 'all'") from None


def run_stocks(
    symbols: list[str], settings: Settings, builder_factory: Callable[[Settings], CardBuilder], out: TextIO, err: TextIO
) -> int:
    if not settings.fmp_api_key.get_secret_value():
        print("查美股需要 FMP 的 API key，請在 .env 設定 FMP_API_KEY。", file=err)
        return 1
    tickers = list(dict.fromkeys(symbol.upper() for symbol in symbols))
    mentions = [MentionedStock(name=ticker, ticker=ticker, market="us") for ticker in tickers]
    builder = builder_factory(settings)
    print("抓財報並做 ROIC 卡片…", file=err)
    try:
        cards = builder.build_cards(mentions)
    except ClaudeRequestError as exc:
        print(f"失敗：{exc}", file=err)
        return 1
    for card in cards:
        print("\n" + format_card(card, from_episode=False), file=out)
    print("\n" + format_cost(settings.claude_model, builder.total_usage), file=out)
    return 0


# ---------------------------------------------------------------- saved results
def save_result(
    results_dir: Path, video_id: str, model: str, caption_line: str, usage: dict[str, int],
    cards: list[StockCard], err: TextIO, info: VideoInfo | None = None,
) -> Path | None:
    """Write the finished run to disk. A failed write only warns: the cards were already printed."""
    payload = {
        "video_id": video_id,
        **(
            {
                "title": info.title, "channel": info.channel,
                "upload_date": info.upload_date.isoformat() if info.upload_date else None, "url": info.url,
            }
            if info else {}
        ),
        "model": model,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "caption_line": caption_line,
        "usage": usage,
        "cards": [card.model_dump(mode="json") for card in cards],
    }
    path = results_dir / f"{video_id}.json"
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"（結果沒能存檔：{exc}）", file=err)
        return None
    return path


def load_result(results_dir: Path, video_id: str, err: TextIO) -> dict | None:
    """The saved run for this video, or None when there is none or the file cannot be used."""
    path = results_dir / f"{video_id}.json"
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["cards"] = [StockCard.model_validate(card) for card in saved["cards"]]
        saved["usage"] = {name: int(saved["usage"][name]) for name in ("input_tokens", "output_tokens")}
        saved["model"], saved["caption_line"], saved["saved_at"]  # noqa: B018 - required keys
    except (OSError, ValueError, KeyError, TypeError) as exc:  # ValueError covers bad JSON and bad cards
        print(f"（存檔 {path.name} 讀不了，重新計算：{exc}）", file=err)
        return None
    return saved


def print_saved(saved: dict, out: TextIO) -> None:
    cards: list[StockCard] = saved["cards"]
    print(saved["caption_line"], file=out)
    print(f"讀取已存結果（{saved['saved_at']}，模型 {saved['model']}），這次沒有花費。", file=out)
    print(f"找到 {len(cards)} 檔：{'、'.join(c.mention.name for c in cards) or '（沒有）'}", file=out)
    for card in cards:
        print("\n" + format_card(card), file=out)
    print("\n當時的" + format_cost(saved["model"], saved["usage"]), file=out)


def default_builder(settings: Settings) -> CardBuilder:
    cache_dir = settings.output_dir / CACHE_DIR
    key = settings.fmp_api_key.get_secret_value()
    us_provider = FmpProvider(key, cache_dir=cache_dir) if key else None  # no key: US stays unsupported
    token = settings.finmind_api_token.get_secret_value()
    finmind = FinmindProvider(token, cache_dir=cache_dir) if token else None  # no token: exchange data only
    return create_card_builder(settings, TwseProvider(cache_dir=cache_dir), us_provider, finmind)


# ---------------------------------------------------------------- cost
def cost_of(model: str, usage: dict[str, int]) -> float | None:
    prices = PRICES.get(model)
    if prices is None:
        return None
    return usage["input_tokens"] * prices[0] / 1e6 + usage["output_tokens"] * prices[1] / 1e6


def print_estimate(model: str, input_tokens: int, out: TextIO) -> None:
    prices = PRICES.get(model)
    print(f"\n模型：{model}", file=out)
    print(f"找股票這一步的輸入：{input_tokens:,} token（官方計算，含系統提示詞，不含輸出格式的少量額外開銷）", file=out)
    if prices is None:
        print("這個模型不在價格表裡，無法換算費用。", file=out)
        return
    low_in = input_tokens * prices[0] / 1e6
    low = low_in + FINDER_OUTPUT_TOKENS[0] * prices[1] / 1e6
    high = low_in + FINDER_OUTPUT_TOKENS[1] * prices[1] / 1e6
    print(f"找股票：約 US${low:.3f}–{high:.3f}（輸出以 {FINDER_OUTPUT_TOKENS[0]:,}–{FINDER_OUTPUT_TOKENS[1]:,} token 估，含思考）", file=out)
    print(
        f"每檔上市股票再加約 US${PER_STOCK_COST[0]:.2f}–{PER_STOCK_COST[1]:.2f}，"
        f"另有一次批次估計約 US${ESTIMATE_CALL_COST[0]:.2f}–{ESTIMATE_CALL_COST[1]:.2f}。"
        "上櫃與美股只顯示脈絡，不花錢。",
        file=out,
    )
    print("以上是預估，實際用量會在正式執行後印出。", file=out)


def format_cost(model: str, *usages: dict[str, int]) -> str:
    total = {name: sum(usage[name] for usage in usages) for name in ("input_tokens", "output_tokens")}
    cost = cost_of(model, total)
    line = f"實際用量：輸入 {total['input_tokens']:,} + 輸出 {total['output_tokens']:,} token（不含因格式錯誤而重試的回覆）"
    return line + (f"，約 US${cost:.3f}" if cost is not None else "")


# ---------------------------------------------------------------- cards
def format_card(card: StockCard, from_episode: bool = True) -> str:
    """One card as text. A card looked up by ticker has no host, so it prints no host view."""
    mention = card.mention
    head = f"■ {mention.name}"
    if mention.ticker and mention.ticker != mention.name:
        head += f" {mention.ticker}"
    if mention.market:
        head += f"（{MARKET[mention.market]}）"
    if from_episode:
        head += f"　主持人：{VIEW[mention.sentiment]}"
    lines = [head]
    if mention.quote:
        lines.append(f"  「{mention.quote}」")

    numbers = card.numbers
    if numbers is None:
        lines.append(f"  {STATUS.get(card.status, card.status)}" + (f"：{card.note}" if card.note else ""))
        return "\n".join(lines)

    estimated = set(numbers.estimated_fields)
    unit = "億美元" if numbers.currency == "USD" else "億"
    money = "億美元" if numbers.currency == "USD" else "億元"
    tag = lambda field: "（估）" if field in estimated else ""  # noqa: E731
    lines.append(
        f"  股價 {numbers.price:,.2f}　ROIC {_pct(numbers.roic)}{tag('roic')}　"
        f"資金成本 {_pct(numbers.wacc)}{tag('wacc')}　差距 {_pct(numbers.spread, signed=True)}{tag('spread')}"
    )
    if numbers.roic_run_rate is not None and numbers.roic is not None:
        lines.append(
            f"  ROIC 兩種算法：四季合計 {_pct(numbers.roic)}{tag('roic')}（稅後營業利益 {numbers.nopat_annualized:,.0f} {unit}）／"
            f"最新單季年化 {_pct(numbers.roic_run_rate)}{tag('roic_run_rate')}（{numbers.nopat_run_rate:,.0f} {unit}）"
        )
    lines.append(
        f"  市值 {numbers.market_cap:,.0f} {unit}　本益比 {_ratio(numbers.pe_annualized)}　股價淨值比 {_ratio(numbers.pb)}　"
        "現金流 資料不足"
    )
    if numbers.scenario_roic:
        names = {"trough": "谷底", "mid": "中位", "peak": "高點"}
        lines.append("  情境 ROIC（估）：" + "、".join(f"{names.get(k, k)} {_pct(v)}" for k, v in numbers.scenario_roic.items()))
    if card.estimates:
        given = card.estimates
        margins = given.scenario_opm
        if numbers.peak_margin_raised:
            lines.append(
                f"  （Claude 估的高點營業利益率 {_pct(margins.peak)} 低於現況，高點情境改取現況 {_pct(numbers.operating_margin)}）"
            )
        reported = numbers.interest_debt is not None and "invested_capital" not in estimated
        if reported:
            leases = "含租賃" if numbers.currency == "USD" else "不含租賃"
            lines.append(f"  官方數字：有息負債 {numbers.interest_debt:,.0f}、現金 {numbers.cash:,.0f}（{money}，{leases}）")
        guess = "" if reported else f"有息負債 {given.interest_debt:,.0f}　現金 {given.cash:,.0f}　"
        lines.append(
            f"  Claude 的估計（{'比率' if reported else f'{money}／比率'}）：{guess}"
            f"資金成本 {_pct(given.wacc)}　營業利益率 谷底 {_pct(margins.trough)}／中位 {_pct(margins.mid)}／高點 {_pct(margins.peak)}"
        )
    if numbers.incomplete:
        lines.append("  ※ 沒有取得有息負債與現金的估計，ROIC 只用權益計算，可能偏高")
    if card.judgment:
        judgment = card.judgment
        lines += [
            f"  公司型態：{COMPANY_TYPE[judgment.company_type]}（{judgment.company_type_note}）",
            f"  賺錢能力：{judgment.economics}",
            f"  能撐多久：{judgment.duration}",
            f"  價值流向：{judgment.governance}",
        ]
        lines += [f"  盲點：{spot}" for spot in judgment.blind_spots]
    if card.status != "ready":
        lines.append(f"  [{STATUS.get(card.status, card.status)}]")
    if card.note:
        lines.append(f"  註：{card.note}")
    return "\n".join(lines)


def _pct(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value * 100:+.1f}%" if signed else f"{value * 100:.1f}%"


def _ratio(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f} 倍"


if __name__ == "__main__":
    raise SystemExit(main())
