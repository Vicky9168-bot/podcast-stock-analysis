"""A PDF summary of the results saved under output/results/, for one day or for all of them.

    python src/main/python/cli/analyze.py --report              # results saved today
    python src/main/python/cli/analyze.py --report 2026-11-28   # results saved on that day
    python src/main/python/cli/analyze.py --report all

Nothing is fetched and nothing is paid for: the page is written from what ``analyze.py`` already
saved. The page is HTML printed to PDF by headless Chrome, which brings the Chinese fonts and needs
no extra Python package; the HTML is kept next to the PDF as a fallback.
"""

import html
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any, TextIO

from cli.analyze import COMPANY_TYPE, MARKET, RESULTS_DIR, VIEW, STATUS, _pct, _ratio, cost_of, load_result
from core.config import Settings
from models.stock_card_data import StockCard

REPORTS_DIR = "reports"
CHROME_TIMEOUT_SECONDS = 90
CHROME_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)
CHROME_COMMANDS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")
ESTIMATE_MARK = '<sup class="est">估</sup>'

Render = Callable[[str, Path], None]


class ReportError(Exception):
    """Raised when the PDF cannot be made."""


# ---------------------------------------------------------------- which results
def select_results(results_dir: Path, day: date | None, err: TextIO) -> list[dict[str, Any]]:
    """Saved runs from that day (or every run when ``day`` is None), newest first. Bad files are skipped."""
    if not results_dir.is_dir():
        return []
    chosen = []
    for path in sorted(results_dir.glob("*.json")):
        saved = load_result(results_dir, path.stem, err)
        if saved is None:
            continue
        try:
            saved_on = datetime.fromisoformat(saved["saved_at"]).date()
        except ValueError:
            print(f"（存檔 {path.name} 的存檔時間讀不了，略過）", file=err)
            continue
        if day is None or saved_on == day:
            chosen.append(saved)
    return sorted(chosen, key=lambda saved: saved["saved_at"], reverse=True)


def run_report(arg: str, settings: Settings, render: Render, today: Callable[[], date], out: TextIO, err: TextIO) -> int:
    """``arg`` is "today", "all" or an ISO date. Returns the process exit code."""
    day = None if arg == "all" else today() if arg == "today" else date.fromisoformat(arg)
    label = "all" if day is None else day.isoformat()
    results = select_results(settings.output_dir / RESULTS_DIR, day, err)
    if not results:
        print(f"{'全部' if day is None else label} 沒有已存的結果。先用影片連結跑一次，結果會存在 output/results/。", file=err)
        return 1
    path = settings.output_dir / REPORTS_DIR / f"summary_{label}.pdf"
    try:
        render(build_html(results, label if day else "全部"), path)
    except ReportError as exc:
        print(f"失敗：{exc}", file=err)
        return 1
    print(f"已輸出：{path}", file=out)
    return 0


# ---------------------------------------------------------------- the page
CSS = """
@page { size: A4; margin: 14mm 13mm; }
* { box-sizing: border-box; }
body { font-family: "PingFang TC", "Noto Sans TC", "Heiti TC", sans-serif; font-size: 9.5pt; line-height: 1.55; color: #1d2428; margin: 0; }
h1 { font-size: 20pt; margin: 0 0 2pt; letter-spacing: .02em; }
h2 { font-size: 13pt; margin: 18pt 0 3pt; padding-top: 8pt; border-top: 2px solid #0f5c63; }
h3 { font-size: 11pt; margin: 0; }
h4 { font-size: 9.5pt; margin: 8pt 0 1pt; color: #0f5c63; }
a { color: #0f5c63; }
.lead { color: #5b676d; margin: 0 0 10pt; }
.meta { color: #5b676d; font-size: 8.5pt; margin: 0 0 6pt; }
table { width: 100%; border-collapse: collapse; margin: 6pt 0 4pt; font-size: 8.5pt; }
th { text-align: left; font-weight: 600; color: #5b676d; border-bottom: 1.5px solid #1d2428; padding: 3pt 4pt; }
td { padding: 3.5pt 4pt; border-bottom: .5px solid #cfd6d9; vertical-align: top; }
td.n, th.n { text-align: right; white-space: nowrap; }
td:nth-child(2), td:nth-child(3) { white-space: nowrap; }
td.note { color: #5b676d; }
.card { margin: 9pt 0; padding: 7pt 9pt; border-left: 3px solid #0f5c63; background: #f4f7f7; break-inside: avoid; }
.card header { display: flex; justify-content: space-between; align-items: baseline; gap: 8pt; }
.tag { font-size: 8pt; color: #5b676d; font-weight: 400; margin-left: 4pt; }
.quote { color: #5b676d; margin: 2pt 0 4pt; }
dl.m { display: grid; grid-template-columns: repeat(2, 1fr); gap: 2pt 18pt; margin: 4pt 0; }
dl.m div { display: flex; justify-content: space-between; gap: 6pt; border-bottom: .5px solid #d9e0e2; padding: 1pt 0; }
dl.m dt { color: #5b676d; } dl.m dd { margin: 0; font-weight: 600; white-space: nowrap; }
.est { font-size: 7pt; color: #b4540a; margin-left: 1pt; }
p { margin: 2pt 0; }
ul { margin: 2pt 0 0 14pt; padding: 0; }
.note-line { color: #5b676d; font-size: 8.5pt; }
footer { margin-top: 18pt; padding-top: 6pt; border-top: .5px solid #cfd6d9; color: #5b676d; font-size: 8pt; }
"""


def build_html(episodes: list[dict[str, Any]], label: str) -> str:
    cards = sum(len(episode["cards"]) for episode in episodes)
    costs = [cost_of(episode["model"], episode["usage"]) for episode in episodes]
    cost = f"約 US${sum(costs):.3f}" if all(c is not None for c in costs) else "費用不明"
    body = "".join(_episode(episode) for episode in episodes)
    return (
        '<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">'
        f"<title>財經 Podcast 總結 {_e(label)}</title><style>{CSS}</style></head><body>"
        f"<h1>財經 Podcast 總結　{_e(label)}</h1>"
        f'<p class="lead">{len(episodes)} 集、{cards} 檔股票　Claude 費用合計{cost}</p>'
        f"{body}"
        "<footer>「估」表示該數字用到 Claude 的估計（資金成本、景氣情境利潤率，以及沒有官方財報時的負債與現金），"
        "不是財報數字；沒有「估」的是財報算出來的。ROIC 以扣掉現金後的投入資本計算，現金流資料目前不足。"
        "台股財報來自證交所與 FinMind（有息負債不含租賃），美股來自 Financial Modeling Prep（含租賃）。"
        "這份文件是程式整理的分析輔助，不是買賣建議。</footer></body></html>"
    )


def _e(text: object) -> str:
    return html.escape(str(text))


def _episode(episode: dict[str, Any]) -> str:
    video_id = episode["video_id"]
    url = episode.get("url") or f"https://www.youtube.com/watch?v={video_id}"
    title = episode.get("title") or f"影片 {video_id}"
    cost = cost_of(episode["model"], episode["usage"])
    meta = "　".join(
        part
        for part in (
            _e(episode["channel"]) if episode.get("channel") else "",
            _e(episode["upload_date"]) if episode.get("upload_date") else "",
            _e(episode["caption_line"]),
            f"費用約 US${cost:.3f}" if cost is not None else "",
        )
        if part
    )
    cards: list[StockCard] = episode["cards"]
    detail = "".join(_card(card) for card in cards if card.numbers is not None)
    return (
        f'<h2><a href="{_e(url)}">{_e(title)}</a></h2><p class="meta">{meta}</p>'
        f"{_table(cards)}{detail}"
    )


def _table(cards: list[StockCard]) -> str:
    head = "".join(
        f'<th class="{cls}">{text}</th>'
        for text, cls in (("股票", ""), ("市場", ""), ("主持人", ""), ("ROIC", "n"), ("資金成本", "n"), ("差距", "n"), ("本益比", "n"), ("狀態", ""))
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(_row(card) for card in cards)}</tbody></table>"


def _row(card: StockCard) -> str:
    mention, numbers = card.mention, card.numbers
    name = _e(mention.name) + (f'<span class="tag">{_e(mention.ticker)}</span>' if mention.ticker else "")
    market = MARKET[mention.market] if mention.market else ""
    cells = [name, market, VIEW[mention.sentiment]]
    if numbers is None:
        note = STATUS.get(card.status, card.status) + (f"：{card.note}" if card.note else "")
        return _tr(cells, ["", "", "", "", "", ""], f'<td class="note">{_e(note)}</td>')
    estimated = set(numbers.estimated_fields)
    figures = [
        _marked(_pct(numbers.roic), "roic", estimated),
        _marked(_pct(numbers.wacc), "wacc", estimated),
        _marked(_pct(numbers.spread, signed=True), "spread", estimated),
        _ratio(numbers.pe_annualized),
    ]
    status = "" if card.status == "ready" else STATUS.get(card.status, card.status)
    return _tr(cells, figures, f'<td class="note">{_e(status)}</td>')


def _tr(cells: list[str], figures: list[str], last: str) -> str:
    left = "".join(f"<td>{cell}</td>" if i == 0 else f"<td>{_e(cell)}</td>" for i, cell in enumerate(cells))
    right = "".join(f'<td class="n">{figure}</td>' for figure in figures[:4])
    if not any(figures):
        return f"<tr>{left}<td></td><td></td><td></td><td></td>{last}</tr>"
    return f"<tr>{left}{right}{last}</tr>"


def _marked(text: str, field: str, estimated: set[str]) -> str:
    return text + (ESTIMATE_MARK if field in estimated else "")


def _card(card: StockCard) -> str:
    mention, numbers = card.mention, card.numbers
    estimated = set(numbers.estimated_fields)
    unit = "億美元" if numbers.currency == "USD" else "億"
    amount = lambda value: f"{value:,.0f} {unit}"  # noqa: E731
    metric = lambda label, value, field=None: (  # noqa: E731
        f"<div><dt>{label}</dt><dd>{value}{ESTIMATE_MARK if field in estimated else ''}</dd></div>"
    )
    both = numbers.roic_run_rate is not None  # the latest quarter is known: show it beside the year's total
    rows = [
        metric("ROIC（四季合計）" if both else "ROIC", _pct(numbers.roic), "roic"),
        metric("ROIC（最新單季年化）", _pct(numbers.roic_run_rate), "roic_run_rate") if both else "",
        metric("資金成本 WACC", _pct(numbers.wacc), "wacc"),
        metric("與資金成本的差", _pct(numbers.spread, signed=True), "spread"),
        metric("稅後營業利益（四季合計）" if both else "年化稅後營業利益", amount(numbers.nopat_annualized)),
        metric("稅後營業利益（最新單季年化）", amount(numbers.nopat_run_rate)) if both else "",
        metric("投入資本", amount(numbers.invested_capital), "invested_capital"),
        metric("市值", amount(numbers.market_cap)),
        metric("企業價值", amount(numbers.enterprise_value), "enterprise_value"),
        metric("本益比（年化）", _ratio(numbers.pe_annualized)),
        metric("股價淨值比", _ratio(numbers.pb)),
    ]
    if numbers.interest_debt is not None and "invested_capital" not in estimated:
        leases = "含租賃" if numbers.currency == "USD" else "不含租賃"
        rows += [metric(f"官方有息負債（{leases}）", amount(numbers.interest_debt)), metric("官方現金", amount(numbers.cash))]
    if numbers.scenario_roic:
        names = {"trough": "谷底", "mid": "中位", "peak": "高點"}
        scenarios = "　".join(f"{names.get(k, k)} {_pct(v)}" for k, v in numbers.scenario_roic.items())
        rows.append(f'<div><dt>情境 ROIC</dt><dd>{scenarios}{ESTIMATE_MARK}</dd></div>')
    header = (
        f'<header><h3>{_e(mention.name)}<span class="tag">{_e(mention.ticker or "")}'
        f"{'　' + MARKET[mention.market] if mention.market else ''}　主持人：{VIEW[mention.sentiment]}</span></h3>"
        f'<span class="tag">股價 {numbers.price:,.2f}</span></header>'
    )
    quote = f'<p class="quote">「{_e(mention.quote)}」</p>' if mention.quote else ""
    raised = (
        f'<p class="note-line">高點情境取目前營業利益率 {_pct(numbers.operating_margin)}（Claude 估計的高點低於現況）</p>'
        if numbers.peak_margin_raised
        else ""
    )
    note = f'<p class="note-line">{_e(card.note)}</p>' if card.note else ""
    return f'<section class="card">{header}{quote}<dl class="m">{"".join(rows)}</dl>{raised}{_judgment(card)}{note}</section>'


def _judgment(card: StockCard) -> str:
    judgment = card.judgment
    if judgment is None:
        return f'<p class="note-line">{_e(STATUS.get(card.status, card.status))}</p>'
    spots = "".join(f"<li>{_e(spot)}</li>" for spot in judgment.blind_spots)
    return (
        f"<h4>公司型態：{COMPANY_TYPE[judgment.company_type]}</h4><p>{_e(judgment.company_type_note)}</p>"
        f"<h4>賺錢能力</h4><p>{_e(judgment.economics)}</p>"
        f"<h4>能撐多久</h4><p>{_e(judgment.duration)}</p>"
        f"<h4>價值流向</h4><p>{_e(judgment.governance)}</p>"
        + (f"<h4>盲點</h4><ul>{spots}</ul>" if spots else "")
    )


# ---------------------------------------------------------------- printing it
def find_chrome() -> str | None:
    override = os.environ.get("CHROME_PATH", "").strip()
    if override and Path(override).is_file():
        return override
    for path in CHROME_PATHS:
        if Path(path).is_file():
            return path
    for command in CHROME_COMMANDS:
        found = shutil.which(command)
        if found:
            return found
    return None


def render_pdf(html_text: str, pdf_path: Path, chrome: str | None = None, run: Callable[..., Any] = subprocess.run) -> None:
    """Write the HTML next to ``pdf_path`` and print it to PDF with headless Chrome."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_path = pdf_path.with_suffix(".html")
    html_path.write_text(html_text, encoding="utf-8")
    chrome = chrome or find_chrome()
    if chrome is None:
        raise ReportError(
            f"找不到 Chrome，沒辦法轉成 PDF。網頁版已存成 {html_path}，可以用瀏覽器開啟後列印成 PDF；"
            "Chrome 裝在別處的話，請用環境變數 CHROME_PATH 指定。"
        )
    pdf_path.unlink(missing_ok=True)  # a leftover from an earlier run must not pass for this one
    profile = Path(tempfile.mkdtemp(prefix="chrome-report-", dir=pdf_path.parent))  # never touch the user's own browser profile
    command = [
        chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
        f"--user-data-dir={profile}", f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri(),
    ]
    log_path = profile / "chrome.log"
    try:
        # Output goes to a file, not a pipe: Chrome's helper processes keep a pipe open after it has
        # finished, which would leave this call waiting for them.
        with log_path.open("w", encoding="utf-8") as log:
            run(command, stdout=log, stderr=log, timeout=CHROME_TIMEOUT_SECONDS)
        made = pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF")
        detail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines() if log_path.exists() else []
    except subprocess.TimeoutExpired:
        raise ReportError(f"Chrome 超過 {CHROME_TIMEOUT_SECONDS} 秒沒有完成。網頁版在 {html_path}") from None
    except OSError as exc:
        raise ReportError(f"Chrome 無法執行：{exc}。網頁版在 {html_path}") from None
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    if not made:
        raise ReportError(f"Chrome 沒有產生 PDF（{detail[-1] if detail else '沒有錯誤訊息'}）。網頁版在 {html_path}")
