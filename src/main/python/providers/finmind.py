"""Fetches Taiwan company filings from FinMind, for listed and over-the-counter companies alike.

Only fetches and reshapes data; the ROIC formulas live in ``core.roic``. Unlike the exchange's
bulk files, FinMind publishes the balance sheet's debt and cash lines, so the numbers it returns
are the filing's own and nothing about debt or cash has to be estimated. Per company it makes four
requests (balance sheet, income statement, price, shares issued) after one shared company list;
every answer is cached on disk for the day.

Income statements are single quarters, so the last four are added up to a full year and nothing is
annualised. Debt is the interest-bearing lines the balance sheet names (short-term loans, bonds,
long-term loans, the part due within a year); lease liabilities are not broken out by the source
and are not included. Amounts become 億元 (1e8 TWD).
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from core.roic import Financials
from providers.twse import REASON_FINANCIAL, REASON_INCOMPLETE, CompanyData, Resolution, resolve_name

BASE_URL = "https://api.finmindtrade.com/api/v4/data"
TWD_TO_YI = 1e-8  # 1 億 = 1e8
REQUEST_TIMEOUT_SECONDS = 40
DEFAULT_ATTEMPTS = 3
RETRY_PAUSE_SECONDS = 1.5
QUARTERS = 4
MIN_QUARTER_GAP_DAYS = 60  # consecutive quarter ends are about 90 days apart
MAX_QUARTER_GAP_DAYS = 120  # more means a quarter is missing in between
BALANCE_WINDOW_DAYS = 200  # long enough to reach the latest filing even when it is filed late
INCOME_WINDOW_DAYS = 540  # six quarters back, so four complete ones are always inside
RECENT_WINDOW_DAYS = 14  # a price or share count only needs the latest day, and holidays leave gaps

REASON_NOT_COVERED = "FinMind 沒有這家公司的資料"

DEBT_LINES = ("ShorttermBorrowings", "BondsPayable", "LongtermBorrowings", "LongtermLiabilitiesCurrentPortion")
CASH_LINE = "CashAndCashEquivalents"

Fetcher = Callable[[str, dict[str, str]], Any]  # (dataset, params) -> the parsed response body


class FinmindError(Exception):
    """Raised when FinMind cannot be reached or answers with something unusable. Never carries the token."""


def _http_get_json(token: str) -> Fetcher:
    """A fetcher that sends the token as a header. Messages are written here and never repeat it."""

    def fetch(dataset: str, params: dict[str, str]) -> Any:
        url = f"{BASE_URL}?{urllib.parse.urlencode({'dataset': dataset, **params})}"
        request = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {token}", "User-Agent": "stock-podcast-app"}
        )
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                body = json.load(response)
        except urllib.error.HTTPError as exc:
            raise _http_error(exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise FinmindError("連不上 FinMind（網路問題）") from None
        except ValueError:
            raise FinmindError("FinMind 回傳的內容不是 JSON") from None
        if isinstance(body, dict) and body.get("status", 200) != 200:
            if body["status"] == 402:
                raise _http_error(402)
            raise FinmindError(f"FinMind 拒絕了這個請求（帳號權限或參數問題）：{body.get('msg', '')}")
        return body

    return fetch


def _http_error(status: int) -> FinmindError:
    if status == 402:
        return FinmindError("FinMind 今天的請求額度用完了")
    if status in (401, 403):
        return FinmindError("FinMind 拒絕了請求，請檢查 .env 的 FINMIND_API_TOKEN")
    return FinmindError(f"FinMind 回應錯誤 {status}")


class FinmindProvider:
    def __init__(
        self,
        token: str,
        fetcher: Fetcher | None = None,
        cache_dir: Path | None = None,
        today: Callable[[], date] = date.today,
        sleep: Callable[[float], None] = time.sleep,
        attempts: int = DEFAULT_ATTEMPTS,
    ):
        self._fetcher = fetcher or _http_get_json(token)
        self._cache_dir = cache_dir
        self._today = today
        self._sleep = sleep
        self._attempts = attempts
        self._companies: dict[str, CompanyData] = {}
        self._listing: dict[str, dict[str, Any]] | None = None

    # ------------------------------------------------------------------ over-the-counter names
    def resolve_otc(self, name: str, ticker: str | None = None) -> Resolution:
        """Match a mentioned name to an over-the-counter company, with the same rules as listed ones."""
        names = {code: entry["name"] for code, entry in self._info().items() if entry["type"] == "tpex"}
        return resolve_name(names, name, ticker, kind="上櫃")

    # ------------------------------------------------------------------ one company
    def get_company(self, code: str) -> CompanyData:
        """Numbers for one Taiwan company, or a company without financials and the reason why."""
        code = code.strip()
        if code not in self._companies:
            self._companies[code] = self._build(code)
        return self._companies[code]

    def _build(self, code: str) -> CompanyData:
        entry = self._info().get(code)
        if entry is None:
            return CompanyData(code=code, name=code, industry="", unavailable_reason=REASON_NOT_COVERED)
        base = {"code": code, "name": entry["name"], "industry": entry["industry"]}
        if entry["financial"]:
            return CompanyData(**base, unavailable_reason=REASON_FINANCIAL)

        today = self._today()
        balance = self._rows("TaiwanStockBalanceSheet", code, today - timedelta(days=BALANCE_WINDOW_DAYS))
        income = self._rows("TaiwanStockFinancialStatements", code, today - timedelta(days=INCOME_WINDOW_DAYS))
        recent = today - timedelta(days=RECENT_WINDOW_DAYS)
        prices = self._rows("TaiwanStockPrice", code, recent)
        shares = self._rows("TaiwanStockShareholding", code, recent)

        price, price_date = _latest_price(prices)
        base.update(price=price, price_date=price_date)
        financials, period = _build_financials(income, balance, shares)
        if financials is None:
            return CompanyData(**base, unavailable_reason=REASON_INCOMPLETE)
        return CompanyData(**base, financials=financials, period_label=f"{period} 止最近四季")

    # ------------------------------------------------------------------ the shared company list
    def _info(self) -> dict[str, dict[str, Any]]:
        """code -> name, market type ("twse"/"tpex"), industry, and whether it is a financial company."""
        if self._listing is None:
            listing: dict[str, dict[str, Any]] = {}
            for row in self._cached("TaiwanStockInfo", None, {}):
                entry = listing.setdefault(
                    row["stock_id"],
                    {"name": row["stock_name"], "type": row["type"], "industry": row["industry_category"], "financial": False},
                )
                entry["financial"] = entry["financial"] or "金融" in row["industry_category"]  # a code can list several
            self._listing = listing
        return self._listing

    # ------------------------------------------------------------------ requests and cache
    def _rows(self, dataset: str, code: str, start: date) -> list[dict[str, Any]]:
        return self._cached(dataset, code, {"data_id": code, "start_date": start.isoformat()})

    def _cached(self, dataset: str, code: str | None, params: dict[str, str]) -> list[dict[str, Any]]:
        path = self._cache_path(dataset, code)
        rows = self._read_cache(path)
        if rows is None:
            rows = self._fetch(dataset, params)
            self._write_cache(path, rows)
        return rows

    def _fetch(self, dataset: str, params: dict[str, str]) -> list[dict[str, Any]]:
        last: FinmindError | None = None
        for attempt in range(self._attempts):
            if attempt:
                self._sleep(RETRY_PAUSE_SECONDS * attempt)
            try:
                body = self._fetcher(dataset, params)
            except FinmindError as exc:
                last = exc
                continue
            rows = body.get("data") if isinstance(body, dict) else None
            if not isinstance(rows, list):
                last = FinmindError("FinMind 回傳的格式不是預期的樣子")
                continue
            return rows
        raise last or FinmindError("FinMind 沒有回應")

    def _cache_path(self, dataset: str, code: str | None) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"finmind_{dataset}_{code or 'all'}_{self._today().isoformat()}.json"

    @staticmethod
    def _read_cache(path: Path | None) -> list[dict[str, Any]] | None:
        if path is None or not path.exists():
            return None
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # an unreadable cache file just means fetching again
        return rows if isinstance(rows, list) else None

    @staticmethod
    def _write_cache(path: Path | None, rows: list[dict[str, Any]]) -> None:
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # the cache only saves requests; failing to write it must not fail the run


def _latest_price(rows: list[dict[str, Any]]) -> tuple[float | None, date | None]:
    for row in sorted(rows, key=lambda r: r["date"], reverse=True):
        close = row.get("close")
        if isinstance(close, (int, float)) and close > 0:
            return float(close), date.fromisoformat(row["date"])
    return None, None


def _by_date(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """date -> {line type -> value}."""
    table: dict[str, dict[str, float]] = {}
    for row in rows:
        if isinstance(row.get("value"), (int, float)):
            table.setdefault(row["date"], {})[row["type"]] = float(row["value"])
    return table


def _build_financials(
    income: list[dict[str, Any]], balance: list[dict[str, Any]], shares: list[dict[str, Any]]
) -> tuple[Financials | None, str | None]:
    """Trailing-four-quarter figures plus the latest balance sheet, or None when anything is missing."""
    quarters = _by_date(income)
    dates = sorted(quarters)[-QUARTERS:]
    if len(dates) < QUARTERS:
        return None, None
    gaps = [(date.fromisoformat(b) - date.fromisoformat(a)).days for a, b in zip(dates, dates[1:])]
    if any(not MIN_QUARTER_GAP_DAYS <= gap <= MAX_QUARTER_GAP_DAYS for gap in gaps):
        return None, None
    rows = [quarters[d] for d in dates]

    sheets = _by_date(balance)
    issued = [r["NumberOfSharesIssued"] for r in sorted(shares, key=lambda r: r["date"]) if r.get("NumberOfSharesIssued")]
    if not sheets or not issued:
        return None, None
    sheet = sheets[max(sheets)]
    try:
        revenue = sum(r["Revenue"] for r in rows)
        operating_income = sum(r["OperatingIncome"] for r in rows)
        equity, cash = sheet["Equity"], sheet[CASH_LINE]
    except KeyError:
        return None, None

    pretax = sum(r.get("PreTaxIncome", 0.0) for r in rows) if all("PreTaxIncome" in r for r in rows) else None
    tax = sum(r.get("TAX", 0.0) for r in rows) if all("TAX" in r for r in rows) else None
    tax_rate = tax / pretax if pretax and tax is not None and pretax > 0 and 0 <= tax / pretax <= 1 else None
    eps = sum(r["EPS"] for r in rows) if all("EPS" in r for r in rows) else None
    parent_equity = sheet.get("EquityAttributableToOwnersOfParent")
    share_count = float(issued[-1])
    if share_count <= 0:
        return None, None

    financials = Financials(
        quarter=QUARTERS,
        revenue=revenue * TWD_TO_YI,
        operating_income=operating_income * TWD_TO_YI,
        tax_rate=tax_rate,
        equity_total=equity * TWD_TO_YI,
        nci=sheet.get("NoncontrollingInterests", 0.0) * TWD_TO_YI,
        eps_ytd=eps,
        bvps=parent_equity / share_count if parent_equity is not None else None,
        shares_m=share_count / 1e6,
        interest_debt=sum(sheet.get(line, 0.0) for line in DEBT_LINES) * TWD_TO_YI,
        cash=cash * TWD_TO_YI,
        latest_quarter_revenue=rows[-1]["Revenue"] * TWD_TO_YI,
        latest_quarter_operating_income=rows[-1]["OperatingIncome"] * TWD_TO_YI,
    )
    return financials, dates[-1]
