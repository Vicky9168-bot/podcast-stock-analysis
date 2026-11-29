"""Fetches US company filings from Financial Modeling Prep (free plan).

Only fetches and reshapes data; the ROIC formulas live in ``core.roic``. Per company it makes three
requests: the profile (name, sector, price, market cap), the last four quarterly income statements
and the latest quarterly balance sheet. Four quarters add up to a full year, so unlike the Taiwan
data nothing has to be annualised, and the balance sheet reports debt and cash itself.

Amounts become 億美元 (1e8 USD). The free plan covers only some symbols and answers HTTP 402 for
the rest; FMP gives the same answer for a symbol that does not exist, so both read "not covered".
Financial companies and ADRs are refused, as their statements do not fit the formulas.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from core.roic import Financials
from providers.twse import CompanyData

BASE_URL = "https://financialmodelingprep.com/stable"
USD_TO_YI = 1e-8  # 1 億 = 1e8
REQUEST_TIMEOUT_SECONDS = 40
DEFAULT_ATTEMPTS = 3
RETRY_PAUSE_SECONDS = 1.5
QUARTERS = 4
MAX_SPAN_DAYS = 400  # four consecutive quarters end about 270 days apart; more means a gap
MIN_QUARTER_GAP_DAYS = 60

REASON_NOT_COVERED = "資料來源未涵蓋"
REASON_FINANCIAL = "金融業財報格式不同，尚未支援"
REASON_ADR = "美國存託憑證（ADR）或非美元財報，尚未支援"
REASON_INCOMPLETE = "財報欄位不完整，無法計算"

Fetcher = Callable[[str], Any]  # url -> parsed JSON


class FmpError(Exception):
    """Raised when FMP cannot be reached or answers with something unusable. Never carries the key."""


class FmpNotCovered(Exception):
    """The plan does not include this symbol (HTTP 402). Not an outage, so it is never retried."""


def _http_get_json(url: str) -> Any:
    """GET one URL. Error messages are written here and never repeat the URL, which holds the key."""
    request = urllib.request.Request(url, headers={"User-Agent": "stock-podcast-app"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 402:
            raise FmpNotCovered("not in the plan") from None
        if exc.code in (401, 403):
            raise FmpError("FMP 拒絕了請求，請檢查 .env 的 FMP_API_KEY") from None
        if exc.code == 429:
            raise FmpError("FMP 請求太頻繁或今天的免費額度用完了") from None
        raise FmpError(f"FMP 回應錯誤 {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise FmpError("連不上 FMP（網路問題）") from None
    except ValueError:
        raise FmpError("FMP 回傳的內容不是 JSON") from None


class FmpProvider:
    def __init__(
        self,
        api_key: str,
        fetcher: Fetcher = _http_get_json,
        cache_dir: Path | None = None,
        today: Callable[[], date] = date.today,
        sleep: Callable[[float], None] = time.sleep,
        attempts: int = DEFAULT_ATTEMPTS,
    ):
        self._api_key = api_key
        self._fetcher = fetcher
        self._cache_dir = cache_dir
        self._today = today
        self._sleep = sleep
        self._attempts = attempts
        self._companies: dict[str, CompanyData] = {}

    def get_company(self, symbol: str) -> CompanyData:
        """Numbers for one US symbol, or a company without financials and the reason why."""
        symbol = symbol.strip().upper()
        if symbol not in self._companies:
            self._companies[symbol] = self._build(symbol)
        return self._companies[symbol]

    # ------------------------------------------------------------------ building one company
    def _build(self, symbol: str) -> CompanyData:
        def unavailable(reason: str, profile: dict | None = None) -> CompanyData:
            profile = profile or {}
            return CompanyData(
                code=symbol, name=profile.get("companyName") or symbol, industry=profile.get("industry") or "",
                currency="USD", unavailable_reason=reason,
            )

        try:
            profile = (self._get("profile", symbol) or [None])[0]
            if not profile:
                return unavailable(REASON_NOT_COVERED)
            if profile.get("sector") == "Financial Services":
                return unavailable(REASON_FINANCIAL, profile)
            if profile.get("isAdr"):
                return unavailable(REASON_ADR, profile)
            income = self._get("income-statement", symbol, period="quarter", limit=QUARTERS)
            if any(row.get("reportedCurrency") != "USD" for row in income):
                return unavailable(REASON_ADR, profile)
            balance = (self._get("balance-sheet-statement", symbol, period="quarter", limit=1) or [None])[0]
        except FmpNotCovered:
            return unavailable(REASON_NOT_COVERED)

        price = _positive(profile.get("price"))
        financials = _build_financials(income, balance, price, _positive(profile.get("marketCap")))
        base = {
            "code": symbol, "name": profile.get("companyName") or symbol, "industry": profile.get("industry") or "",
            "currency": "USD", "price": price,
        }
        if financials is None:
            return CompanyData(**base, unavailable_reason=REASON_INCOMPLETE)
        label = f"{income[0]['date']} 止最近四季（{income[0].get('fiscalYear', '')} {income[0].get('period', '')}）"
        return CompanyData(**base, financials=financials, period_label=label)

    # ------------------------------------------------------------------ requests and cache
    def _get(self, endpoint: str, symbol: str, **params: Any) -> list[dict[str, Any]]:
        path = self._cache_path(endpoint, symbol)
        cached = self._read_cache(path)
        if cached is not None:
            return self._unwrap(cached, symbol)

        query = urllib.parse.urlencode({"symbol": symbol, **params, "apikey": self._api_key})
        url = f"{BASE_URL}/{endpoint}?{query}"
        try:
            rows = self._fetch(url)
        except FmpNotCovered:
            self._write_cache(path, {"not_covered": True})  # do not spend the daily allowance on it again
            raise
        self._write_cache(path, rows)
        return rows

    def _fetch(self, url: str) -> list[dict[str, Any]]:
        last: FmpError | None = None
        for attempt in range(self._attempts):
            if attempt:
                self._sleep(RETRY_PAUSE_SECONDS * attempt)
            try:
                rows = self._fetcher(url)
            except FmpNotCovered:
                raise
            except FmpError as exc:
                last = exc
                continue
            if not isinstance(rows, list):
                last = FmpError("FMP 回傳的格式不是預期的清單")
                continue
            return rows
        raise last or FmpError("FMP 沒有回應")

    @staticmethod
    def _unwrap(cached: Any, symbol: str) -> list[dict[str, Any]]:
        if isinstance(cached, dict) and cached.get("not_covered"):
            raise FmpNotCovered(symbol)
        return cached

    def _cache_path(self, endpoint: str, symbol: str) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"fmp_{endpoint}_{symbol}_{self._today().isoformat()}.json"

    @staticmethod
    def _read_cache(path: Path | None) -> Any:
        if path is None or not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # an unreadable cache file just means fetching again

    @staticmethod
    def _write_cache(path: Path | None, data: Any) -> None:
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # the cache only saves requests; failing to write it must not fail the run


def _build_financials(
    income: list[dict[str, Any]], balance: dict[str, Any] | None, price: float | None, market_cap: float | None
) -> Financials | None:
    """Trailing-four-quarter figures plus the latest balance sheet, or None when anything is missing."""
    if balance is None or len(income) < QUARTERS:
        return None
    rows = income[:QUARTERS]
    try:
        dates = [date.fromisoformat(row["date"]) for row in rows]
    except (KeyError, ValueError, TypeError):
        return None
    gaps = [(newer - older).days for newer, older in zip(dates, dates[1:])]
    if any(gap < MIN_QUARTER_GAP_DAYS for gap in gaps) or (dates[0] - dates[-1]).days > MAX_SPAN_DAYS:
        return None

    try:
        revenue = _sum(rows, "revenue")
        operating_income = _sum(rows, "operatingIncome")
        pretax = _sum(rows, "incomeBeforeTax")
        tax = _sum(rows, "incomeTaxExpense")
        eps = _sum(rows, "eps")
        equity = _number(balance, "totalEquity")
        debt = _number(balance, "totalDebt")
        cash = _number(balance, "cashAndShortTermInvestments")
    except (KeyError, TypeError, ValueError):
        return None

    shares = market_cap / price if market_cap and price else _number(rows[0], "weightedAverageShsOutDil")
    if shares <= 0:
        return None
    tax_rate = tax / pretax if pretax > 0 and 0 <= tax / pretax <= 1 else None
    equity_yi = equity * USD_TO_YI
    return Financials(
        quarter=QUARTERS,
        revenue=revenue * USD_TO_YI,
        operating_income=operating_income * USD_TO_YI,
        tax_rate=tax_rate,
        equity_total=equity_yi,
        nci=(_number(balance, "minorityInterest", default=0.0)) * USD_TO_YI,
        eps_ytd=eps,
        bvps=equity / shares,
        shares_m=shares / 1e6,
        interest_debt=debt * USD_TO_YI,
        cash=cash * USD_TO_YI,
        latest_quarter_revenue=_number(rows[0], "revenue") * USD_TO_YI,
        latest_quarter_operating_income=_number(rows[0], "operatingIncome") * USD_TO_YI,
    )


def _number(row: dict[str, Any], key: str, default: float | None = None) -> float:
    value = row.get(key)
    if value is None:
        if default is not None:
            return default
        raise ValueError(key)
    return float(value)


def _sum(rows: list[dict[str, Any]], key: str) -> float:
    return sum(_number(row, key) for row in rows)


def _positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None
