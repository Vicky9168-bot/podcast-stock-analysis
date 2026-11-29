"""Fetches listed-company data from the Taiwan Stock Exchange open data API.

Only fetches and reshapes data; the ROIC formulas live in ``core.roic``. Four bulk datasets cover
every listed company, so one episode needs about four requests, cached on disk for the day:

- t187ap03_L        company basic data (names, industry, shares outstanding)
- t187ap06_L_ci     income statement, general industry, year to date
- t187ap07_L_ci     balance sheet, general industry
- STOCK_DAY_ALL     latest trading day's prices

Financial-industry companies are not in the two general-industry statements, so they come back
without financials and with a reason. See design doc section 9.1 for how this was verified.
"""

import json
import re
import time
import unicodedata
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from core.roic import Financials

BASE_URL = "https://openapi.twse.com.tw/v1"
DATASETS = {
    "basic": "/opendata/t187ap03_L",
    "income": "/opendata/t187ap06_L_ci",
    "balance": "/opendata/t187ap07_L_ci",
    "prices": "/exchangeReport/STOCK_DAY_ALL",
}

KILO_TO_YI = 1e-5  # amounts are in thousand TWD (仟元); 1 億元 = 1e5 仟元
FINANCIAL_INDUSTRY = "17"  # 金融保險業
MIN_PREFIX_CHARS = 2  # a single character is too vague to match by prefix
REQUEST_TIMEOUT_SECONDS = 40
DEFAULT_ATTEMPTS = 3
RETRY_PAUSE_SECONDS = 1.5

REASON_FINANCIAL = "金融業財報格式不同，尚未支援"
REASON_NO_FILING = "證交所一般業財報資料集沒有這家公司"
REASON_INCOMPLETE = "財報欄位不完整，無法計算"

# Marks the exchange appends to a short name: -KY, -創, and * (e.g. 國巨*, 成信實業*-創).
_NAME_SUFFIX = re.compile(r"(-KY|-創|\*)", re.IGNORECASE)

Fetcher = Callable[[str], Any]  # url -> parsed JSON


class TwseError(Exception):
    """Raised when the exchange data cannot be fetched or does not have the expected shape."""


class Resolution(BaseModel):
    """Outcome of turning a mentioned name (and optional ticker) into a listed company."""

    model_config = ConfigDict(frozen=True)

    status: Literal["matched", "needs_check", "not_found"]
    code: str | None = None
    name: str | None = None
    candidates: list[str] = []
    reason: str | None = None


class CompanyData(BaseModel):
    """What the exchange publishes about one company. Amounts are in 億元."""

    model_config = ConfigDict(frozen=True)

    code: str
    name: str
    industry: str
    currency: Literal["TWD", "USD"] = "TWD"
    price: float | None = None
    price_date: date | None = None
    financials: Financials | None = None
    fiscal_year_roc: int | None = None
    period_label: str | None = None  # which filing period the figures cover, when not a ROC year
    # Why ``financials`` is missing (financial industry, not in the dataset, incomplete fields).
    unavailable_reason: str | None = None


def _http_get_json(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.load(response)


class TwseProvider:
    def __init__(
        self,
        fetcher: Fetcher = _http_get_json,
        cache_dir: Path | None = None,
        today: Callable[[], date] = date.today,
        sleep: Callable[[float], None] = time.sleep,
        attempts: int = DEFAULT_ATTEMPTS,
    ):
        self._fetcher = fetcher
        self._cache_dir = cache_dir
        self._today = today
        self._sleep = sleep
        self._attempts = attempts
        self._memo: dict[str, list[dict[str, Any]]] = {}
        self._indexes: dict[str, dict[str, dict[str, Any]]] = {}

    # ------------------------------------------------------------------ name matching
    def resolve(self, name: str, ticker: str | None = None) -> Resolution:
        """Match a mentioned company to a listed one. Never guesses: unclear cases need a check."""
        names = {code: row["公司簡稱"] for code, row in self._index("basic", "公司代號").items()}
        return resolve_name(names, name, ticker)

    # ------------------------------------------------------------------ company data
    def get_company(self, code: str) -> CompanyData:
        """Latest filing and price for one listed company."""
        basic = self._index("basic", "公司代號").get(code)
        if basic is None:
            raise TwseError(f"{code} is not a listed company")

        price, price_date = self._latest_price(code)
        base = {
            "code": code,
            "name": basic["公司簡稱"],
            "industry": basic["產業別"],
            "price": price,
            "price_date": price_date,
        }

        income = self._index("income", "公司代號").get(code)
        balance = self._index("balance", "公司代號").get(code)
        if income is None or balance is None:
            reason = REASON_FINANCIAL if basic["產業別"] == FINANCIAL_INDUSTRY else REASON_NO_FILING
            return CompanyData(**base, unavailable_reason=reason)

        try:
            financials = _build_financials(basic, income, balance)
        except (ValidationError, KeyError, ValueError):
            return CompanyData(**base, unavailable_reason=REASON_INCOMPLETE)
        return CompanyData(
            **base, financials=financials, fiscal_year_roc=_to_int(income.get("年度"))
        )

    def _latest_price(self, code: str) -> tuple[float | None, date | None]:
        row = self._index("prices", "Code").get(code)
        if row is None:
            return None, None
        price = _to_float(row.get("ClosingPrice"))
        return (price if price and price > 0 else None), _parse_roc_date(row.get("Date"))

    # ------------------------------------------------------------------ dataset access
    def _index(self, dataset: str, key: str) -> dict[str, dict[str, Any]]:
        if dataset not in self._indexes:
            self._indexes[dataset] = {row[key]: row for row in self._load(dataset)}
        return self._indexes[dataset]

    def _load(self, dataset: str) -> list[dict[str, Any]]:
        if dataset in self._memo:
            return self._memo[dataset]

        cache_path = self._cache_path(dataset)
        rows = self._read_cache(cache_path)
        if rows is None:
            rows = self._fetch(BASE_URL + DATASETS[dataset])
            self._write_cache(cache_path, rows)
        self._memo[dataset] = rows
        return rows

    def _fetch(self, url: str) -> list[dict[str, Any]]:
        last_error: Exception | None = None
        for attempt in range(1, self._attempts + 1):
            try:
                data = self._fetcher(url)
            except Exception as exc:  # noqa: BLE001 - any network or parse failure is retried
                last_error = exc
            else:
                if isinstance(data, list) and data:
                    return data
                last_error = TwseError("the response was empty or not a list")
            if attempt < self._attempts:
                self._sleep(RETRY_PAUSE_SECONDS * attempt)
        raise TwseError(f"Could not fetch {url} after {self._attempts} attempts: {last_error}")

    def _cache_path(self, dataset: str) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"twse_{dataset}_{self._today().isoformat()}.json"

    @staticmethod
    def _read_cache(path: Path | None) -> list[dict[str, Any]] | None:
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, list) and data else None

    @staticmethod
    def _write_cache(path: Path | None, rows: list[dict[str, Any]]) -> None:
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)


def resolve_name(names: dict[str, str], name: str, ticker: str | None = None, kind: str = "上市") -> Resolution:
    """Match a mentioned name (and optional ticker) against {code: short name}. Never guesses.

    Shared by the listed and the over-the-counter lookups; ``kind`` only words the messages.
    """
    query = _normalize(name)
    ticker = (ticker or "").strip() or None

    code, candidates = _match_name(names, name, query)
    if code is None and candidates:
        return Resolution(
            status="needs_check",
            candidates=candidates,
            reason=f"「{name}」符合多家公司：{'、'.join(candidates[:5])}",
        )
    if code is None:
        if ticker and ticker in names:
            return Resolution(
                status="needs_check",
                code=ticker,
                name=names[ticker],
                reason=f"代號 {ticker} 是{names[ticker]}，但名稱「{name}」對不上",
            )
        return Resolution(status="not_found", reason=f"{kind}公司裡找不到「{name}」")

    matched_name = names[code]
    if ticker and ticker != code:
        return Resolution(
            status="needs_check",
            code=code,
            name=matched_name,
            reason=f"名稱「{name}」對到 {code} {matched_name}，與給定代號 {ticker} 不一致",
        )
    return Resolution(status="matched", code=code, name=matched_name)


def _match_name(shorts: dict[str, str], raw_name: str, query: str) -> tuple[str | None, list[str]]:
    """Return (code, []) for one match, (None, candidates) when ambiguous, (None, []) if none."""
    exact = [code for code, short in shorts.items() if short == raw_name.strip()]
    if len(exact) == 1:
        return exact[0], []

    normalized = {code: _normalize(short) for code, short in shorts.items()}
    same = [code for code, short in normalized.items() if short == query]
    if len(same) == 1:
        return same[0], []
    if len(same) > 1:
        return None, [shorts[code] for code in same]

    if len(query) < MIN_PREFIX_CHARS:
        return None, []
    prefixed = [code for code, short in normalized.items() if short.startswith(query)]
    if len(prefixed) == 1:
        return prefixed[0], []
    return None, [shorts[code] for code in prefixed]


def _normalize(name: str) -> str:
    """Drop the exchange's name marks (-KY, -創, *) and width/space differences."""
    return _NAME_SUFFIX.sub("", unicodedata.normalize("NFKC", name)).strip()


def _build_financials(
    basic: dict[str, Any], income: dict[str, Any], balance: dict[str, Any]
) -> Financials:
    """Reshape the raw rows into ``core.roic.Financials`` (amounts in 億元)."""
    yi = lambda row, key: _required_amount(row, key) * KILO_TO_YI  # noqa: E731
    pretax = _to_float(income.get("稅前淨利（淨損）"))
    tax = _to_float(income.get("所得稅費用（利益）"))
    shares = _to_float(basic.get("已發行普通股數或TDR原股發行股數"))
    if shares is None:
        raise ValueError("shares outstanding is missing")
    return Financials(
        quarter=int(income["季別"]),
        revenue=yi(income, "營業收入"),
        operating_income=yi(income, "營業利益（損失）"),
        # A rate is only meaningful on a pre-tax profit; otherwise roic.py falls back to its default.
        tax_rate=(tax / pretax) if pretax and pretax > 0 and tax is not None else None,
        equity_total=yi(balance, "權益總計"),
        nci=(_to_float(balance.get("非控制權益")) or 0.0) * KILO_TO_YI,
        eps_ytd=_to_float(income.get("基本每股盈餘（元）")),
        bvps=_to_float(balance.get("每股參考淨值")),
        # Taken from the issued share count, not capital / 10: not every par value is NT$10.
        shares_m=shares / 1e6,
    )


def _required_amount(row: dict[str, Any], key: str) -> float:
    value = _to_float(row.get(key))
    if value is None:
        raise ValueError(f"{key} is missing")
    return value


def _to_float(value: Any) -> float | None:
    text = str(value if value is not None else "").replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def _to_int(value: Any) -> int | None:
    number = _to_float(value)
    return int(number) if number is not None else None


def _parse_roc_date(value: Any) -> date | None:
    """ROC date string such as 1151127 (= 2026-11-27)."""
    text = str(value or "").strip()
    if len(text) < 7 or not text.isdigit():
        return None
    try:
        return date(int(text[:-4]) + 1911, int(text[-4:-2]), int(text[-2:]))
    except ValueError:
        return None
