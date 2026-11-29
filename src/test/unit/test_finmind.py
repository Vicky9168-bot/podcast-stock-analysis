import io
import json
import urllib.error
from datetime import date

import pytest

import providers.finmind as finmind_module
from finmind_fakes import TOKEN, load, make_finmind, reply
from providers.finmind import REASON_NOT_COVERED, FinmindError
from providers.twse import REASON_FINANCIAL, REASON_INCOMPLETE

YI = 1e8
TODAY = date(2026, 11, 29)


def provider(overrides=None, **kwargs):
    kwargs.setdefault("today", lambda: TODAY)
    return make_finmind(overrides, **kwargs)


def sum_of(rows, kind, dates=None):
    return sum(r["value"] for r in rows if r["type"] == kind and (dates is None or r["date"] in dates))


# ---------------------------------------------------------------- the numbers
def test_listed_company_figures_are_the_trailing_four_quarters_in_yi():
    p, _ = provider()
    company = p.get_company("2330")
    f = company.financials
    income = load("income_2330")["data"]
    last_four = ["2025-12-31", "2026-03-31", "2026-06-30", "2026-09-30"]  # the fifth, oldest quarter is left out

    assert (company.code, company.name, company.currency) == ("2330", "台積電", "TWD")
    assert company.price == 2180.0
    assert f.quarter == 4  # four single quarters make a year, so nothing is annualised
    assert f.revenue == pytest.approx(sum_of(income, "Revenue", last_four) / YI)
    assert f.operating_income == pytest.approx(sum_of(income, "OperatingIncome", last_four) / YI)
    assert f.eps_ytd == pytest.approx(19.51 + 22.08 + 27.25 + 29.43)
    assert f.tax_rate == pytest.approx(sum_of(income, "TAX", last_four) / sum_of(income, "PreTaxIncome", last_four))
    assert company.period_label == "2026-09-30 止最近四季"


def test_the_latest_quarter_is_kept_apart_for_the_run_rate():
    f = provider()[0].get_company("2330").financials
    income = load("income_2330")["data"]
    assert f.latest_quarter_revenue == pytest.approx(sum_of(income, "Revenue", ["2026-09-30"]) / YI)
    assert f.latest_quarter_operating_income == pytest.approx(sum_of(income, "OperatingIncome", ["2026-09-30"]) / YI)
    assert f.latest_quarter_operating_income * 4 > f.operating_income  # a growing company: the run rate is above the year


def test_debt_is_the_four_interest_bearing_lines_and_cash_is_cash_and_equivalents():
    f = provider()[0].get_company("2330").financials
    assert f.interest_debt == pytest.approx((770315125000 + 48065708000 + 213198411000) / YI)  # no short-term loans
    assert f.cash == pytest.approx(3621893991000 / YI)


def test_equity_shares_and_book_value_per_share():
    f = provider()[0].get_company("2330").financials
    assert f.equity_total == pytest.approx(7043227430000 / YI)  # including non-controlling interest
    assert f.nci == pytest.approx(45326006000 / YI)
    assert f.shares_m == pytest.approx(25932364970 / 1e6)
    assert f.bvps == pytest.approx(6997901424000 / 25932364970)  # the parent's equity per share


def test_an_over_the_counter_company_works_the_same_way():
    company = provider()[0].get_company("8299")
    assert company.name == "群聯"
    assert company.price == 1580.0
    assert company.financials.interest_debt == pytest.approx(25646345000 / YI)  # only bonds; the other lines are absent
    assert company.financials.cash == pytest.approx(25647714000 / YI)


def test_the_latest_balance_sheet_is_the_one_used():
    company = provider()[0].get_company("8299")
    assert company.financials.equity_total == pytest.approx(119519122000 / YI)  # 2026-09-30, not 2026-06-30


def test_a_loss_year_has_no_tax_rate():
    income = load("income_2330")["data"]
    for row in income:
        if row["type"] == "PreTaxIncome":
            row["value"] = -1.0
    f = provider({("TaiwanStockFinancialStatements", "2330"): reply(income)})[0].get_company("2330").financials
    assert f.tax_rate is None


# ---------------------------------------------------------------- what it refuses
def test_a_financial_company_is_refused_without_fetching_its_statements():
    p, fake = provider()
    company = p.get_company("2881")
    assert company.financials is None
    assert company.unavailable_reason == REASON_FINANCIAL
    assert fake.datasets() == ["TaiwanStockInfo"]


def test_a_company_finmind_does_not_know_says_so():
    company = provider()[0].get_company("9999")
    assert company.financials is None
    assert company.unavailable_reason == REASON_NOT_COVERED


def test_a_company_in_the_list_but_without_statements_is_incomplete():
    p, _ = provider({("TaiwanStockBalanceSheet", "6488"): reply([])})
    company = p.get_company("6488")
    assert company.financials is None
    assert company.unavailable_reason == REASON_INCOMPLETE


def drop(rows, **match):
    return [r for r in rows if not all(r.get(k) == v for k, v in match.items())]


@pytest.mark.parametrize(
    "dataset, fixture, what",
    [
        ("TaiwanStockBalanceSheet", "balance_2330", {"type": "CashAndCashEquivalents"}),
        ("TaiwanStockBalanceSheet", "balance_2330", {"type": "Equity"}),
        ("TaiwanStockFinancialStatements", "income_2330", {"type": "OperatingIncome", "date": "2026-06-30"}),
        ("TaiwanStockFinancialStatements", "income_2330", {"date": "2026-03-31"}),  # a quarter missing in the middle
    ],
)
def test_missing_figures_make_the_filing_incomplete(dataset, fixture, what):
    rows = drop(load(fixture)["data"], **what)
    company = provider({(dataset, "2330"): reply(rows)})[0].get_company("2330")
    assert company.financials is None
    assert company.unavailable_reason == REASON_INCOMPLETE


def test_no_share_count_makes_the_filing_incomplete():
    rows = [{k: v for k, v in r.items() if k != "NumberOfSharesIssued"} for r in load("shares_2330")["data"]]
    company = provider({("TaiwanStockShareholding", "2330"): reply(rows)})[0].get_company("2330")
    assert company.unavailable_reason == REASON_INCOMPLETE


def test_fewer_than_four_quarters_is_incomplete():
    income = [r for r in load("income_2330")["data"] if r["date"] in ("2026-06-30", "2026-09-30")]
    company = provider({("TaiwanStockFinancialStatements", "2330"): reply(income)})[0].get_company("2330")
    assert company.unavailable_reason == REASON_INCOMPLETE


def test_a_missing_price_keeps_the_financials_but_has_no_price():
    company = provider({("TaiwanStockPrice", "2330"): reply([])})[0].get_company("2330")
    assert company.price is None
    assert company.financials is not None


# ---------------------------------------------------------------- finding over-the-counter companies
@pytest.mark.parametrize("name, ticker", [("群聯", None), ("群聯", "8299"), ("環球晶", None)])
def test_an_otc_name_resolves(name, ticker):
    resolution = provider()[0].resolve_otc(name, ticker)
    assert resolution.status == "matched"


def test_a_name_that_belongs_to_a_listed_company_is_not_an_otc_match():
    assert provider()[0].resolve_otc("台積電", None).status == "not_found"


def test_a_ticker_that_disagrees_with_the_name_needs_a_check():
    resolution = provider()[0].resolve_otc("群聯", "6488")
    assert resolution.status == "needs_check"
    assert "6488" in resolution.reason


def test_an_unknown_otc_name_is_not_found():
    resolution = provider()[0].resolve_otc("不存在的公司", None)
    assert resolution.status == "not_found"
    assert "上櫃" in resolution.reason


# ---------------------------------------------------------------- requests, cache, failures
def test_each_company_costs_four_dataset_requests_after_the_shared_company_list():
    p, fake = provider()
    p.get_company("2330")
    assert sorted(fake.datasets()) == sorted(
        ["TaiwanStockInfo", "TaiwanStockBalanceSheet", "TaiwanStockFinancialStatements", "TaiwanStockPrice", "TaiwanStockShareholding"]
    )
    p.get_company("8299")
    assert fake.datasets().count("TaiwanStockInfo") == 1  # fetched once for every company


def test_the_same_company_is_fetched_once_per_run():
    p, fake = provider()
    p.get_company("2330")
    count = len(fake.calls)
    p.get_company("2330")
    assert len(fake.calls) == count


def test_requests_ask_only_for_the_window_they_need():
    p, fake = provider()
    p.get_company("2330")
    starts = {dataset: params["start_date"] for dataset, _, params in fake.calls if dataset != "TaiwanStockInfo"}
    assert starts["TaiwanStockPrice"] == "2026-11-15"  # two weeks back: enough to span holidays
    assert date.fromisoformat(starts["TaiwanStockFinancialStatements"]) < date(2025, 9, 1)  # reaches back past five quarters


def test_a_second_run_the_same_day_reads_the_disk_cache(tmp_path):
    first, _ = provider(cache_dir=tmp_path)
    expected = first.get_company("2330")
    second, fake = provider(cache_dir=tmp_path)
    assert second.get_company("2330") == expected
    assert fake.calls == []


def test_the_cache_is_per_day(tmp_path):
    first, _ = provider(cache_dir=tmp_path)
    first.get_company("2330")
    tomorrow, fake = provider(cache_dir=tmp_path, today=lambda: date(2026, 11, 30))
    tomorrow.get_company("2330")
    assert fake.calls


def test_a_company_without_rows_is_cached_too(tmp_path):
    first, _ = provider(cache_dir=tmp_path)
    first.get_company("9999")
    second, fake = provider(cache_dir=tmp_path)
    assert second.get_company("9999").unavailable_reason == REASON_NOT_COVERED
    assert fake.calls == []


def test_a_failed_request_is_retried_and_then_reported_without_the_token():
    p, fake = provider(error=FinmindError("連不上 FinMind（網路問題）"), attempts=3)
    with pytest.raises(FinmindError, match="連不上") as exc:
        p.get_company("2330")
    assert len(fake.calls) == 3
    assert TOKEN not in str(exc.value)


def test_a_failure_is_not_cached(tmp_path):
    broken, _ = provider(error=FinmindError("boom"), attempts=1, cache_dir=tmp_path)
    with pytest.raises(FinmindError):
        broken.get_company("2330")
    healthy, fake = provider(cache_dir=tmp_path)
    assert healthy.get_company("2330").financials is not None
    assert fake.calls


def test_a_recovering_request_succeeds_after_a_retry():
    p, fake = provider()
    inner, failures = p._fetcher, [FinmindError("blip")]

    def flaky(dataset, params):
        if failures:
            raise failures.pop()
        return inner(dataset, params)

    p._fetcher = flaky
    assert p.get_company("2330").financials is not None


# ---------------------------------------------------------------- the real HTTP call
class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def serve(monkeypatch, body=None, status=None):
    seen = {}

    def urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["headers"] = {k.lower(): v for k, v in request.header_items()}
        if status:
            raise urllib.error.HTTPError(request.full_url, status, "x", {}, None)
        return FakeResponse(json.dumps(body).encode())

    monkeypatch.setattr(finmind_module.urllib.request, "urlopen", urlopen)
    return seen


def test_the_token_travels_in_a_header_never_in_the_url(monkeypatch):
    seen = serve(monkeypatch, reply([{"a": 1}]))
    rows = finmind_module._http_get_json(TOKEN)("TaiwanStockPrice", {"data_id": "2330", "start_date": "2026-11-15"})
    assert rows == reply([{"a": 1}])
    assert TOKEN not in seen["url"]
    assert seen["headers"]["authorization"] == f"Bearer {TOKEN}"
    assert "dataset=TaiwanStockPrice" in seen["url"] and "data_id=2330" in seen["url"]


@pytest.mark.parametrize(
    "status, body, hint",
    [(402, None, "額度"), (401, None, "FINMIND_API_TOKEN"), (500, None, "500"), (None, {"status": 400, "msg": "Your level is register."}, "權限")],
)
def test_failures_explain_themselves_without_the_token(monkeypatch, status, body, hint):
    serve(monkeypatch, body, status)
    with pytest.raises(FinmindError, match=hint) as exc:
        finmind_module._http_get_json(TOKEN)("TaiwanStockPrice", {"data_id": "2330"})
    assert TOKEN not in str(exc.value)


def test_a_network_failure_is_a_finmind_error(monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(finmind_module.urllib.request, "urlopen", urlopen)
    with pytest.raises(FinmindError, match="網路"):
        finmind_module._http_get_json(TOKEN)("TaiwanStockPrice", {})
