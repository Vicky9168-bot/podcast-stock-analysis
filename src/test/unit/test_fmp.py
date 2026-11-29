import urllib.error
from datetime import date

import pytest
from fmp_fakes import API_KEY, FakeFmp, load, make_fmp

import providers.fmp as fmp_module
from providers.fmp import (
    REASON_ADR,
    REASON_FINANCIAL,
    REASON_INCOMPLETE,
    REASON_NOT_COVERED,
    FmpError,
    FmpNotCovered,
    FmpProvider,
)

YI = 1e8  # 1 億 = 100 million


def quarters(symbol):
    return load(f"{symbol.lower()}_income.json")


# ---------------------------------------------------------------- one company, in 億美元
def test_a_covered_company_comes_back_with_trailing_four_quarters():
    provider, _ = make_fmp()
    company = provider.get_company("NVDA")
    rows = quarters("NVDA")
    f = company.financials
    assert company.code == "NVDA" and company.name == "NVIDIA Corporation"
    assert company.currency == "USD" and company.industry == "Semiconductors"
    assert f.quarter == 4  # four quarters make a full year, so no annualising
    assert f.revenue == pytest.approx(sum(r["revenue"] for r in rows) / YI)
    assert f.operating_income == pytest.approx(sum(r["operatingIncome"] for r in rows) / YI)
    assert f.eps_ytd == pytest.approx(sum(r["eps"] for r in rows))
    assert company.unavailable_reason is None


def test_the_newest_quarter_is_kept_apart_for_the_run_rate():
    f = make_fmp()[0].get_company("NVDA").financials
    newest = quarters("NVDA")[0]
    assert f.latest_quarter_revenue == pytest.approx(newest["revenue"] / YI)
    assert f.latest_quarter_operating_income == pytest.approx(newest["operatingIncome"] / YI)


def test_the_balance_sheet_gives_official_debt_and_cash():
    f = make_fmp()[0].get_company("NVDA").financials
    assert f.equity_total == pytest.approx(2666.66)  # 266,666 million USD
    assert f.interest_debt == pytest.approx(381.48)
    assert f.cash == pytest.approx(977.31)  # cash plus short-term investments


def test_debt_includes_lease_obligations():
    f = make_fmp()[0].get_company("MSFT").financials
    assert f.interest_debt == pytest.approx(1339.31)  # 98,450 million of it is leases


def test_non_controlling_interest_is_kept_apart_and_inside_total_equity():
    f = make_fmp()[0].get_company("TSLA").financials
    assert f.nci == pytest.approx(5.46)
    assert f.equity_total == pytest.approx(898.35)  # total equity, which already includes it


def test_shares_come_from_the_market_cap_so_the_market_value_matches_the_quote():
    company = make_fmp()[0].get_company("NVDA")
    assert company.price == pytest.approx(150.49)
    market_cap = company.price * company.financials.shares_m / 100  # 億美元, as compute_card_numbers does
    assert market_cap == pytest.approx(3626809000000 / YI)


def test_tax_rate_is_taxes_over_pre_tax_income_of_the_four_quarters():
    rows = quarters("TSLA")
    expected = sum(r["incomeTaxExpense"] for r in rows) / sum(r["incomeBeforeTax"] for r in rows)
    assert make_fmp()[0].get_company("TSLA").financials.tax_rate == pytest.approx(expected)


def test_a_loss_year_has_no_usable_tax_rate():
    rows = quarters("TSLA")
    for row in rows:
        row["incomeBeforeTax"] = -abs(row["incomeBeforeTax"])
    provider, _ = make_fmp({("income-statement", "TSLA"): rows})
    assert provider.get_company("TSLA").financials.tax_rate is None


def test_the_symbol_is_case_insensitive():
    provider, fake = make_fmp()
    assert provider.get_company("nvda").code == "NVDA"
    assert {symbol for _, symbol in fake.calls} == {"NVDA"}


def test_three_requests_per_company_and_the_key_is_sent_with_each():
    seen = []
    fake = FakeFmp()

    def spy(url):
        seen.append(url)
        return fake(url)

    FmpProvider(API_KEY, fetcher=spy, sleep=lambda s: None).get_company("NVDA")
    assert [call[0] for call in fake.calls] == ["profile", "income-statement", "balance-sheet-statement"]
    assert all(f"apikey={API_KEY}" in url for url in seen)
    assert any("period=quarter" in url and "limit=4" in url for url in seen)


# ---------------------------------------------------------------- companies it must not build numbers for
def test_a_symbol_the_free_plan_does_not_cover_says_so():
    company = make_fmp()[0].get_company("MU")
    assert company.financials is None
    assert company.unavailable_reason == REASON_NOT_COVERED
    assert REASON_NOT_COVERED == "資料來源未涵蓋"


def test_an_empty_profile_means_not_covered_too():
    provider, _ = make_fmp({("profile", "NVDA"): []})
    assert provider.get_company("NVDA").unavailable_reason == REASON_NOT_COVERED


def test_a_plan_limit_on_the_statements_is_not_covered_as_well():
    provider, _ = make_fmp({("income-statement", "NVDA"): FmpNotCovered("NVDA")})
    assert provider.get_company("NVDA").unavailable_reason == REASON_NOT_COVERED


def test_a_financial_company_is_stopped_after_the_profile():
    provider, fake = make_fmp()
    company = provider.get_company("JPM")
    assert company.financials is None and company.unavailable_reason == REASON_FINANCIAL
    assert fake.calls == [("profile", "JPM")]  # the statements are not even requested


def test_an_adr_is_stopped_after_the_profile():
    provider, fake = make_fmp()
    company = provider.get_company("TSM")
    assert company.unavailable_reason == REASON_ADR
    assert fake.calls == [("profile", "TSM")]


def test_statements_reported_in_another_currency_are_refused_even_without_the_adr_flag():
    profile = load("tsm_profile.json")
    profile[0]["isAdr"] = False
    provider, _ = make_fmp({("profile", "TSM"): profile})
    assert provider.get_company("TSM").unavailable_reason == REASON_ADR


@pytest.mark.parametrize("keep", [0, 3])
def test_fewer_than_four_quarters_is_incomplete(keep):
    provider, _ = make_fmp({("income-statement", "NVDA"): quarters("NVDA")[:keep]})
    assert provider.get_company("NVDA").unavailable_reason == REASON_INCOMPLETE


def test_quarters_that_are_not_consecutive_are_incomplete():
    rows = quarters("NVDA")
    rows[3]["date"] = "2024-01-28"  # a gap of almost two years
    provider, _ = make_fmp({("income-statement", "NVDA"): rows})
    assert provider.get_company("NVDA").unavailable_reason == REASON_INCOMPLETE


def test_a_missing_figure_is_incomplete():
    rows = quarters("NVDA")
    rows[1]["operatingIncome"] = None
    provider, _ = make_fmp({("income-statement", "NVDA"): rows})
    assert provider.get_company("NVDA").unavailable_reason == REASON_INCOMPLETE


def test_a_missing_price_still_gives_the_financials():
    profile = load("nvda_profile.json")
    profile[0]["price"] = None
    provider, _ = make_fmp({("profile", "NVDA"): profile})
    company = provider.get_company("NVDA")
    assert company.price is None and company.financials is not None


# ---------------------------------------------------------------- errors, retries, cache
def test_a_failing_service_is_retried_then_reported():
    sleeps = []
    provider, fake = make_fmp(error=FmpError("busy"), sleep=sleeps.append, attempts=3)
    with pytest.raises(FmpError, match="busy"):
        provider.get_company("NVDA")
    assert len(fake.calls) == 3 and len(sleeps) == 2


def test_a_flaky_request_succeeds_on_the_second_try():
    fake = FakeFmp()
    failures = [FmpError("blip")]

    def flaky(url):
        if failures:
            raise failures.pop()
        return fake(url)

    provider = FmpProvider(API_KEY, fetcher=flaky, sleep=lambda s: None, attempts=3)
    assert provider.get_company("NVDA").financials is not None


def test_not_covered_is_not_retried():
    provider, fake = make_fmp(attempts=3)
    provider.get_company("MU")
    assert fake.calls == [("profile", "MU")]


def test_responses_are_cached_on_disk_for_the_day(tmp_path):
    first, _ = make_fmp(cache_dir=tmp_path, today=lambda: date(2026, 11, 29))
    first.get_company("NVDA")
    second, fake = make_fmp(cache_dir=tmp_path, today=lambda: date(2026, 11, 29))
    assert second.get_company("NVDA").financials is not None
    assert fake.calls == []  # everything came from the files
    tomorrow, fake = make_fmp(cache_dir=tmp_path, today=lambda: date(2026, 11, 30))
    tomorrow.get_company("NVDA")
    assert len(fake.calls) == 3


def test_not_covered_answers_are_cached_too(tmp_path):
    make_fmp(cache_dir=tmp_path, today=lambda: date(2026, 11, 29))[0].get_company("MU")
    again, fake = make_fmp(cache_dir=tmp_path, today=lambda: date(2026, 11, 29))
    assert again.get_company("MU").unavailable_reason == REASON_NOT_COVERED
    assert fake.calls == []  # the daily allowance is not spent twice on a symbol that is not covered


def test_a_company_is_not_built_twice_in_one_run():
    provider, fake = make_fmp()
    assert provider.get_company("NVDA") is provider.get_company("NVDA")
    assert len(fake.calls) == 3


# ---------------------------------------------------------------- the real HTTP layer, never leaking the key
def fail_with(monkeypatch, status):
    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, status, "boom", {}, None)

    monkeypatch.setattr(fmp_module.urllib.request, "urlopen", urlopen)


def test_http_402_means_not_covered(monkeypatch):
    fail_with(monkeypatch, 402)
    with pytest.raises(FmpNotCovered):
        fmp_module._http_get_json(f"https://financialmodelingprep.com/stable/profile?symbol=MU&apikey={API_KEY}")


@pytest.mark.parametrize("status, hint", [(401, "FMP_API_KEY"), (403, "FMP_API_KEY"), (429, "額度"), (500, "500")])
def test_other_http_failures_explain_themselves_without_the_key(monkeypatch, status, hint):
    fail_with(monkeypatch, status)
    with pytest.raises(FmpError) as raised:
        fmp_module._http_get_json(f"https://financialmodelingprep.com/stable/profile?symbol=MU&apikey={API_KEY}")
    assert hint in str(raised.value)
    assert API_KEY not in str(raised.value)


def test_a_network_failure_does_not_leak_the_key_either(monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.URLError(f"cannot reach {request.full_url}")

    monkeypatch.setattr(fmp_module.urllib.request, "urlopen", urlopen)
    with pytest.raises(FmpError) as raised:
        fmp_module._http_get_json(f"https://financialmodelingprep.com/stable/profile?symbol=MU&apikey={API_KEY}")
    assert API_KEY not in str(raised.value)
