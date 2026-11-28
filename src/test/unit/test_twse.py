import json
from datetime import date
from pathlib import Path

import pytest

from core.roic import compute_card_numbers
from providers.twse import (
    BASE_URL,
    DATASETS,
    REASON_FINANCIAL,
    REASON_INCOMPLETE,
    TwseError,
    TwseProvider,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "twse"
FILES = {
    "basic": "company_basic.json",
    "income": "income_general.json",
    "balance": "balance_general.json",
    "prices": "stock_day_all.json",
}
URL_TO_DATASET = {BASE_URL + path: name for name, path in DATASETS.items()}


def load_rows(dataset):
    return json.loads((FIXTURES / FILES[dataset]).read_text(encoding="utf-8"))


class FakeExchange:
    """Serves the recorded responses by URL and counts the requests."""

    def __init__(self, overrides=None):
        self.rows = {name: load_rows(name) for name in FILES}
        self.rows.update(overrides or {})
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        return self.rows[URL_TO_DATASET[url]]


def make_provider(overrides=None, **kwargs):
    exchange = FakeExchange(overrides)
    kwargs.setdefault("sleep", lambda seconds: None)
    return TwseProvider(fetcher=exchange, **kwargs), exchange


def basic_row(code, short, industry="24"):
    return {
        "公司代號": code,
        "公司名稱": short + "股份有限公司",
        "公司簡稱": short,
        "產業別": industry,
        "已發行普通股數或TDR原股發行股數": "1000000000",
    }


# ---------------------------------------------------------------- name matching
@pytest.mark.parametrize(
    "name, code",
    [
        ("台積電", "2330"),
        ("台達電", "2308"),
        ("日月光投控", "3711"),
        ("世芯-KY", "3661"),  # the full short name, with the suffix
        ("世芯", "3661"),  # without the -KY suffix
        ("國巨", "2327"),  # the exchange writes 國巨*
        ("成信實業", "6969"),  # the exchange writes 成信實業*-創
        ("日月光", "3711"),  # a unique prefix of 日月光投控
        ("  台積電 ", "2330"),
        ("台積電", "2330"),
    ],
)
def test_name_resolves_to_the_listed_company(name, code):
    provider, _ = make_provider()
    result = provider.resolve(name)
    assert result.status == "matched"
    assert result.code == code


def test_exact_name_beats_a_longer_name_with_the_same_start():
    provider, _ = make_provider()
    assert provider.resolve("台塑").code == "1301"  # 台塑化 also starts with 台塑
    assert provider.resolve("台塑化").code == "6505"


def test_prefix_matching_two_companies_needs_a_check_and_lists_candidates():
    rows = load_rows("basic") + [basic_row("1710", "遠東新"), basic_row("2845", "遠東銀")]
    provider, _ = make_provider({"basic": rows})
    result = provider.resolve("遠東")
    assert result.status == "needs_check"
    assert result.code is None
    assert set(result.candidates) == {"遠東新", "遠東銀"}


def test_a_single_character_is_never_matched_by_prefix():
    provider, _ = make_provider()
    result = provider.resolve("聯")  # would match 聯電 and 聯發科
    assert result.status == "not_found"
    assert result.candidates == []


def test_unknown_company_is_not_found():
    provider, _ = make_provider()
    result = provider.resolve("輝達")
    assert result.status == "not_found"
    assert result.code is None


def test_matching_ticker_is_accepted():
    provider, _ = make_provider()
    assert provider.resolve("台積電", ticker="2330").status == "matched"


def test_ticker_that_disagrees_with_the_name_needs_a_check():
    provider, _ = make_provider()
    result = provider.resolve("台積電", ticker="2317")
    assert result.status == "needs_check"
    assert result.code == "2330"
    assert "2317" in result.reason


def test_valid_ticker_with_an_unmatched_name_needs_a_check():
    provider, _ = make_provider()
    result = provider.resolve("TSMC", ticker="2330")
    assert result.status == "needs_check"
    assert result.code == "2330"
    assert result.name == "台積電"


def test_blank_ticker_is_ignored():
    provider, _ = make_provider()
    assert provider.resolve("台積電", ticker="  ").status == "matched"


def test_financial_company_still_resolves_by_name():
    provider, _ = make_provider()
    assert provider.resolve("國泰金").code == "2882"


# ---------------------------------------------------------------- company data
def test_amounts_are_converted_from_thousand_twd_to_100_million():
    provider, _ = make_provider()
    data = provider.get_company("2330")
    financials = data.financials
    assert financials.revenue == pytest.approx(38987.26974)  # 3,898,726,974 仟元
    assert financials.operating_income == pytest.approx(23020.13957)
    assert financials.equity_total == pytest.approx(70432.2743)
    assert financials.nci == pytest.approx(453.26006)


def test_filing_period_ratios_and_per_share_values():
    provider, _ = make_provider()
    data = provider.get_company("2330")
    assert data.fiscal_year_roc == 115
    assert data.financials.quarter == 3
    assert data.financials.tax_rate == pytest.approx(0.16997, abs=1e-5)
    assert data.financials.eps_ytd == 78.75
    assert data.financials.bvps == 269.85
    assert data.name == "台積電"
    assert data.industry == "24"


def test_price_and_its_roc_date_are_read_from_the_bulk_dataset():
    provider, _ = make_provider()
    data = provider.get_company("2330")
    assert data.price == 2180.0
    assert data.price_date == date(2026, 11, 27)  # 1151127


def test_shares_come_from_the_issued_count_not_capital_over_ten():
    provider, _ = make_provider()
    data = provider.get_company("2327")  # 國巨: par NT$2.5, so capital / 10 would be 4x too small
    assert data.financials.shares_m == pytest.approx(2063.128462)
    assert data.financials.shares_m > 2000


def test_financial_company_has_a_price_but_no_financials():
    provider, _ = make_provider()
    data = provider.get_company("2882")
    assert data.name == "國泰金"
    assert data.price == 102.0
    assert data.financials is None
    assert data.unavailable_reason == REASON_FINANCIAL


def test_listed_non_financial_company_missing_from_the_statements_gets_a_generic_reason():
    rows = load_rows("basic") + [basic_row("9999", "測試公司", industry="91")]
    provider, _ = make_provider({"basic": rows})
    data = provider.get_company("9999")
    assert data.financials is None
    assert data.unavailable_reason is not None
    assert data.unavailable_reason != REASON_FINANCIAL


def test_unknown_code_raises():
    provider, _ = make_provider()
    with pytest.raises(TwseError, match="9998"):
        provider.get_company("9998")


def test_loss_before_tax_leaves_the_tax_rate_to_the_default():
    provider, _ = make_provider()
    data = provider.get_company("6969")  # profit from operations, loss before tax, no tax
    assert data.financials is not None
    assert data.financials.tax_rate is None


def test_company_without_a_trading_price_still_returns_financials():
    prices = [row for row in load_rows("prices") if row["Code"] != "2330"]
    provider, _ = make_provider({"prices": prices})
    data = provider.get_company("2330")
    assert data.price is None
    assert data.price_date is None
    assert data.financials is not None


def test_dash_closing_price_is_treated_as_missing():
    prices = [dict(row, ClosingPrice="--") if row["Code"] == "2330" else row for row in load_rows("prices")]
    provider, _ = make_provider({"prices": prices})
    assert provider.get_company("2330").price is None


def test_missing_required_figure_marks_the_filing_incomplete():
    income = [
        {key: value for key, value in row.items() if key != "營業收入"} if row["公司代號"] == "2330" else row
        for row in load_rows("income")
    ]
    provider, _ = make_provider({"income": income})
    data = provider.get_company("2330")
    assert data.financials is None
    assert data.unavailable_reason == REASON_INCOMPLETE


def test_provider_output_feeds_the_roic_calculation():
    provider, _ = make_provider()
    data = provider.get_company("2330")
    numbers = compute_card_numbers(data.financials, data.price)
    assert numbers.roic is not None and numbers.roic > 0
    assert numbers.market_cap == pytest.approx(2180.0 * 25932.36497 / 100)
    assert numbers.incomplete is True  # no debt or cash estimate yet


# ---------------------------------------------------------------- fetching and caching
def test_many_lookups_fetch_each_dataset_once():
    provider, exchange = make_provider()
    for name in ["台積電", "台達電", "日月光", "世芯", "國泰金"]:
        provider.get_company(provider.resolve(name).code)
    assert sorted(exchange.calls) == sorted(BASE_URL + path for path in DATASETS.values())


def test_disk_cache_is_reused_on_the_same_day(tmp_path):
    first, first_exchange = make_provider(cache_dir=tmp_path, today=lambda: date(2026, 11, 28))
    first.get_company("2330")
    assert len(first_exchange.calls) == 4
    assert len(list(tmp_path.glob("twse_*_2026-11-28.json"))) == 4

    second, second_exchange = make_provider(cache_dir=tmp_path, today=lambda: date(2026, 11, 28))
    assert second.get_company("2330").price == 2180.0
    assert second_exchange.calls == []


def test_cache_is_not_reused_on_another_day(tmp_path):
    first, _ = make_provider(cache_dir=tmp_path, today=lambda: date(2026, 11, 28))
    first.get_company("2330")
    next_day, exchange = make_provider(cache_dir=tmp_path, today=lambda: date(2026, 11, 29))
    next_day.get_company("2330")
    assert len(exchange.calls) == 4


def test_corrupted_cache_file_is_refetched_and_rewritten(tmp_path):
    cache_file = tmp_path / "twse_basic_2026-11-28.json"
    cache_file.write_text("{not json", encoding="utf-8")
    provider, exchange = make_provider(cache_dir=tmp_path, today=lambda: date(2026, 11, 28))
    assert provider.resolve("台積電").code == "2330"
    assert BASE_URL + DATASETS["basic"] in exchange.calls
    assert json.loads(cache_file.read_text(encoding="utf-8"))[0]["公司代號"]


def test_transient_failures_are_retried_with_a_growing_pause():
    pauses = []
    rows = {name: load_rows(name) for name in FILES}
    state = {"failures": 2}

    def flaky(url):
        if state["failures"] > 0:
            state["failures"] -= 1
            raise OSError("connection reset")
        return rows[URL_TO_DATASET[url]]

    provider = TwseProvider(fetcher=flaky, sleep=pauses.append, attempts=3)
    assert provider.resolve("台積電").code == "2330"
    assert pauses == [1.5, 3.0]


def test_giving_up_after_the_last_attempt_raises_with_the_url():
    pauses = []

    def always_down(url):
        raise OSError("network is down")

    provider = TwseProvider(fetcher=always_down, sleep=pauses.append, attempts=3)
    with pytest.raises(TwseError) as error:
        provider.resolve("台積電")
    assert DATASETS["basic"] in str(error.value)
    assert "network is down" in str(error.value)
    assert len(pauses) == 2  # no pause after the final attempt


@pytest.mark.parametrize("bad_response", [[], {"error": "rate limited"}, "<html>busy</html>"])
def test_empty_or_unexpected_responses_are_errors(bad_response):
    provider = TwseProvider(fetcher=lambda url: bad_response, sleep=lambda seconds: None, attempts=2)
    with pytest.raises(TwseError):
        provider.resolve("台積電")
