import pytest
from pydantic import ValidationError

from core.roic import Financials, compute_card_numbers
from models.stock_card_data import Estimates


def financials(**overrides):
    payload = {
        "quarter": 2,
        "revenue": 1000.0,
        "operating_income": 150.0,
        "tax_rate": 0.2,
        "equity_total": 800.0,
        "nci": 50.0,
        "eps_ytd": 6.0,
        "bvps": 40.0,
        "shares_m": 500.0,
    }
    payload.update(overrides)
    return Financials.model_validate(payload)


def estimates(**overrides):
    payload = {
        "interest_debt": 200.0,
        "cash": 100.0,
        "wacc": 0.075,
        "scenario_opm": {"trough": 0.06, "mid": 0.09, "peak": 0.13},
    }
    payload.update(overrides)
    return Estimates.model_validate(payload)


def test_matches_skill_formulas_with_estimates():
    # Expected values were produced once by the tw-stock-roic-analysis skill's roic_block and
    # valuation_block for this exact input, then frozen here. The scenarios are the exception:
    # they deliberately use the cash-netted capital (900) like roic, not the skill's 1,000.
    n = compute_card_numbers(financials(), price=120.0, estimates=estimates())
    assert n.nopat_annualized == pytest.approx(240.0)
    assert n.invested_capital == pytest.approx(900.0)
    assert n.roic == pytest.approx(0.26666666666666666)
    assert n.spread == pytest.approx(0.19166666666666665)
    assert n.wacc == 0.075
    # The estimated peak margin (13%) is under today's 15%, so the peak scenario uses 15% (0.12 after tax).
    assert n.scenario_roic == pytest.approx({"trough": 0.048 * 2000 / 900, "mid": 0.072 * 2000 / 900, "peak": 0.12 * 2000 / 900})
    assert n.market_cap == pytest.approx(600.0)
    assert n.enterprise_value == pytest.approx(750.0)
    assert n.eps_annualized == pytest.approx(12.0)
    assert n.pe_annualized == pytest.approx(10.0)
    assert n.pb == pytest.approx(3.0)
    assert n.required_nopat == pytest.approx(33.75)
    assert n.required_vs_current_x == pytest.approx(0.140625)


def test_estimates_are_labelled():
    n = compute_card_numbers(financials(), price=120.0, estimates=estimates())
    assert n.uses_estimates is True
    assert n.incomplete is False
    assert set(n.estimated_fields) == {
        "enterprise_value",
        "invested_capital",
        "roic",
        "wacc",
        "spread",
        "scenario_roic",
        "required_nopat",
        "required_vs_current_x",
    }


def test_numbers_not_derived_from_estimates_are_not_labelled():
    n = compute_card_numbers(financials(), price=120.0, estimates=estimates())
    assert {"price", "market_cap", "nopat_annualized", "pe_annualized", "pb"}.isdisjoint(n.estimated_fields)


def test_without_estimates_treats_debt_and_cash_as_zero_and_marks_incomplete():
    n = compute_card_numbers(financials(), price=120.0)
    assert n.incomplete is True
    assert n.uses_estimates is False
    assert n.estimated_fields == []
    assert n.invested_capital == pytest.approx(800.0)
    assert n.roic == pytest.approx(0.3)
    assert n.wacc == 0.08
    assert n.spread == pytest.approx(0.22)
    assert n.enterprise_value == pytest.approx(650.0)
    assert n.required_nopat == pytest.approx(32.5)
    assert n.required_vs_current_x == pytest.approx(0.13541666666666666)
    assert n.scenario_roic == {}


def test_missing_tax_rate_defaults_to_twenty_percent():
    explicit = compute_card_numbers(financials(tax_rate=0.2), price=120.0)
    missing = compute_card_numbers(financials(tax_rate=None), price=120.0)
    assert missing.nopat_annualized == pytest.approx(explicit.nopat_annualized)


def test_nopat_is_annualised_from_cumulative_quarters():
    q1 = compute_card_numbers(financials(quarter=1, operating_income=100.0), price=120.0)
    q4 = compute_card_numbers(financials(quarter=4, operating_income=400.0), price=120.0)
    assert q1.nopat_annualized == pytest.approx(q4.nopat_annualized)


@pytest.mark.parametrize("quarter", [0, 5])
def test_quarter_must_be_one_to_four(quarter):
    with pytest.raises(ValidationError):
        financials(quarter=quarter)


def test_zero_or_negative_invested_capital_gives_no_roic():
    zero = compute_card_numbers(financials(equity_total=100.0), price=120.0, estimates=estimates(cash=300.0))
    assert zero.roic is None
    assert zero.spread is None
    negative = compute_card_numbers(financials(equity_total=-50.0), price=120.0)
    assert negative.roic is None
    assert negative.scenario_roic == {}


def test_scenarios_use_the_same_capital_as_roic():
    # The company earns 150 on revenue 1,000 (15%). A scenario at that margin must equal the main ROIC.
    n = compute_card_numbers(
        financials(), price=120.0, estimates=estimates(scenario_opm={"trough": 0.15, "mid": 0.15, "peak": 0.15})
    )
    assert n.scenario_roic["mid"] == pytest.approx(n.roic)


def test_missing_roic_is_not_listed_as_estimated():
    n = compute_card_numbers(financials(equity_total=100.0), price=120.0, estimates=estimates(cash=300.0))
    assert "roic" not in n.estimated_fields
    assert "spread" not in n.estimated_fields


def test_negative_capital_skips_scenarios_even_with_estimates():
    n = compute_card_numbers(
        financials(equity_total=-500.0), price=120.0, estimates=estimates(interest_debt=100.0)
    )
    assert n.scenario_roic == {}
    assert "scenario_roic" not in n.estimated_fields


def test_negative_nopat_gives_negative_roic_and_no_required_ratio():
    n = compute_card_numbers(financials(operating_income=-60.0), price=120.0)
    assert n.nopat_annualized == pytest.approx(-96.0)
    assert n.roic == pytest.approx(-0.12)
    assert n.required_vs_current_x is None


def test_zero_nopat_gives_no_required_ratio():
    n = compute_card_numbers(financials(operating_income=0.0), price=120.0)
    assert n.roic == pytest.approx(0.0)
    assert n.required_vs_current_x is None


def test_missing_eps_and_bvps_leave_pe_and_pb_empty():
    n = compute_card_numbers(financials(eps_ytd=None, bvps=None), price=120.0)
    assert n.eps_annualized is None
    assert n.pe_annualized is None
    assert n.pb is None


def test_loss_making_eps_gives_no_pe():
    n = compute_card_numbers(financials(eps_ytd=-1.5), price=120.0)
    assert n.eps_annualized == pytest.approx(-3.0)
    assert n.pe_annualized is None


def test_non_controlling_interest_raises_enterprise_value():
    without = compute_card_numbers(financials(nci=0.0), price=120.0)
    with_nci = compute_card_numbers(financials(nci=50.0), price=120.0)
    assert with_nci.enterprise_value - without.enterprise_value == pytest.approx(50.0)


def test_growth_assumption_changes_required_nopat():
    base = compute_card_numbers(financials(), price=120.0, growth=0.03)
    higher = compute_card_numbers(financials(), price=120.0, growth=0.05)
    assert higher.required_nopat < base.required_nopat


@pytest.mark.parametrize("price", [0.0, -1.0])
def test_non_positive_price_rejected(price):
    with pytest.raises(ValueError):
        compute_card_numbers(financials(), price=price)


def test_provider_dict_with_extra_keys_is_accepted():
    fin = Financials.model_validate(
        {
            "quarter": 2,
            "revenue": 1000.0,
            "operating_income": 150.0,
            "equity_total": 800.0,
            "shares_m": 500.0,
            "pretax": 160.0,
            "non_operating": 10.0,
            "name": "測試公司",
        }
    )
    assert fin.nci == 0.0
    assert fin.tax_rate is None


# ---------------------------------------------------------------- reported debt and cash (US filings)
def reported(**overrides):
    return financials(interest_debt=200.0, cash=100.0, **overrides)


def test_reported_debt_and_cash_are_used_instead_of_the_estimates():
    wrong = estimates(interest_debt=999.0, cash=1.0)
    n = compute_card_numbers(reported(), price=120.0, estimates=wrong)
    assert n.invested_capital == pytest.approx(900.0)  # 800 + 200 - 100, same as the estimated case
    assert n.roic == pytest.approx(0.26666666666666666)
    assert (n.interest_debt, n.cash) == (200.0, 100.0)
    assert n.enterprise_value == pytest.approx(750.0)


def test_only_what_still_depends_on_estimates_is_labelled():
    n = compute_card_numbers(reported(), price=120.0, estimates=estimates())
    assert set(n.estimated_fields) == {"wacc", "spread", "scenario_roic", "required_nopat", "required_vs_current_x"}
    assert {"roic", "invested_capital", "enterprise_value"}.isdisjoint(n.estimated_fields)
    assert n.uses_estimates is True and n.incomplete is False


def test_reported_debt_and_cash_work_without_any_estimate_but_the_assumed_cost_of_capital_is_labelled():
    n = compute_card_numbers(reported(), price=120.0)
    assert n.incomplete is False  # nothing about the balance sheet is missing
    assert n.roic == pytest.approx(0.26666666666666666)
    assert n.wacc == 0.08
    assert set(n.estimated_fields) == {"wacc", "spread", "required_nopat", "required_vs_current_x"}
    assert n.scenario_roic == {}


def test_only_one_of_debt_and_cash_reported_counts_as_not_reported():
    n = compute_card_numbers(financials(interest_debt=200.0), price=120.0, estimates=estimates())
    assert n.invested_capital == pytest.approx(900.0)  # the estimates' debt 200 and cash 100 are used
    assert "invested_capital" in n.estimated_fields


def test_estimated_debt_and_cash_are_still_reported_on_the_numbers():
    n = compute_card_numbers(financials(), price=120.0, estimates=estimates())
    assert (n.interest_debt, n.cash) == (200.0, 100.0)


def test_the_currency_defaults_to_twd_and_can_be_set():
    assert compute_card_numbers(financials(), price=120.0).currency == "TWD"
    assert compute_card_numbers(reported(), price=120.0, currency="USD").currency == "USD"


def test_operating_margin_is_the_trailing_margin_not_a_scenario():
    assert compute_card_numbers(financials(), price=120.0).operating_margin == pytest.approx(0.15)
    assert compute_card_numbers(financials(revenue=0.0001, operating_income=0.0), price=120.0).operating_margin == 0


def test_without_revenue_there_is_no_margin():
    assert compute_card_numbers(financials(revenue=0.0, operating_income=0.0), price=120.0).operating_margin is None


def test_a_peak_margin_below_todays_is_raised_to_todays():
    # Today's margin is 15%. An estimated "best year" of 10% cannot be below it, so the peak uses 15%.
    n = compute_card_numbers(financials(), price=120.0, estimates=estimates(scenario_opm={"trough": 0.03, "mid": 0.06, "peak": 0.10}))
    assert n.scenario_roic["peak"] == pytest.approx(n.roic)
    assert n.peak_margin_raised is True
    assert n.scenario_roic["trough"] < n.scenario_roic["mid"] < n.scenario_roic["peak"]


def test_a_peak_margin_above_todays_is_left_alone():
    n = compute_card_numbers(financials(), price=120.0, estimates=estimates(scenario_opm={"trough": 0.05, "mid": 0.15, "peak": 0.30}))
    assert n.scenario_roic["peak"] == pytest.approx(2 * n.roic)
    assert n.peak_margin_raised is False


def test_a_peak_equal_to_todays_margin_is_not_called_raised():
    n = compute_card_numbers(financials(), price=120.0, estimates=estimates(scenario_opm={"trough": 0.05, "mid": 0.1, "peak": 0.15}))
    assert n.peak_margin_raised is False


def test_only_the_peak_is_raised_not_the_other_scenarios():
    low = estimates(scenario_opm={"trough": 0.20, "mid": 0.20, "peak": 0.10})  # trough and mid above today's 15%
    n = compute_card_numbers(financials(), price=120.0, estimates=low)
    assert n.scenario_roic["trough"] == pytest.approx(0.20 * 0.8 * 2000 / 900)
    assert n.scenario_roic["peak"] == pytest.approx(n.roic)


def test_nothing_is_raised_without_estimates_or_a_margin():
    assert compute_card_numbers(financials(), price=120.0).peak_margin_raised is False
    assert compute_card_numbers(financials(revenue=0.0, operating_income=0.0), price=120.0, estimates=estimates()).peak_margin_raised is False


def test_the_peak_scenario_is_not_capped_at_the_current_roic():
    # Today's margin is 15%. A 30% peak must give a peak ROIC above today's.
    high = compute_card_numbers(financials(), price=120.0, estimates=estimates(scenario_opm={"trough": 0.05, "mid": 0.15, "peak": 0.30}))
    assert high.scenario_roic["peak"] == pytest.approx(2 * high.roic)


# ---------------------------------------------------------------- the latest quarter, annualised
def latest(**overrides):
    # A quarter that earns 60 on revenue 300 (a 20% margin), against 150 on 1,000 over the year so far.
    return financials(latest_quarter_revenue=300.0, latest_quarter_operating_income=60.0, **overrides)


def test_run_rate_nopat_and_roic_annualise_the_latest_quarter_on_the_same_capital():
    n = compute_card_numbers(latest(), price=120.0, estimates=estimates())
    assert n.nopat_annualized == pytest.approx(240.0)  # the year-to-date figure, unchanged
    assert n.nopat_run_rate == pytest.approx(60 * 0.8 * 4)  # 192
    assert n.roic_run_rate == pytest.approx(192 / 900)  # capital 900 = 800 + 200 - 100, as for roic
    assert n.invested_capital == pytest.approx(900.0)


def test_run_rate_equals_the_main_figures_when_the_quarter_is_an_average_one():
    # Four quarters summed (quarter=4) with the latest one exactly a quarter of the year.
    n = compute_card_numbers(
        financials(quarter=4, latest_quarter_revenue=250.0, latest_quarter_operating_income=37.5), price=120.0, estimates=estimates()
    )
    assert n.roic_run_rate == pytest.approx(n.roic)
    assert n.nopat_run_rate == pytest.approx(n.nopat_annualized)


def test_run_rate_uses_the_same_tax_rate_as_the_main_figures():
    n = compute_card_numbers(latest(tax_rate=0.5), price=120.0, estimates=estimates())
    assert n.nopat_run_rate == pytest.approx(60 * 0.5 * 4)


def test_without_the_latest_quarter_there_is_no_run_rate():
    n = compute_card_numbers(financials(), price=120.0, estimates=estimates())
    assert n.nopat_run_rate is None and n.roic_run_rate is None


def test_a_non_positive_capital_leaves_the_run_roic_empty_but_keeps_the_nopat():
    n = compute_card_numbers(latest(equity_total=-500.0), price=120.0, estimates=estimates())
    assert n.roic is None and n.roic_run_rate is None
    assert n.nopat_run_rate == pytest.approx(192.0)


def test_run_roic_is_labelled_an_estimate_exactly_when_the_debt_and_cash_are():
    guessed = compute_card_numbers(latest(), price=120.0, estimates=estimates())
    assert "roic_run_rate" in guessed.estimated_fields
    official = compute_card_numbers(latest(interest_debt=200.0, cash=100.0), price=120.0, estimates=estimates())
    assert "roic_run_rate" not in official.estimated_fields and "roic" not in official.estimated_fields


def test_a_loss_making_quarter_gives_a_negative_run_rate():
    n = compute_card_numbers(
        financials(latest_quarter_revenue=300.0, latest_quarter_operating_income=-30.0), price=120.0, estimates=estimates()
    )
    assert n.nopat_run_rate < 0 and n.roic_run_rate < 0
