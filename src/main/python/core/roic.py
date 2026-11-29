"""ROIC and valuation numbers for one stock. The single home of the formulas.

Pure calculation: no network, no I/O. A provider fetches the filings, Claude supplies
``Estimates`` for what the official data lacks, and this module turns both into ``CardNumbers``.
Formulas follow the tw-stock-roic-analysis skill (Vincent's ROIC framework). Amounts are in 億元.
"""

from pydantic import BaseModel, ConfigDict, Field

from models.stock_card_data import CardNumbers, Estimates

DEFAULT_TAX_RATE = 0.2  # used when the filing has no usable tax rate
DEFAULT_WACC = 0.08  # used when no estimate is given
DEFAULT_GROWTH = 0.03  # perpetual growth behind "what NOPAT does the price imply"

# CardNumbers fields that depend on an estimate. Debt and cash feed the first three; the cost of
# capital and the scenario margins feed the rest. When the filing reports debt and cash itself,
# the first three are official figures and are not labelled as estimates.
_DEBT_CASH_DEPENDENT = ("enterprise_value", "invested_capital", "roic", "roic_run_rate")
_WACC_DEPENDENT = ("wacc", "spread", "required_nopat", "required_vs_current_x")
_SCENARIO_DEPENDENT = ("scenario_roic",)
_FIELD_ORDER = (
    "enterprise_value", "invested_capital", "roic", "roic_run_rate", "wacc", "spread", "scenario_roic",
    "required_nopat", "required_vs_current_x",
)


class Financials(BaseModel):
    """Cumulative (year-to-date) filing figures. Extra keys from a provider are ignored."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    quarter: int = Field(ge=1, le=4)  # how many quarters the cumulative figures cover
    revenue: float
    operating_income: float
    tax_rate: float | None = None
    equity_total: float
    nci: float = 0.0  # non-controlling interest
    eps_ytd: float | None = None
    bvps: float | None = None
    shares_m: float = Field(gt=0)  # outstanding shares, in millions
    # Reported by the filing source when it has them (US filings do, the Taiwan exchange data does
    # not). Both must be present to be used; otherwise the estimates stand in.
    interest_debt: float | None = None
    cash: float | None = None
    # The newest single quarter, when the source gives quarters one by one (FinMind and FMP do, the
    # exchange's year-to-date files do not). Used to show the pace of the latest quarter.
    latest_quarter_revenue: float | None = None
    latest_quarter_operating_income: float | None = None


def compute_card_numbers(
    financials: Financials,
    price: float,
    estimates: Estimates | None = None,
    growth: float = DEFAULT_GROWTH,
    currency: str = "TWD",
) -> CardNumbers:
    """Compute ROIC, spread and valuation.

    Debt and cash come from the filing when it reports them, else from the estimates, else count
    as zero (and the numbers are marked incomplete).
    """
    if price <= 0:
        raise ValueError("price must be positive")

    quarters = financials.quarter
    tax_rate = financials.tax_rate if financials.tax_rate is not None else DEFAULT_TAX_RATE
    nopat = financials.operating_income * (1 - tax_rate) * 4 / quarters

    reported = financials.interest_debt is not None and financials.cash is not None
    if reported:
        debt, cash = financials.interest_debt, financials.cash
    else:
        debt = estimates.interest_debt if estimates else 0.0
        cash = estimates.cash if estimates else 0.0
    wacc = estimates.wacc if estimates else DEFAULT_WACC

    capital = financials.equity_total + debt - cash
    roic = nopat / capital if capital > 0 else None
    # The latest quarter times four, on the same capital: the pace of the newest quarter, next to the
    # year's total. For a growing company it is higher, and it takes no account of seasonality.
    nopat_run_rate = (
        financials.latest_quarter_operating_income * (1 - tax_rate) * 4
        if financials.latest_quarter_operating_income is not None
        else None
    )
    roic_run_rate = nopat_run_rate / capital if nopat_run_rate is not None and capital > 0 else None
    spread = roic - wacc if roic is not None else None

    # Scenarios use the same cash-netted capital as ``roic``, so the two are comparable. (The
    # skill's script divides by capital before cash, which made the scenarios look far lower.)
    scenario_roic: dict[str, float] = {}
    operating_margin = financials.operating_income / financials.revenue if financials.revenue > 0 else None
    peak_margin_raised = False
    if estimates and capital > 0:
        capital_turn = financials.revenue * 4 / quarters / capital
        margins = estimates.scenario_opm
        # A "best year" below this year is a contradiction: when Claude's peak margin is under today's,
        # the peak scenario uses today's margin instead (and the card says so).
        peak_margin = margins.peak
        if operating_margin is not None and operating_margin > peak_margin:
            peak_margin, peak_margin_raised = operating_margin, True
        scenario_roic = {
            name: margin * (1 - tax_rate) * capital_turn
            for name, margin in (("trough", margins.trough), ("mid", margins.mid), ("peak", peak_margin))
        }

    market_cap = price * financials.shares_m / 100  # 億元
    enterprise_value = market_cap + debt - cash + financials.nci
    required_nopat = enterprise_value * (wacc - growth)

    eps_annualized = financials.eps_ytd * 4 / quarters if financials.eps_ytd else None
    pe = price / eps_annualized if eps_annualized and eps_annualized > 0 else None
    pb = price / financials.bvps if financials.bvps else None

    numbers = {
        "currency": currency,
        "price": price,
        "market_cap": market_cap,
        "enterprise_value": enterprise_value,
        "eps_annualized": eps_annualized,
        "pe_annualized": pe,
        "pb": pb,
        "nopat_annualized": nopat,
        "operating_margin": operating_margin,
        "invested_capital": capital,
        "interest_debt": debt,
        "cash": cash,
        "roic": roic,
        "nopat_run_rate": nopat_run_rate,
        "roic_run_rate": roic_run_rate,
        "wacc": wacc,
        "spread": spread,
        "scenario_roic": scenario_roic,
        "peak_margin_raised": peak_margin_raised,
        "required_nopat": required_nopat,
        "required_vs_current_x": required_nopat / nopat if nopat > 0 else None,
        "incomplete": estimates is None and not reported,
    }
    estimated: set[str] = set()
    if estimates:
        estimated = set(_WACC_DEPENDENT + _SCENARIO_DEPENDENT)
        if not reported:
            estimated |= set(_DEBT_CASH_DEPENDENT)
    elif reported:
        estimated = set(_WACC_DEPENDENT)  # the cost of capital is an assumed default, not a filing figure
    if estimated:
        numbers["uses_estimates"] = True
        numbers["estimated_fields"] = [
            name for name in _FIELD_ORDER if name in estimated and numbers[name] not in (None, {})
        ]
    return CardNumbers(**numbers)
