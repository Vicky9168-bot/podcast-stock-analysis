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

# CardNumbers fields that change when Estimates are supplied.
_ESTIMATE_DEPENDENT = (
    "enterprise_value",
    "invested_capital",
    "roic",
    "wacc",
    "spread",
    "scenario_roic",
    "required_nopat",
    "required_vs_current_x",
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


def compute_card_numbers(
    financials: Financials,
    price: float,
    estimates: Estimates | None = None,
    growth: float = DEFAULT_GROWTH,
) -> CardNumbers:
    """Compute ROIC, spread and valuation. Without estimates, debt and cash count as zero."""
    if price <= 0:
        raise ValueError("price must be positive")

    quarters = financials.quarter
    tax_rate = financials.tax_rate if financials.tax_rate is not None else DEFAULT_TAX_RATE
    nopat = financials.operating_income * (1 - tax_rate) * 4 / quarters

    debt = estimates.interest_debt if estimates else 0.0
    cash = estimates.cash if estimates else 0.0
    wacc = estimates.wacc if estimates else DEFAULT_WACC

    capital = financials.equity_total + debt - cash
    roic = nopat / capital if capital > 0 else None
    spread = roic - wacc if roic is not None else None

    # Scenarios use the same cash-netted capital as ``roic``, so the two are comparable. (The
    # skill's script divides by capital before cash, which made the scenarios look far lower.)
    scenario_roic: dict[str, float] = {}
    if estimates and capital > 0:
        capital_turn = financials.revenue * 4 / quarters / capital
        margins = estimates.scenario_opm
        scenario_roic = {
            name: margin * (1 - tax_rate) * capital_turn
            for name, margin in (("trough", margins.trough), ("mid", margins.mid), ("peak", margins.peak))
        }

    market_cap = price * financials.shares_m / 100  # 億元
    enterprise_value = market_cap + debt - cash + financials.nci
    required_nopat = enterprise_value * (wacc - growth)

    eps_annualized = financials.eps_ytd * 4 / quarters if financials.eps_ytd else None
    pe = price / eps_annualized if eps_annualized and eps_annualized > 0 else None
    pb = price / financials.bvps if financials.bvps else None

    numbers = {
        "price": price,
        "market_cap": market_cap,
        "enterprise_value": enterprise_value,
        "eps_annualized": eps_annualized,
        "pe_annualized": pe,
        "pb": pb,
        "nopat_annualized": nopat,
        "invested_capital": capital,
        "roic": roic,
        "wacc": wacc,
        "spread": spread,
        "scenario_roic": scenario_roic,
        "required_nopat": required_nopat,
        "required_vs_current_x": required_nopat / nopat if nopat > 0 else None,
        "incomplete": estimates is None,
    }
    if estimates:
        numbers["uses_estimates"] = True
        numbers["estimated_fields"] = [name for name in _ESTIMATE_DEPENDENT if numbers[name] not in (None, {})]
    return CardNumbers(**numbers)
