"""Shape of one stock card: the mention, program-computed numbers, Claude's estimates and judgment.

Money is in 億元 (100 million TWD) unless a field name says otherwise. Ratios such as ROIC,
WACC and operating margin are plain fractions (0.12 means 12%).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.analysis_data import MentionedStock

CardStatus = Literal[
    "context_only",  # only the host's remarks are shown, no numbers are attempted
    "pending",  # numbers and judgment are still being produced
    "ready",
    "partial",  # numbers are ready but Claude's written judgment failed
    "insufficient_data",  # the data source failed or has no filing for this company
    "needs_check",  # the ticker does not match the company name
    "unsupported",  # market without a data source yet (OTC, US)
]
CompanyType = Literal["long_term_compounder", "cyclical_value", "value_trap"]


class _Base(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class ScenarioMargins(_Base):
    """Operating margin in a trough, mid-cycle and peak year."""

    trough: float = Field(gt=-1, lt=1)
    mid: float = Field(gt=-1, lt=1)
    peak: float = Field(gt=-1, lt=1)


class Estimates(_Base):
    """Fields the official API lacks. Claude fills them in; every one is an estimate."""

    interest_debt: float = Field(ge=0)
    cash: float = Field(ge=0)
    wacc: float = Field(gt=0, lt=1)
    scenario_opm: ScenarioMargins


class CompanyEstimate(_Base):
    code: str = Field(min_length=1, max_length=12)
    estimates: Estimates


class EstimateBatch(_Base):
    """Claude's reply when it estimates the missing fields for every company of an episode at once."""

    items: list[CompanyEstimate] = Field(min_length=1, max_length=50)


class CardNumbers(_Base):
    """Numbers computed by the program. Claude never computes these."""

    currency: Literal["TWD", "USD"] = "TWD"  # amounts below are 億 of this currency
    price: float = Field(gt=0)
    market_cap: float = Field(ge=0)
    enterprise_value: float
    eps_annualized: float | None = None
    pe_annualized: float | None = None
    pb: float | None = None
    nopat_annualized: float
    invested_capital: float
    interest_debt: float | None = None  # the debt and cash that went into the numbers, reported or estimated
    cash: float | None = None
    nopat_run_rate: float | None = None  # the latest quarter's NOPAT times four; empty without a single quarter
    roic_run_rate: float | None = None  # that over the same capital as ``roic``
    operating_margin: float | None = None  # trailing operating income over revenue: today's margin, not a scenario
    roic: float | None = None
    wacc: float
    spread: float | None = None
    scenario_roic: dict[str, float] = Field(default_factory=dict)
    # True when Claude's peak margin was below today's, so the peak scenario used today's margin.
    peak_margin_raised: bool = False
    required_nopat: float | None = None  # NOPAT the current price implies
    required_vs_current_x: float | None = None
    # True when the figures use Estimates. Then ``estimated_fields`` names which ones, so the
    # page can label them "估計".
    uses_estimates: bool = False
    estimated_fields: list[str] = Field(default_factory=list)
    # True when interest-bearing debt was missing and ROIC fell back to equity only.
    incomplete: bool = False

    @model_validator(mode="after")
    def _estimates_must_be_labelled(self):
        if self.uses_estimates and not self.estimated_fields:
            raise ValueError("estimated_fields is required when uses_estimates is true")
        unknown = [name for name in self.estimated_fields if name not in type(self).model_fields]
        if unknown:
            raise ValueError(f"estimated_fields names unknown fields: {', '.join(unknown)}")
        return self


class Judgment(_Base):
    """Claude's written assessment, based on the computed numbers."""

    economics: str = Field(min_length=1, max_length=300)
    duration: str = Field(min_length=1, max_length=300)
    governance: str = Field(min_length=1, max_length=300)
    company_type: CompanyType
    company_type_note: str = Field(min_length=1, max_length=200)
    blind_spots: list[str] = Field(default_factory=list, max_length=5)  # only findings, may be empty


class StockCard(_Base):
    mention: MentionedStock
    status: CardStatus = "context_only"
    note: str | None = Field(default=None, max_length=200)  # why the card is not ready
    estimates: Estimates | None = None
    numbers: CardNumbers | None = None
    judgment: Judgment | None = None

    @model_validator(mode="after")
    def _ready_card_is_complete(self):
        if self.status == "ready" and (self.numbers is None or self.judgment is None):
            raise ValueError("a ready card needs both numbers and judgment")
        return self
