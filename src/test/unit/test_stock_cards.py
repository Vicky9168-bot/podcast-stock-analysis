from types import SimpleNamespace

import pytest
from finmind_fakes import make_finmind
from fmp_fakes import make_fmp
from twse_fakes import basic_row, load_rows, make_provider

import core.stock_cards as cards_module
from core.config import Settings
from core.roic import compute_card_numbers
from core.stock_cards import (
    NOTE_EXCHANGE_DOWN,
    NOTE_FINMIND_DOWN,
    NOTE_JUDGMENT_FAILED,
    NOTE_NO_ESTIMATES,
    NOTE_UNSUPPORTED,
    CardBuilder,
    CardError,
    create_card_builder,
)
from core.structured_output import StructuredRequester
from models.analysis_data import MentionedStock
from models.stock_card_data import CompanyEstimate, EstimateBatch, Estimates, Judgment
from providers.finmind import FinmindError
from providers.fmp import REASON_ADR, REASON_FINANCIAL as REASON_US_FINANCIAL, REASON_NOT_COVERED, FmpError
from providers.twse import REASON_FINANCIAL, TwseProvider


def estimates(**overrides):
    payload = {
        "interest_debt": 4000.0,
        "cash": 1000.0,
        "wacc": 0.075,
        "scenario_opm": {"trough": 0.4, "mid": 0.5, "peak": 0.6},
    }
    payload.update(overrides)
    return Estimates.model_validate(payload)


def judgment(**overrides):
    payload = {
        "economics": "ROIC 高於資金成本",
        "duration": "先進製程需求延續",
        "governance": "資本配置穩健",
        "company_type": "long_term_compounder",
        "company_type_note": "看再投資空間與估值",
    }
    payload.update(overrides)
    return Judgment.model_validate(payload)


def batch_for(*codes):
    return EstimateBatch(items=[CompanyEstimate(code=code, estimates=estimates()) for code in codes])


def reply(parsed):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5)
    return SimpleNamespace(parsed_output=parsed, stop_reason="end_turn", stop_details=None, usage=usage)


def bad_replies():
    """Two replies with nothing parsed: the requester retries once, then gives up."""
    return [reply(None), reply(None)]


class FakeClaude:
    """Answers by output format; each format has its own queue of replies or exceptions."""

    def __init__(self, estimate_outcomes=(), judgment_outcomes=()):
        self.queues = {EstimateBatch: list(estimate_outcomes), Judgment: list(judgment_outcomes)}
        self.calls = []
        self.messages = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.queues[kwargs["output_format"]].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def calls_for(self, output_format):
        return [call for call in self.calls if call["output_format"] is output_format]


def make_builder(provider, claude, us_provider=None, finmind=None):
    estimate = StructuredRequester(claude, "m", 100, "low", error_cls=CardError)
    judge = StructuredRequester(claude, "m", 100, "low", error_cls=CardError)
    return CardBuilder(provider, estimate, judge, us_provider, finmind)


def mention(name, **kwargs):
    return MentionedStock(name=name, **kwargs)


# ---------------------------------------------------------------- happy path
def test_listed_stocks_become_ready_cards_with_numbers_and_judgment():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330", "2327"))], [reply(judgment()), reply(judgment())])
    built = make_builder(provider, claude).build_cards(
        [mention("台積電", ticker="2330", market="tw_listed", sentiment="bullish"), mention("國巨")]
    )
    assert [card.status for card in built] == ["ready", "ready"]
    first = built[0]
    assert first.mention.ticker == "2330"
    assert first.estimates == estimates()
    assert first.judgment == judgment()
    expected = compute_card_numbers(provider.get_company("2330").financials, 2180.0, estimates())
    assert first.numbers == expected
    assert first.numbers.uses_estimates is True


def test_matched_name_fills_in_the_ticker_and_market():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("3711"))], [reply(judgment())])
    card = make_builder(provider, claude).build_cards([mention("日月光")])[0]
    assert card.mention.name == "日月光"
    assert card.mention.ticker == "3711"
    assert card.mention.market == "tw_listed"


def test_one_estimate_call_covers_every_company_and_one_judgment_call_each():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330", "2327", "2317"))], [reply(judgment())] * 3)
    make_builder(provider, claude).build_cards([mention("台積電"), mention("國巨"), mention("鴻海")])
    estimate_calls = claude.calls_for(EstimateBatch)
    assert len(estimate_calls) == 1
    prompt = estimate_calls[0]["messages"][0]["content"]
    assert all(code in prompt for code in ("2330", "2327", "2317"))
    assert "38,987 億" in prompt  # the filing figures the estimates are based on
    assert len(claude.calls_for(Judgment)) == 3


def test_judgment_prompt_carries_the_numbers_the_hosts_view_and_the_estimate_labels():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    make_builder(provider, claude).build_cards(
        [mention("台積電", sentiment="bullish", quote="需求還沒有看到頂")]
    )
    prompt = claude.calls_for(Judgment)[0]["messages"][0]["content"]
    numbers = compute_card_numbers(provider.get_company("2330").financials, 2180.0, estimates())
    assert f"ROIC {numbers.roic:.1%}" in prompt
    assert "看多" in prompt
    assert "需求還沒有看到頂" in prompt
    assert "用到估計值" in prompt
    assert "roic" in prompt  # the field names that are estimated


def test_cards_come_back_in_the_order_of_the_mentions():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330", "2327"))], [reply(judgment()), reply(judgment())])
    built = make_builder(provider, claude).build_cards(
        [mention("國巨"), mention("輝達", market="us"), mention("台積電")]
    )
    assert [card.mention.name for card in built] == ["國巨", "輝達", "台積電"]
    assert [card.status for card in built] == ["ready", "unsupported", "ready"]


def test_total_usage_covers_the_estimate_and_every_judgment_call():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330", "2327"))], [reply(judgment()), reply(judgment())])
    builder = make_builder(provider, claude)
    assert builder.total_usage == {"input_tokens": 0, "output_tokens": 0}
    builder.build_cards([mention("台積電"), mention("國巨")])
    # each fake reply reports 10 input and 5 output tokens: one estimate plus two judgments
    assert builder.total_usage == {"input_tokens": 30, "output_tokens": 15}


def test_no_mentions_means_no_calls():
    provider, exchange = make_provider()
    claude = FakeClaude()
    assert make_builder(provider, claude).build_cards([]) == []
    assert claude.calls == []
    assert exchange.calls == []


# ---------------------------------------------------------------- cards that never reach Claude
@pytest.mark.parametrize("market", ["us", "tw_otc"])
def test_unsupported_markets_show_context_only_and_touch_nothing(market):
    provider, exchange = make_provider()
    claude = FakeClaude()
    card = make_builder(provider, claude).build_cards([mention("NVIDIA", market=market)])[0]
    assert card.status == "unsupported"
    assert card.note == NOTE_UNSUPPORTED[market]
    assert card.numbers is None
    assert claude.calls == []
    assert exchange.calls == []


def test_a_foreign_company_is_never_looked_up_among_taiwan_listings():
    # Samsung Electronics shares its short name with 三星科技 (5007). The ticker and market Claude
    # gives for a Korean company must stop it from being matched to the Taiwanese one.
    provider, exchange = make_provider()
    claude = FakeClaude()
    samsung = mention("三星", ticker="005930", market="other")
    card = make_builder(provider, claude).build_cards([samsung])[0]
    assert card.status == "unsupported"
    assert card.note == NOTE_UNSUPPORTED["other"]
    assert card.mention.ticker == "005930"  # the card keeps what the host talked about
    assert card.numbers is None
    assert claude.calls == []
    assert exchange.calls == []


def test_financial_company_is_insufficient_data_with_the_reason():
    provider, _ = make_provider()
    claude = FakeClaude()
    card = make_builder(provider, claude).build_cards([mention("國泰金")])[0]
    assert card.status == "insufficient_data"
    assert card.note == REASON_FINANCIAL
    assert claude.calls == []


def test_ticker_that_disagrees_with_the_name_needs_a_check():
    provider, _ = make_provider()
    claude = FakeClaude()
    card = make_builder(provider, claude).build_cards([mention("台積電", ticker="2317")])[0]
    assert card.status == "needs_check"
    assert "2317" in card.note
    assert claude.calls == []


def test_unknown_name_is_context_only_unless_the_market_says_it_is_listed():
    provider, _ = make_provider()
    claude = FakeClaude()
    builder = make_builder(provider, claude)
    unknown, claimed = builder.build_cards([mention("信驊"), mention("信驊", market="tw_listed")])
    assert unknown.status == "context_only"
    assert "只顯示節目脈絡" in unknown.note
    assert claimed.status == "needs_check"
    assert claude.calls == []


def test_missing_price_is_insufficient_data():
    prices = [row for row in load_rows("prices") if row["Code"] != "2330"]
    provider, _ = make_provider({"prices": prices})
    claude = FakeClaude()
    card = make_builder(provider, claude).build_cards([mention("台積電")])[0]
    assert card.status == "insufficient_data"
    assert "收盤價" in card.note


def test_unreachable_exchange_is_tried_once_not_once_per_stock():
    calls = []

    def always_down(url):
        calls.append(url)
        raise OSError("network is down")

    provider = TwseProvider(fetcher=always_down, sleep=lambda seconds: None, attempts=2)
    claude = FakeClaude()
    built = make_builder(provider, claude).build_cards(
        [mention("台積電"), mention("鴻海"), mention("國巨"), mention("NVIDIA", market="us")]
    )
    assert [card.status for card in built] == ["insufficient_data"] * 3 + ["unsupported"]
    assert built[0].note == NOTE_EXCHANGE_DOWN
    assert len(calls) == 2  # two attempts on the first dataset, then no more requests
    assert claude.calls == []


def test_only_companies_with_data_are_sent_for_estimation():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    built = make_builder(provider, claude).build_cards([mention("國泰金"), mention("台積電")])
    prompt = claude.calls_for(EstimateBatch)[0]["messages"][0]["content"]
    assert "2330" in prompt
    assert "2882" not in prompt
    assert [card.status for card in built] == ["insufficient_data", "ready"]


# ---------------------------------------------------------------- Claude failures
def test_failed_estimates_still_give_incomplete_numbers_and_a_judgment():
    provider, _ = make_provider()
    claude = FakeClaude(bad_replies(), [reply(judgment())])
    card = make_builder(provider, claude).build_cards([mention("台積電")])[0]
    assert card.status == "ready"
    assert card.estimates is None
    assert card.numbers.incomplete is True
    assert card.numbers.uses_estimates is False
    assert NOTE_NO_ESTIMATES in card.note
    prompt = claude.calls_for(Judgment)[0]["messages"][0]["content"]
    assert "沒有有息負債與現金的估計" in prompt


def test_company_missing_from_the_batch_is_computed_without_estimates():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment()), reply(judgment())])
    first, second = make_builder(provider, claude).build_cards([mention("台積電"), mention("國巨")])
    assert first.estimates is not None and first.numbers.incomplete is False
    assert second.estimates is None and second.numbers.incomplete is True
    assert NOTE_NO_ESTIMATES in second.note


def test_unknown_and_repeated_codes_in_the_batch_are_ignored():
    provider, _ = make_provider()
    repeated = EstimateBatch(
        items=[
            CompanyEstimate(code="9999", estimates=estimates()),
            CompanyEstimate(code="2330", estimates=estimates(wacc=0.07)),
            CompanyEstimate(code="2330", estimates=estimates(wacc=0.12)),
        ]
    )
    claude = FakeClaude([reply(repeated)], [reply(judgment())])
    card = make_builder(provider, claude).build_cards([mention("台積電")])[0]
    assert card.estimates.wacc == 0.07  # the first answer for a code wins


def test_failed_judgment_leaves_a_partial_card_and_the_others_continue():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330", "2327"))], [*bad_replies(), reply(judgment())])
    first, second = make_builder(provider, claude).build_cards([mention("台積電"), mention("國巨")])
    assert first.status == "partial"
    assert first.numbers is not None
    assert first.judgment is None
    assert NOTE_JUDGMENT_FAILED in first.note
    assert second.status == "ready"


# ---------------------------------------------------------------- progressive updates
def test_updates_arrive_context_first_then_numbers_then_judgment():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    seen = []
    make_builder(provider, claude).build_cards(
        [mention("台積電"), mention("NVIDIA", market="us")],
        on_update=lambda index, card: seen.append((index, card.status, card.numbers is not None, card.judgment is not None)),
    )
    assert seen == [
        (0, "pending", False, False),  # the host's remarks are shown first
        (1, "unsupported", False, False),
        (0, "pending", True, False),  # numbers filled in
        (0, "ready", True, True),  # then the judgment
    ]


# ---------------------------------------------------------------- factory
def test_create_card_builder_uses_settings(monkeypatch):
    captured = {}

    def fake_anthropic(**kwargs):
        captured.update(kwargs)
        return FakeClaude()

    monkeypatch.setattr(cards_module.anthropic, "Anthropic", fake_anthropic)
    settings = Settings(anthropic_api_key="sk-ant-test", claude_model="claude-sonnet-5-5")
    provider, _ = make_provider()
    builder = create_card_builder(settings, provider)
    assert captured == {"api_key": "sk-ant-test"}
    assert isinstance(builder, CardBuilder)


# ---------------------------------------------------------------- US stocks (FMP)
def us_claude(*codes):
    return FakeClaude([reply(batch_for(*codes))], [reply(judgment())] * len(codes))


def test_a_us_stock_becomes_a_ready_card_in_us_dollars_with_official_debt_and_cash():
    provider, _ = make_provider()
    fmp, _ = make_fmp()
    claude = us_claude("NVDA")
    card = make_builder(provider, claude, fmp).build_cards([mention("輝達", ticker="NVDA", market="us")])[0]
    numbers = card.numbers
    assert card.status == "ready"
    assert numbers.currency == "USD"
    assert (numbers.interest_debt, numbers.cash) == (pytest.approx(381.48), pytest.approx(977.31))
    assert numbers.invested_capital == pytest.approx(2666.66 + 381.48 - 977.31)
    assert "invested_capital" not in numbers.estimated_fields  # official, not estimated
    assert {"wacc", "spread", "scenario_roic"} <= set(numbers.estimated_fields)
    assert card.mention.market == "us" and card.mention.ticker == "NVDA"
    assert "NVIDIA Corporation" in card.note  # so a wrong ticker is visible on the card


def test_the_estimate_prompt_gives_us_figures_in_us_dollars_and_says_the_debt_is_official():
    provider, _ = make_provider()
    fmp, _ = make_fmp()
    claude = us_claude("NVDA")
    make_builder(provider, claude, fmp).build_cards([mention("輝達", ticker="NVDA", market="us")])
    prompt = claude.calls_for(EstimateBatch)[0]["messages"][0]["content"]
    assert "億美元" in prompt and "NVIDIA Corporation" in prompt
    assert "官方" in prompt and "381" in prompt  # official debt is shown, so Claude need not guess it
    assert "億美元" in claude.calls_for(Judgment)[0]["messages"][0]["content"]


def test_a_taiwan_and_a_us_stock_share_one_estimate_call():
    provider, _ = make_provider()
    fmp, _ = make_fmp()
    claude = FakeClaude([reply(batch_for("2330", "NVDA"))], [reply(judgment())] * 2)
    built = make_builder(provider, claude, fmp).build_cards(
        [mention("台積電", market="tw_listed"), mention("輝達", ticker="NVDA", market="us")]
    )
    assert [c.status for c in built] == ["ready", "ready"]
    assert [c.numbers.currency for c in built] == ["TWD", "USD"]
    assert len(claude.calls_for(EstimateBatch)) == 1


def test_without_an_fmp_provider_us_stocks_stay_unsupported():
    provider, _ = make_provider()
    card = make_builder(provider, FakeClaude()).build_cards([mention("輝達", ticker="NVDA", market="us")])[0]
    assert card.status == "unsupported" and card.note == NOTE_UNSUPPORTED["us"]


@pytest.mark.parametrize(
    "ticker, reason",
    [("MU", REASON_NOT_COVERED), ("JPM", REASON_US_FINANCIAL), ("TSM", REASON_ADR)],
)
def test_a_us_stock_without_usable_filings_says_why_and_costs_nothing(ticker, reason):
    provider, _ = make_provider()
    fmp, _ = make_fmp()
    claude = FakeClaude()
    card = make_builder(provider, claude, fmp).build_cards([mention("某公司", ticker=ticker, market="us")])[0]
    assert card.status == "insufficient_data"
    assert card.note == reason
    assert claude.calls == []


def test_a_us_stock_without_a_ticker_cannot_be_looked_up():
    provider, _ = make_provider()
    fmp, fake = make_fmp()
    card = make_builder(provider, FakeClaude(), fmp).build_cards([mention("SpaceX", market="us")])[0]
    assert card.status == "context_only"
    assert "代號" in card.note
    assert fake.calls == []


def test_a_us_data_outage_is_tried_once_not_once_per_stock():
    provider, _ = make_provider()
    fmp, fake = make_fmp(error=FmpError("down"), attempts=1)
    built = make_builder(provider, FakeClaude(), fmp).build_cards(
        [mention("輝達", ticker="NVDA", market="us"), mention("微軟", ticker="MSFT", market="us")]
    )
    assert [c.status for c in built] == ["insufficient_data"] * 2
    assert "美股資料" in built[0].note
    assert len(fake.calls) == 1


def test_a_us_outage_does_not_stop_taiwan_stocks():
    provider, _ = make_provider()
    fmp, _ = make_fmp(error=FmpError("down"), attempts=1)
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    built = make_builder(provider, claude, fmp).build_cards(
        [mention("輝達", ticker="NVDA", market="us"), mention("台積電", market="tw_listed")]
    )
    assert [c.status for c in built] == ["insufficient_data", "ready"]


def test_create_card_builder_wires_the_us_provider(monkeypatch):
    monkeypatch.setattr(cards_module.anthropic, "Anthropic", lambda **kwargs: FakeClaude())
    provider, _ = make_provider()
    fmp, _ = make_fmp()
    settings = Settings(anthropic_api_key="sk-ant-test")
    assert create_card_builder(settings, provider, fmp)._us_provider is fmp
    assert create_card_builder(settings, provider)._us_provider is None


# ---------------------------------------------------------------- Taiwan stocks through FinMind
OFFICIAL_DEBT = (770315125000 + 48065708000 + 213198411000) / 1e8  # 台積電's four interest-bearing lines, 億元
OFFICIAL_CASH = 3621893991000 / 1e8


def test_a_listed_company_gets_the_official_debt_and_cash_not_claudes_guess():
    provider, _ = make_provider()
    finmind, _ = make_finmind()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    card = make_builder(provider, claude, finmind=finmind).build_cards([mention("台積電", market="tw_listed")])[0]
    assert card.status == "ready"
    numbers = card.numbers
    assert numbers.interest_debt == pytest.approx(OFFICIAL_DEBT)  # Claude said 4,000
    assert numbers.cash == pytest.approx(OFFICIAL_CASH)  # Claude said 1,000
    assert "invested_capital" not in numbers.estimated_fields and "roic" not in numbers.estimated_fields
    assert "wacc" in numbers.estimated_fields  # the cost of capital is still Claude's
    assert numbers.currency == "TWD"


def test_the_card_says_where_the_debt_figure_comes_from_and_that_leases_are_not_in_it():
    provider, _ = make_provider()
    finmind, _ = make_finmind()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    card = make_builder(provider, claude, finmind=finmind).build_cards([mention("台積電")])[0]
    assert "FinMind" in card.note
    assert "不含租賃" in card.note


def test_claude_is_told_the_official_debt_and_cash_are_not_to_be_estimated():
    provider, _ = make_provider()
    finmind, _ = make_finmind()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    make_builder(provider, claude, finmind=finmind).build_cards([mention("台積電")])
    prompt = claude.calls_for(EstimateBatch)[0]["messages"][0]["content"]
    assert "官方有息負債（不含租賃）10,316 億" in prompt
    assert "不必估計" in prompt


def test_a_company_finmind_lacks_falls_back_to_the_exchange_and_estimates():
    provider, _ = make_provider()
    finmind, _ = make_finmind()  # has no 國巨 (2327)
    claude = FakeClaude([reply(batch_for("2327"))], [reply(judgment())])
    card = make_builder(provider, claude, finmind=finmind).build_cards([mention("國巨")])[0]
    assert card.status == "ready"
    assert "invested_capital" in card.numbers.estimated_fields  # debt and cash are Claude's again
    assert "FinMind" not in (card.note or "")


def test_when_finmind_is_down_every_listed_company_falls_back_and_it_is_asked_only_once():
    provider, _ = make_provider()
    finmind, fake = make_finmind(error=FinmindError("連不上 FinMind（網路問題）"), attempts=1)
    claude = FakeClaude([reply(batch_for("2330", "2327"))], [reply(judgment())] * 2)
    built = make_builder(provider, claude, finmind=finmind).build_cards([mention("台積電"), mention("國巨")])
    assert [card.status for card in built] == ["ready", "ready"]
    assert "invested_capital" in built[0].numbers.estimated_fields
    assert len(fake.calls) == 1


def test_a_financial_company_stays_unsupported_with_finmind_too():
    provider, _ = make_provider()
    finmind, _ = make_finmind()
    claude = FakeClaude()
    card = make_builder(provider, claude, finmind=finmind).build_cards([mention("國泰金", market="tw_listed")])[0]
    assert card.status == "insufficient_data"
    assert card.note == REASON_FINANCIAL
    assert claude.calls == []


def test_an_over_the_counter_company_gets_a_full_card():
    provider, _ = make_provider()
    finmind, _ = make_finmind()
    claude = FakeClaude([reply(batch_for("8299"))], [reply(judgment())])
    card = make_builder(provider, claude, finmind=finmind).build_cards([mention("群聯", market="tw_otc")])[0]
    assert card.status == "ready"
    assert (card.mention.ticker, card.mention.market) == ("8299", "tw_otc")
    assert card.numbers.interest_debt == pytest.approx(25646345000 / 1e8)
    assert "不含租賃" in card.note


def test_over_the_counter_stays_unsupported_without_a_finmind_provider():
    provider, _ = make_provider()
    card = make_builder(provider, FakeClaude()).build_cards([mention("群聯", market="tw_otc")])[0]
    assert card.status == "unsupported" and card.note == NOTE_UNSUPPORTED["tw_otc"]


def test_an_over_the_counter_name_that_cannot_be_matched_needs_a_check():
    provider, _ = make_provider()
    finmind, _ = make_finmind()
    card = make_builder(provider, FakeClaude(), finmind=finmind).build_cards([mention("不存在的公司", market="tw_otc")])[0]
    assert card.status == "needs_check"
    assert "上櫃" in card.note


def test_when_finmind_is_down_an_over_the_counter_company_cannot_fall_back():
    provider, _ = make_provider()
    finmind, _ = make_finmind(error=FinmindError("boom"), attempts=1)
    card = make_builder(provider, FakeClaude(), finmind=finmind).build_cards([mention("群聯", market="tw_otc")])[0]
    assert card.status == "insufficient_data"
    assert card.note == NOTE_FINMIND_DOWN


def test_create_card_builder_wires_the_finmind_provider(monkeypatch):
    monkeypatch.setattr(cards_module.anthropic, "Anthropic", lambda **kwargs: FakeClaude())
    provider, _ = make_provider()
    finmind, _ = make_finmind()
    settings = Settings(anthropic_api_key="sk-ant-test")
    assert create_card_builder(settings, provider, finmind_provider=finmind)._finmind is finmind
    assert create_card_builder(settings, provider)._finmind is None


# ---------------------------------------------------------------- scenarios must not be anchored on today
def margin_of(provider, code):
    f = provider.get_company(code).financials
    return f.operating_income / f.revenue


def batch_with_peak(code, peak):
    return EstimateBatch(items=[CompanyEstimate(code=code, estimates=estimates(scenario_opm={"trough": 0.1, "mid": 0.2, "peak": peak}))])


def test_the_estimate_prompt_shows_the_current_margin_apart_from_the_scenarios():
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    make_builder(provider, claude).build_cards([mention("台積電")])
    prompt = claude.calls_for(EstimateBatch)[0]["messages"][0]["content"]
    assert f"最近四季營業利益率 {margin_of(provider, '2330'):.1%}（現況，不是景氣情境）" in prompt


def test_the_estimate_rules_say_peak_is_a_past_best_year_not_a_copy_of_today():
    system = claude_system(EstimateBatch)
    assert "過去景氣循環中最好的年度" in system
    assert "不要直接填現況" in system


def claude_system(output_format):
    provider, _ = make_provider()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    make_builder(provider, claude).build_cards([mention("台積電")])
    return claude.calls_for(output_format)[0]["system"]


@pytest.mark.parametrize(
    "peak_ratio, wording",  # the estimated peak margin as a multiple of today's margin
    [(1.0, "已達或超過估計的高點"), (0.9, "已達或超過估計的高點"), (1.05, "接近估計的高點"), (1.5, "明顯低於估計的高點")],
)
def test_the_judgment_prompt_states_where_today_stands_against_the_estimated_peak(peak_ratio, wording):
    provider, _ = make_provider()
    margin = margin_of(provider, "2330")
    claude = FakeClaude([reply(batch_with_peak("2330", margin * peak_ratio))], [reply(judgment())])
    make_builder(provider, claude).build_cards([mention("台積電")])
    prompt = claude.calls_for(Judgment)[0]["messages"][0]["content"]
    assert f"目前營業利益率 {margin:.1%}" in prompt
    assert "估計的情境營業利益率：谷底 10.0%、中位 20.0%" in prompt
    assert f"目前營業利益率相對估計高點：{wording}" in prompt


def test_the_judgment_prompt_says_when_the_peak_scenario_was_raised_to_today():
    provider, _ = make_provider()
    margin = margin_of(provider, "2330")
    claude = FakeClaude([reply(batch_with_peak("2330", margin * 0.9))], [reply(judgment())])
    make_builder(provider, claude).build_cards([mention("台積電")])
    prompt = claude.calls_for(Judgment)[0]["messages"][0]["content"]
    assert f"高點情境 ROIC 已改取目前營業利益率 {margin:.1%}" in prompt
    assert "並非另有高點" in prompt


def test_the_judgment_prompt_is_silent_when_the_peak_was_not_raised():
    provider, _ = make_provider()
    margin = margin_of(provider, "2330")
    claude = FakeClaude([reply(batch_with_peak("2330", margin * 1.2))], [reply(judgment())])
    make_builder(provider, claude).build_cards([mention("台積電")])
    assert "已改取目前營業利益率" not in claude.calls_for(Judgment)[0]["messages"][0]["content"]


def test_the_judgment_rules_say_how_to_describe_a_raised_peak():
    assert "已改取目前營業利益率" in claude_system(Judgment)


def test_the_judgment_rules_forbid_calling_today_a_peak_just_because_two_roic_numbers_match():
    system = claude_system(Judgment)
    assert "只看輸入裡「目前營業利益率相對估計高點」" in system
    assert "數字相近" in system


def test_without_estimates_the_judgment_prompt_has_no_peak_comparison():
    provider, _ = make_provider()
    claude = FakeClaude(bad_replies(), [reply(judgment())])  # the estimate call fails
    make_builder(provider, claude).build_cards([mention("台積電")])
    prompt = claude.calls_for(Judgment)[0]["messages"][0]["content"]
    assert "相對估計高點" not in prompt


# ---------------------------------------------------------------- the run rate in the judgment prompt
def test_the_judgment_prompt_puts_the_run_rate_next_to_the_four_quarter_figures():
    provider, _ = make_provider()
    finmind, _ = make_finmind()
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    card = make_builder(provider, claude, finmind=finmind).build_cards([mention("台積電")])[0]
    prompt = claude.calls_for(Judgment)[0]["messages"][0]["content"]
    assert f"ROIC 兩種算法：四季合計 {card.numbers.roic:.1%}、最新單季年化 {card.numbers.roic_run_rate:.1%}" in prompt
    assert "單季放大四倍" in claude_system(Judgment)  # the rules say what the run rate is not


def test_without_a_single_quarter_the_prompt_has_no_run_rate_line():
    provider, _ = make_provider()  # the exchange's year-to-date data has no single quarter
    claude = FakeClaude([reply(batch_for("2330"))], [reply(judgment())])
    make_builder(provider, claude).build_cards([mention("台積電")])
    assert "最新單季年化" not in claude.calls_for(Judgment)[0]["messages"][0]["content"]
