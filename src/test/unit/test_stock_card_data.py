import pytest
from pydantic import ValidationError

from models.stock_card_data import CardNumbers, EstimateBatch, Estimates, Judgment, StockCard


def numbers_payload(**overrides):
    payload = {
        "price": 1000.0,
        "market_cap": 25000.0,
        "enterprise_value": 24000.0,
        "nopat_annualized": 1200.0,
        "invested_capital": 6000.0,
        "wacc": 0.08,
    }
    payload.update(overrides)
    return payload


def judgment_payload(**overrides):
    payload = {
        "economics": "ROIC 長期高於資金成本",
        "duration": "先進製程需求可望延續",
        "governance": "資本支出與股利政策穩定",
        "company_type": "long_term_compounder",
        "company_type_note": "看再投資空間與估值",
    }
    payload.update(overrides)
    return payload


def estimates_payload(**overrides):
    payload = {
        "interest_debt": 4000.0,
        "cash": 1000.0,
        "wacc": 0.075,
        "scenario_opm": {"trough": 0.06, "mid": 0.09, "peak": 0.13},
    }
    payload.update(overrides)
    return payload


def test_estimates_parse():
    estimates = Estimates.model_validate(estimates_payload())
    assert estimates.scenario_opm.mid == 0.09


@pytest.mark.parametrize(
    "overrides",
    [
        {"wacc": 0},
        {"wacc": 1.5},
        {"interest_debt": -1},
        {"cash": -1},
        {"scenario_opm": {"trough": 0.06, "mid": 0.09}},
    ],
)
def test_invalid_estimates_rejected(overrides):
    with pytest.raises(ValidationError):
        Estimates.model_validate(estimates_payload(**overrides))


def test_numbers_default_to_exact_and_complete():
    numbers = CardNumbers.model_validate(numbers_payload())
    assert numbers.uses_estimates is False
    assert numbers.estimated_fields == []
    assert numbers.incomplete is False


def test_numbers_using_estimates_must_name_the_estimated_fields():
    with pytest.raises(ValidationError):
        CardNumbers.model_validate(numbers_payload(uses_estimates=True))


def test_numbers_using_estimates_accepts_labelled_fields():
    numbers = CardNumbers.model_validate(
        numbers_payload(uses_estimates=True, estimated_fields=["roic", "wacc", "spread"])
    )
    assert numbers.estimated_fields == ["roic", "wacc", "spread"]


def test_numbers_reject_unknown_estimated_field_name():
    with pytest.raises(ValidationError):
        CardNumbers.model_validate(
            numbers_payload(uses_estimates=True, estimated_fields=["not_a_field"])
        )


def test_numbers_reject_non_positive_price():
    with pytest.raises(ValidationError):
        CardNumbers.model_validate(numbers_payload(price=0))


def test_judgment_blind_spots_may_be_empty_but_not_too_many():
    assert Judgment.model_validate(judgment_payload()).blind_spots == []
    with pytest.raises(ValidationError):
        Judgment.model_validate(judgment_payload(blind_spots=[f"項目{i}" for i in range(6)]))


def test_judgment_rejects_unknown_company_type():
    with pytest.raises(ValidationError):
        Judgment.model_validate(judgment_payload(company_type="growth"))


def test_judgment_overlong_text_rejected():
    with pytest.raises(ValidationError):
        Judgment.model_validate(judgment_payload(economics="字" * 301))


def test_card_starts_as_context_only_with_just_a_mention():
    card = StockCard.model_validate({"mention": {"name": "台積電", "ticker": "2330"}})
    assert card.status == "context_only"
    assert card.numbers is None
    assert card.judgment is None
    assert card.mention.ticker == "2330"


def test_ready_card_needs_numbers_and_judgment():
    base = {"mention": {"name": "台積電"}, "status": "ready"}
    with pytest.raises(ValidationError):
        StockCard.model_validate(base)
    with pytest.raises(ValidationError):
        StockCard.model_validate({**base, "numbers": numbers_payload()})
    with pytest.raises(ValidationError):
        StockCard.model_validate({**base, "judgment": judgment_payload()})


def test_complete_ready_card_parses():
    card = StockCard.model_validate(
        {
            "mention": {"name": "台積電", "ticker": "2330", "market": "tw_listed"},
            "status": "ready",
            "estimates": estimates_payload(),
            "numbers": numbers_payload(uses_estimates=True, estimated_fields=["roic"]),
            "judgment": judgment_payload(),
        }
    )
    assert card.status == "ready"
    assert card.numbers.estimated_fields == ["roic"]


def test_partial_card_keeps_numbers_without_a_judgment():
    card = StockCard.model_validate(
        {
            "mention": {"name": "台積電"},
            "status": "partial",
            "numbers": numbers_payload(),
            "note": "判斷文字產生失敗，只顯示數字",
        }
    )
    assert card.status == "partial"
    assert card.numbers is not None
    assert card.judgment is None


def test_estimate_batch_parses_one_item_per_company():
    batch = EstimateBatch.model_validate(
        {"items": [{"code": "2330", "estimates": estimates_payload()}, {"code": "2317", "estimates": estimates_payload()}]}
    )
    assert [item.code for item in batch.items] == ["2330", "2317"]


def test_estimate_batch_rejects_empty_and_invalid_items():
    with pytest.raises(ValidationError):
        EstimateBatch.model_validate({"items": []})
    with pytest.raises(ValidationError):
        EstimateBatch.model_validate({"items": [{"code": "2330", "estimates": estimates_payload(wacc=0)}]})


@pytest.mark.parametrize("status", ["insufficient_data", "needs_check", "unsupported", "pending"])
def test_non_ready_cards_need_no_numbers(status):
    card = StockCard.model_validate(
        {"mention": {"name": "某公司"}, "status": status, "note": "原因說明"}
    )
    assert card.status == status
    assert card.numbers is None


def test_invalid_status_rejected():
    with pytest.raises(ValidationError):
        StockCard.model_validate({"mention": {"name": "台積電"}, "status": "done"})


def test_card_json_roundtrip_preserves_data():
    original = StockCard.model_validate(
        {
            "mention": {"name": "台積電", "ticker": "2330", "market": "tw_listed"},
            "status": "ready",
            "numbers": numbers_payload(scenario_roic={"trough": 0.1, "mid": 0.15, "peak": 0.2}),
            "judgment": judgment_payload(),
        }
    )
    restored = StockCard.model_validate_json(original.model_dump_json())
    assert restored == original
