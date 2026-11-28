import pytest
from pydantic import ValidationError

from models.analysis_data import AnalysisResult


def valid_payload(**overrides):
    payload = {
        "headline": "費半重挫，資金轉向防禦",
        "summary": ["重點一", "重點二", "重點三"],
        "market_overview": {"headline": "美股收黑", "points": ["費半下跌", "殖利率上升"]},
        "macro_views": [
            {"title": "Fed", "detail": "年內降息預期降溫"},
            {"title": "油價", "detail": "地緣風險推升"},
        ],
        "industry_trends": [
            {"title": "AI 伺服器", "detail": "需求仍強"},
            {"title": "記憶體", "detail": "價格回升"},
        ],
        "risks": ["估值偏高", "地緣風險"],
    }
    payload.update(overrides)
    return payload


def test_valid_payload_parses_and_stocks_default_to_empty():
    result = AnalysisResult.model_validate(valid_payload())
    assert result.mentioned_stocks == []
    assert result.market_overview.points == ["費半下跌", "殖利率上升"]


def test_stock_needs_only_a_name():
    result = AnalysisResult.model_validate(valid_payload(mentioned_stocks=[{"name": "台積電"}]))
    stock = result.mentioned_stocks[0]
    assert stock.ticker is None
    assert stock.market is None
    assert stock.sentiment == "neutral"


def test_stock_with_full_details():
    stock = {
        "name": "NVIDIA",
        "ticker": "NVDA",
        "market": "us",
        "sentiment": "bullish",
        "quote": "需求還沒有看到頂",
    }
    result = AnalysisResult.model_validate(valid_payload(mentioned_stocks=[stock]))
    assert result.mentioned_stocks[0].market == "us"


def test_invalid_sentiment_rejected():
    with pytest.raises(ValidationError):
        AnalysisResult.model_validate(
            valid_payload(mentioned_stocks=[{"name": "台積電", "sentiment": "great"}])
        )


def test_invalid_market_rejected():
    with pytest.raises(ValidationError):
        AnalysisResult.model_validate(
            valid_payload(mentioned_stocks=[{"name": "台積電", "market": "jp"}])
        )


def test_too_few_summary_points_rejected():
    with pytest.raises(ValidationError):
        AnalysisResult.model_validate(valid_payload(summary=["只有一點"]))


def test_too_many_risks_rejected():
    with pytest.raises(ValidationError):
        AnalysisResult.model_validate(valid_payload(risks=[f"風險{i}" for i in range(6)]))


def test_missing_required_section_rejected():
    payload = valid_payload()
    del payload["market_overview"]
    with pytest.raises(ValidationError):
        AnalysisResult.model_validate(payload)


def test_overlong_headline_rejected_to_protect_slide_layout():
    with pytest.raises(ValidationError):
        AnalysisResult.model_validate(valid_payload(headline="字" * 41))


def test_whitespace_is_stripped():
    result = AnalysisResult.model_validate(valid_payload(headline="  標題  "))
    assert result.headline == "標題"


def test_json_roundtrip_preserves_data():
    original = AnalysisResult.model_validate(valid_payload(mentioned_stocks=[{"name": "台積電"}]))
    restored = AnalysisResult.model_validate_json(original.model_dump_json())
    assert restored == original


def test_json_schema_lists_required_sections():
    schema = AnalysisResult.model_json_schema()
    assert {"headline", "summary", "market_overview", "macro_views", "industry_trends", "risks"} <= set(
        schema["required"]
    )
    assert "mentioned_stocks" not in schema["required"]
