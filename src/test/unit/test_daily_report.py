import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

import cli.daily_report as report
from cli.daily_report import ReportError, build_html, find_chrome, render_pdf, select_results
from models.stock_card_data import StockCard

DAY = date(2026, 11, 29)
USAGE = {"input_tokens": 23_672, "output_tokens": 3_738}


def tw_card(**overrides):
    payload = {
        "mention": {"name": "台積電", "ticker": "2330", "market": "tw_listed", "sentiment": "bullish", "quote": "需求沒有到頂"},
        "status": "ready",
        "note": "有息負債與現金取自 FinMind 財報（不含租賃負債）",
        "numbers": {
            "price": 2180.0, "market_cap": 565326.0, "enterprise_value": 541979.0, "pe_annualized": 22.2, "pb": 8.1,
            "nopat_annualized": 23000.0, "invested_capital": 44529.0, "roic": 0.537, "wacc": 0.085, "spread": 0.452,
            "interest_debt": 10316.0, "cash": 36219.0, "operating_margin": 0.58,
            "scenario_roic": {"trough": 0.352, "mid": 0.436, "peak": 0.537},
            "uses_estimates": True, "estimated_fields": ["wacc", "spread", "scenario_roic"],
        },
        "judgment": {
            "economics": "ROIC 遠高於資金成本", "duration": "先進製程領先", "governance": "資料不足，不下結論",
            "company_type": "long_term_compounder", "company_type_note": "看再投資空間",
            "blind_spots": ["缺乏現金流資料"],
        },
    }
    payload.update(overrides)
    return StockCard.model_validate(payload)


def us_card():
    return StockCard.model_validate(
        {
            "mention": {"name": "輝達", "ticker": "NVDA", "market": "us", "sentiment": "neutral"},
            "status": "ready",
            "numbers": {
                "currency": "USD", "price": 150.49, "market_cap": 36268.0, "enterprise_value": 35672.0,
                "nopat_annualized": 1997.0, "invested_capital": 2071.0, "roic": 0.965, "wacc": 0.095, "spread": 0.87,
                "interest_debt": 381.0, "cash": 977.0, "uses_estimates": True, "estimated_fields": ["wacc", "spread"],
            },
            "judgment": {
                "economics": "輕資產高報酬", "duration": "取決於 AI 需求", "governance": "資料不足",
                "company_type": "long_term_compounder", "company_type_note": "看護城河",
            },
        }
    )


def unsupported_card():
    return StockCard.model_validate(
        {"mention": {"name": "三星電子", "market": "other", "sentiment": "bullish"}, "status": "unsupported",
         "note": "外國公司（非台股、美股）的 ROIC 尚未支援"}
    )


def saved(video_id="vid1", saved_at="2026-11-29T14:46:32", cards=None, **extra):
    return {
        "video_id": video_id, "model": "claude-sonnet-5-5", "saved_at": saved_at, "caption_line": "字幕：1,140 句",
        "usage": USAGE, "cards": cards if cards is not None else [tw_card(), us_card(), unsupported_card()],
        "title": "記憶體亂流 AI踩剎車", "channel": "財經皓角", "upload_date": "2026-06-24",
        "url": f"https://www.youtube.com/watch?v={video_id}", **extra,
    }


# ---------------------------------------------------------------- what the page says
def test_the_page_names_the_day_the_episodes_and_the_total_cost():
    html = build_html([saved(), saved("vid2")], "2026-11-29")
    assert "2026-11-29" in html
    assert "2 集" in html and "6 檔" in html
    assert "約 US$0.169" in html  # two runs of 23,672 in + 3,738 out
    assert "記憶體亂流 AI踩剎車" in html and "財經皓角" in html
    assert 'href="https://www.youtube.com/watch?v=vid1"' in html


def test_the_summary_table_has_one_row_per_stock_with_the_headline_numbers():
    html = build_html([saved()], "2026-11-29")
    row = html[html.index("台積電"):]
    for text in ("2330", "上市", "看多", "53.7%", "8.5%", "+45.2%", "22.2 倍"):
        assert text in row
    assert "NVDA" in html and "美股" in html and "96.5%" in html


def test_estimated_figures_carry_the_estimate_mark_and_official_ones_do_not():
    html = build_html([saved(cards=[tw_card()])], "2026-11-29")
    assert 'ROIC</dt><dd>53.7%</dd>' in html  # official: no mark
    assert '資金成本 WACC</dt><dd>8.5%<sup class="est">估</sup></dd>' in html


def test_official_debt_and_cash_are_shown_with_the_lease_wording_of_their_market():
    html = build_html([saved()], "2026-11-29")
    assert "官方有息負債（不含租賃）</dt><dd>10,316 億</dd>" in html
    assert "官方現金</dt><dd>36,219 億</dd>" in html
    assert "官方有息負債（含租賃）</dt><dd>381 億美元</dd>" in html


def test_the_judgment_the_quote_and_the_blind_spots_are_on_the_page():
    html = build_html([saved(cards=[tw_card()])], "2026-11-29")
    for text in ("ROIC 遠高於資金成本", "先進製程領先", "資料不足，不下結論", "長期複利", "缺乏現金流資料", "需求沒有到頂"):
        assert text in html


def with_run_rate(card):
    payload = card.model_dump()
    payload["numbers"].update({"roic_run_rate": 0.637, "nopat_run_rate": 29300.0})
    return StockCard.model_validate(payload)


def test_the_card_shows_the_four_quarter_and_the_latest_quarter_figures_side_by_side():
    html = build_html([saved(cards=[with_run_rate(tw_card())])], "2026-11-29")
    assert "ROIC（四季合計）</dt><dd>53.7%</dd>" in html
    assert "ROIC（最新單季年化）</dt><dd>63.7%</dd>" in html
    assert "稅後營業利益（四季合計）</dt><dd>23,000 億</dd>" in html
    assert "稅後營業利益（最新單季年化）</dt><dd>29,300 億</dd>" in html
    assert "最新單季年化" not in build_html([saved(cards=[tw_card()])], "2026-11-29")


def test_the_run_rate_is_marked_when_it_rests_on_estimates():
    card = with_run_rate(tw_card())
    payload = card.model_dump()
    payload["numbers"]["estimated_fields"] = ["roic_run_rate"]
    html = build_html([saved(cards=[StockCard.model_validate(payload)])], "2026-11-29")
    assert '最新單季年化）</dt><dd>63.7%<sup class="est">估</sup></dd>' in html


def test_a_raised_peak_scenario_is_explained_on_the_card():
    card = tw_card()
    payload = card.model_dump()
    payload["numbers"].update({"peak_margin_raised": True, "operating_margin": 0.58})
    html = build_html([saved(cards=[StockCard.model_validate(payload)])], "2026-11-29")
    assert "高點情境取目前營業利益率 58.0%（Claude 估計的高點低於現況）" in html
    assert "高點情境取目前營業利益率" not in build_html([saved(cards=[card])], "2026-11-29")


def test_a_card_without_numbers_shows_why_and_no_detail_block():
    html = build_html([saved(cards=[unsupported_card()])], "2026-11-29")
    assert "三星電子" in html and "外國" in html
    assert "外國公司（非台股、美股）的 ROIC 尚未支援" in html
    assert "<dl" not in html


def test_text_from_youtube_and_claude_is_escaped():
    card = tw_card(judgment={
        "economics": "<script>alert(1)</script>", "duration": "x", "governance": "y",
        "company_type": "cyclical_value", "company_type_note": "z", "blind_spots": [],
    })
    html = build_html([saved(cards=[card], title="<img src=x onerror=1>")], "2026-11-29")
    assert "<script>" not in html and "<img src=x" not in html
    assert "&lt;script&gt;" in html and "&lt;img src=x onerror=1&gt;" in html


def test_an_episode_saved_before_titles_were_kept_shows_its_link_instead():
    old = {k: v for k, v in saved("oldvid").items() if k not in ("title", "channel", "upload_date", "url")}
    html = build_html([old], "2026-11-29")
    assert "oldvid" in html
    assert "https://www.youtube.com/watch?v=oldvid" in html


def test_the_page_explains_the_marks_and_is_not_advice():
    html = build_html([saved()], "2026-11-29")
    assert "估" in html and "不是買賣建議" in html


def test_the_print_layout_is_a4_and_uses_a_cjk_font():
    html = build_html([saved()], "2026-11-29")
    assert "size: A4" in html
    assert "PingFang TC" in html
    assert "<meta charset=\"utf-8\">" in html


# ---------------------------------------------------------------- which results
def write(results_dir, name, payload):
    results_dir.mkdir(exist_ok=True)
    data = dict(payload, cards=[card.model_dump(mode="json") for card in payload["cards"]])
    (results_dir / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_only_results_saved_on_that_day_are_selected_newest_first(tmp_path):
    write(tmp_path, "a", saved("a", "2026-11-29T09:00:00"))
    write(tmp_path, "b", saved("b", "2026-11-29T18:00:00"))
    write(tmp_path, "c", saved("c", "2026-11-28T23:00:00"))
    chosen = select_results(tmp_path, DAY, err=open("/dev/null", "w"))
    assert [item["video_id"] for item in chosen] == ["b", "a"]


def test_all_selects_every_result(tmp_path):
    write(tmp_path, "a", saved("a", "2026-11-29T09:00:00"))
    write(tmp_path, "c", saved("c", "2026-11-28T23:00:00"))
    assert len(select_results(tmp_path, None, err=open("/dev/null", "w"))) == 2


def test_no_folder_or_no_match_gives_an_empty_list(tmp_path):
    assert select_results(tmp_path / "missing", DAY, err=open("/dev/null", "w")) == []
    write(tmp_path, "c", saved("c", "2026-11-28T23:00:00"))
    assert select_results(tmp_path, DAY, err=open("/dev/null", "w")) == []


def test_an_unreadable_result_is_skipped_with_a_warning(tmp_path, capsys):
    import io
    write(tmp_path, "a", saved("a"))
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    err = io.StringIO()
    assert [item["video_id"] for item in select_results(tmp_path, DAY, err=err)] == ["a"]
    assert "broken.json" in err.getvalue()


# ---------------------------------------------------------------- making the PDF
class FakeChrome:
    def __init__(self, make_pdf=True, code=0):
        self.make_pdf, self.code, self.commands = make_pdf, code, []

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        target = next(arg for arg in command if arg.startswith("--print-to-pdf=")).split("=", 1)[1]
        if self.make_pdf:
            Path(target).write_bytes(b"%PDF-1.4 fake")
        return subprocess.CompletedProcess(command, self.code, "", "boom")


def test_render_prints_the_html_through_headless_chrome_into_the_pdf_path(tmp_path):
    fake = FakeChrome()
    pdf = tmp_path / "out" / "summary.pdf"
    render_pdf("<html>x</html>", pdf, chrome="/chrome", run=fake)
    command = fake.commands[0]
    assert command[0] == "/chrome"
    assert "--headless=new" in command and "--no-pdf-header-footer" in command
    assert f"--print-to-pdf={pdf}" in command
    assert command[-1].startswith("file://") and command[-1].endswith(".html")
    assert pdf.read_bytes().startswith(b"%PDF")
    assert pdf.with_suffix(".html").read_text(encoding="utf-8") == "<html>x</html>"  # kept next to the pdf


def test_chrome_output_goes_to_a_file_not_a_pipe(tmp_path):
    seen = {}

    def run(command, **kwargs):
        seen.update(kwargs)
        return FakeChrome()(command)

    render_pdf("x", tmp_path / "s.pdf", chrome="/chrome", run=run)
    assert "capture_output" not in seen and "stdout" in seen and seen["stdout"] is seen["stderr"]  # pipes can hang


def test_chrome_gets_its_own_profile_so_it_never_touches_the_users_browser(tmp_path):
    fake = FakeChrome()
    render_pdf("x", tmp_path / "s.pdf", chrome="/chrome", run=fake)
    profile = next(arg for arg in fake.commands[0] if arg.startswith("--user-data-dir="))
    assert str(tmp_path) in profile


def test_a_chrome_that_makes_no_pdf_is_an_error_and_the_html_stays(tmp_path):
    with pytest.raises(ReportError, match="沒有產生 PDF"):
        render_pdf("<html>x</html>", tmp_path / "s.pdf", chrome="/chrome", run=FakeChrome(make_pdf=False, code=1))
    assert (tmp_path / "s.html").exists()


def test_without_chrome_the_error_says_so_and_the_html_still_gets_written(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "find_chrome", lambda: None)
    with pytest.raises(ReportError, match="Chrome"):
        render_pdf("<html>x</html>", tmp_path / "s.pdf")
    assert (tmp_path / "s.html").exists()


def test_find_chrome_prefers_the_env_override(monkeypatch, tmp_path):
    exe = tmp_path / "chrome"
    exe.write_text("")
    monkeypatch.setenv("CHROME_PATH", str(exe))
    assert find_chrome() == str(exe)


@pytest.mark.skipif(find_chrome() is None, reason="Chrome is not installed")
def test_real_chrome_makes_a_pdf_with_chinese_text(tmp_path):
    pdf = tmp_path / "real.pdf"
    render_pdf(build_html([saved()], "2026-11-29"), pdf)
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 5_000
