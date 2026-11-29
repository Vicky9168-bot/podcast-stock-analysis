import json
import io
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from cli.analyze import cost_of, default_builder, format_card, format_cost, main
from core.config import ConfigError, Settings
from core.structured_output import ClaudeRequestError
from models.analysis_data import MentionedStock
from models.stock_card_data import StockCard
from models.transcript_data import Transcript, TranscriptSegment
from models.video_data import VideoInfo
from services.youtube_service import YoutubeError

URL = "https://www.youtube.com/watch?v=abc123"
MAIN_PATH = Path(__file__).resolve().parents[2] / "main" / "python" / "cli" / "analyze.py"
ZERO = {"input_tokens": 0, "output_tokens": 0}


OUTPUT = {}  # the temporary output folder of the running test; keeps tests away from the real output/


@pytest.fixture(autouse=True)
def temp_output(tmp_path):
    OUTPUT["dir"] = tmp_path
    return tmp_path


def settings(model="claude-sonnet-5-5", fmp_key="fmp-test"):
    return Settings(anthropic_api_key="sk-ant-test", claude_model=model, output_dir=OUTPUT["dir"], fmp_api_key=fmp_key)


def info():
    return VideoInfo(video_id="abc123", title="早晨財經速解讀", channel="財經皓角", upload_date=date(2026, 11, 27), url=URL)


def transcript():
    segments = [TranscriptSegment(start=0, end=5, text="今天聊台積電"), TranscriptSegment(start=5, end=3725, text="外資買超")]
    return Transcript(audio_name="a.vtt", model="youtube-captions", language="zh-TW", duration_seconds=3725, segments=segments)


class FakeYoutube:
    def __init__(self, fetch_error=None, captions="yes"):
        self.fetch_error = fetch_error
        self.captions = captions
        self.urls = []

    def fetch_info(self, url):
        self.urls.append(url)
        if self.fetch_error:
            raise self.fetch_error
        return info()

    def fetch_subtitles(self, video):
        return transcript() if self.captions == "yes" else None


class FakeFinder:
    def __init__(self, stocks=(), counted=15000, error=None, usage=None):
        self.stocks = [MentionedStock(name=name) for name in stocks]
        self.counted = counted
        self.error = error
        self.total_usage = usage or {"input_tokens": 16000, "output_tokens": 2000}
        self.find_calls = 0
        self.count_calls = 0

    def count_input_tokens(self, transcript, info):
        self.count_calls += 1
        return self.counted

    def find(self, transcript, info):
        self.find_calls += 1
        if self.error:
            raise self.error
        return self.stocks


class FakeBuilder:
    def __init__(self, usage=None):
        self.total_usage = usage or {"input_tokens": 5000, "output_tokens": 6000}
        self.received = None

    def build_cards(self, mentions):
        self.received = mentions
        return [StockCard(mention=m, status="context_only", note="只顯示脈絡") for m in mentions]


class Run:
    def __init__(self, argv, youtube=None, finder=None, builder=None, load=None):
        self.youtube = youtube or FakeYoutube()
        self.finder = finder or FakeFinder()
        self.finders_made = 0
        self.builder = builder or FakeBuilder()
        self.built = 0
        self.out, self.err = io.StringIO(), io.StringIO()

        def make_builder(_settings):
            self.built += 1
            return self.builder

        self.code = main(
            argv,
            load=load or (lambda: settings()),
            youtube_factory=lambda: self.youtube,
            finder_factory=self._make_finder,
            builder_factory=make_builder,
            out=self.out,
            err=self.err,
        )

    def _make_finder(self, _settings):
        self.finders_made += 1
        return self.finder

    @property
    def printed(self):
        return self.out.getvalue()


# ---------------------------------------------------------------- estimate: free by construction
def test_estimate_counts_tokens_prints_the_cost_and_calls_nothing_paid():
    run = Run([URL, "--estimate"], finder=FakeFinder(counted=15000))
    assert run.code == 0
    assert run.finder.count_calls == 1
    assert run.finder.find_calls == 0  # the paid request is never made
    assert run.built == 0  # no card builder, so no Claude calls and no exchange requests
    assert "15,000 token" in run.printed
    # 15,000 input tokens at $2/M = $0.030; output 1,500-4,000 tokens at $10/M adds $0.015-0.040
    assert "US$0.045–0.070" in run.printed
    assert "每檔上市股票再加約 US$0.02–0.05" in run.printed


def test_estimate_for_a_model_without_a_price_says_so():
    run = Run([URL, "--estimate"], load=lambda: settings("claude-some-new-model"))
    assert run.code == 0
    assert "不在價格表" in run.printed


def test_estimate_still_shows_the_caption_summary():
    run = Run([URL, "--estimate"])
    assert "早晨財經速解讀" in run.printed
    assert "2 句" in run.printed and "1:02:05" in run.printed  # 3725 seconds


# ---------------------------------------------------------------- real run
def test_run_prints_the_stocks_the_cards_and_the_real_cost():
    run = Run([URL], finder=FakeFinder(stocks=("台積電", "國巨")))
    assert run.code == 0
    assert "找到 2 檔：台積電、國巨" in run.printed
    assert "■ 台積電" in run.printed and "■ 國巨" in run.printed
    assert [m.name for m in run.builder.received] == ["台積電", "國巨"]
    # (16,000 + 5,000) input and (2,000 + 6,000) output tokens: $0.042 + $0.080
    assert "輸入 21,000 + 輸出 8,000 token" in run.printed
    assert "US$0.122" in run.printed
    assert "抓財報並做 ROIC 卡片" in run.err.getvalue()  # progress goes to stderr


# ---------------------------------------------------------------- saved results
def test_a_finished_run_is_saved_under_the_video_id(temp_output):
    run = Run([URL], finder=FakeFinder(stocks=("台積電",)))
    saved = temp_output / "results" / "abc123.json"
    assert saved.exists()
    assert str(saved) in run.printed
    assert "--refresh" in run.printed


def test_running_the_same_video_again_reads_the_file_and_spends_nothing():
    Run([URL], finder=FakeFinder(stocks=("台積電", "國巨")))
    second = Run([URL], finder=FakeFinder(stocks=("別的",)))
    assert second.code == 0
    assert second.finder.find_calls == 0 and second.finder.count_calls == 0
    assert second.built == 0
    assert "這次沒有花費" in second.printed
    assert "找到 2 檔：台積電、國巨" in second.printed and "■ 國巨" in second.printed
    assert "當時的實際用量：輸入 21,000 + 輸出 8,000 token" in second.printed and "US$0.122" in second.printed
    assert "字幕：2 句" in second.printed  # the caption summary is kept too


def test_refresh_ignores_the_saved_file_and_runs_again():
    Run([URL], finder=FakeFinder(stocks=("台積電",)))
    again = Run([URL, "--refresh"], finder=FakeFinder(stocks=("國巨",)))
    assert again.finder.find_calls == 1
    assert "找到 1 檔：國巨" in again.printed
    third = Run([URL])  # and the new result replaced the old one
    assert "找到 1 檔：國巨" in third.printed


def test_estimate_never_reads_or_writes_the_saved_file(temp_output):
    Run([URL], finder=FakeFinder(stocks=("台積電",)))
    run = Run([URL, "--estimate"])
    assert run.finder.count_calls == 1  # still counts, instead of showing the saved result
    assert "這次沒有花費" not in run.printed


def test_a_failed_run_saves_nothing(temp_output):
    Run([URL], finder=FakeFinder(error=ClaudeRequestError("boom")))
    assert not (temp_output / "results").exists()


def test_an_unreadable_saved_file_is_reported_and_the_run_is_redone(temp_output):
    (temp_output / "results").mkdir()
    (temp_output / "results" / "abc123.json").write_text("{not json", encoding="utf-8")
    run = Run([URL], finder=FakeFinder(stocks=("台積電",)))
    assert run.code == 0
    assert "讀不了，重新計算" in run.err.getvalue()
    assert run.finder.find_calls == 1


def test_saved_cards_keep_their_numbers_and_estimates(temp_output):
    payload = ready_card().model_dump()
    payload["estimates"] = {"interest_debt": 1.0, "cash": 2.0, "wacc": 0.08, "scenario_opm": {"trough": 0.1, "mid": 0.2, "peak": 0.3}}
    card = StockCard.model_validate(payload)
    builder = FakeBuilder()
    builder.build_cards = lambda mentions: [card]
    Run([URL], finder=FakeFinder(stocks=("台積電",)), builder=builder)
    second = Run([URL])
    assert format_card(card) in second.printed


def test_an_unwritable_results_folder_only_warns(temp_output):
    (temp_output / "results").write_text("a file where the folder should be", encoding="utf-8")
    run = Run([URL], finder=FakeFinder(stocks=("台積電",)))
    assert run.code == 0
    assert "■ 台積電" in run.printed
    assert "沒能存檔" in run.err.getvalue()


def test_an_episode_without_stocks_says_so():
    run = Run([URL], finder=FakeFinder(stocks=()))
    assert run.code == 0
    assert "（沒有）" in run.printed
    assert "■" not in run.printed


# ---------------------------------------------------------------- failures stop before any spending
def test_missing_api_key_stops_before_touching_youtube():
    def no_key():
        raise ConfigError("ANTHROPIC_API_KEY is not set.")

    run = Run([URL], load=no_key)
    assert run.code == 1
    assert "ANTHROPIC_API_KEY" in run.err.getvalue()
    assert run.youtube.urls == []


def test_a_video_without_captions_stops_without_calling_claude():
    run = Run([URL], youtube=FakeYoutube(captions="none"), finder=FakeFinder(stocks=("台積電",)))
    assert run.code == 1
    assert "沒有 zh-TW 字幕" in run.err.getvalue()
    assert run.finder.find_calls == 0 and run.finder.count_calls == 0


def test_an_unusable_video_is_reported():
    run = Run([URL], youtube=FakeYoutube(fetch_error=YoutubeError("Private video")))
    assert run.code == 1
    assert "失敗：Private video" in run.err.getvalue()
    assert run.finder.find_calls == 0


def test_a_claude_failure_is_reported_and_no_cards_are_built():
    run = Run([URL], finder=FakeFinder(error=ClaudeRequestError("The reply did not match the expected format")))
    assert run.code == 1
    assert "失敗：" in run.err.getvalue()
    assert run.built == 0


def test_the_documented_command_runs_the_file_as_a_script():
    result = subprocess.run([sys.executable, str(MAIN_PATH), "--help"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "--estimate" in result.stdout


# ---------------------------------------------------------------- cost
def test_cost_uses_the_models_price_and_unknown_models_have_none():
    assert cost_of("claude-sonnet-5-5", {"input_tokens": 1_000_000, "output_tokens": 100_000}) == pytest.approx(3.0)
    assert cost_of("nope", {"input_tokens": 1, "output_tokens": 1}) is None


def test_format_cost_without_a_price_still_reports_tokens():
    text = format_cost("nope", {"input_tokens": 10, "output_tokens": 5}, ZERO)
    assert "輸入 10 + 輸出 5" in text and "US$" not in text


# ---------------------------------------------------------------- one card
def ready_card():
    return StockCard.model_validate(
        {
            "mention": {"name": "台積電", "ticker": "2330", "market": "tw_listed", "sentiment": "bullish", "quote": "需求沒有到頂"},
            "status": "ready",
            "numbers": {
                "price": 2180.0, "market_cap": 565326.0, "enterprise_value": 541979.0, "pe_annualized": 20.8, "pb": 8.1,
                "nopat_annualized": 25476.0, "invested_capital": 46632.0, "roic": 0.546, "wacc": 0.075, "spread": 0.471,
                "scenario_roic": {"trough": 0.2, "mid": 0.26, "peak": 0.318},
                "uses_estimates": True, "estimated_fields": ["roic", "wacc", "spread"],
            },
            "judgment": {
                "economics": "ROIC 高於資金成本", "duration": "需求延續", "governance": "資本配置穩健",
                "company_type": "long_term_compounder", "company_type_note": "看再投資空間與估值",
                "blind_spots": ["景氣高點可能墊高 ROIC"],
            },
        }
    )


def test_a_ready_card_shows_numbers_estimates_and_judgment():
    text = format_card(ready_card())
    assert "■ 台積電 2330（上市）　主持人：看多" in text
    assert "「需求沒有到頂」" in text
    assert "ROIC 54.6%（估）" in text and "資金成本 7.5%（估）" in text and "差距 +47.1%（估）" in text
    assert "市值 565,326 億" in text and "本益比 20.8 倍" in text and "股價淨值比 8.1 倍" in text
    assert "現金流 資料不足" in text
    assert "情境 ROIC（估）：谷底 20.0%、中位 26.0%、高點 31.8%" in text
    assert "公司型態：長期複利（看再投資空間與估值）" in text
    assert "賺錢能力：ROIC 高於資金成本" in text and "盲點：景氣高點可能墊高 ROIC" in text


def test_the_estimates_behind_roic_are_printed_so_they_can_be_checked():
    payload = ready_card().model_dump()
    payload["estimates"] = {"interest_debt": 1200.0, "cash": 18000.0, "wacc": 0.085, "scenario_opm": {"trough": 0.3, "mid": 0.4, "peak": 0.5}}
    card = StockCard.model_validate(payload)
    text = format_card(card)
    assert "有息負債 1,200　現金 18,000　資金成本 8.5%" in text
    assert "營業利益率 谷底 30.0%／中位 40.0%／高點 50.0%" in text
    assert "Claude 的估計" not in format_card(ready_card())  # nothing to show when no estimates were made


def us_card(**numbers):
    payload = ready_card().model_dump()
    payload["mention"] = {"name": "輝達", "ticker": "NVDA", "market": "us", "sentiment": "bullish"}
    payload["numbers"].update(
        {"currency": "USD", "interest_debt": 381.0, "cash": 977.0, "estimated_fields": ["wacc", "spread", "scenario_roic"],
         "market_cap": 36268.0, **numbers}
    )
    payload["estimates"] = {"interest_debt": 1.0, "cash": 1.0, "wacc": 0.09, "scenario_opm": {"trough": 0.3, "mid": 0.5, "peak": 0.6}}
    return StockCard.model_validate(payload)


def test_a_us_card_uses_us_dollars_and_shows_the_official_debt_and_cash():
    text = format_card(us_card())
    assert "■ 輝達 NVDA（美股）" in text
    assert "市值 36,268 億美元" in text
    assert "官方數字：有息負債 381、現金 977（億美元，含租賃）" in text
    assert "Claude 的估計（比率）：資金成本 9.0%" in text
    assert "營業利益率 谷底 30.0%／中位 50.0%／高點 60.0%" in text
    assert "有息負債 1" not in text  # Claude's unused guess for debt is not shown


def test_a_taiwan_card_still_says_yi_without_a_currency_name():
    assert "市值 565,326 億　" in format_card(ready_card())


def test_the_us_provider_is_wired_only_when_a_key_is_set(tmp_path):
    with_key = default_builder(Settings(anthropic_api_key="sk-ant-test", fmp_api_key="fmp-key", output_dir=tmp_path))
    without = default_builder(Settings(anthropic_api_key="sk-ant-test", output_dir=tmp_path))
    assert with_key._us_provider is not None
    assert without._us_provider is None


def test_a_taiwan_card_with_official_debt_says_leases_are_not_in_it():
    payload = us_card().model_dump()
    payload["mention"] = {"name": "台積電", "ticker": "2330", "market": "tw_listed", "sentiment": "bullish"}
    payload["numbers"].update({"currency": "TWD", "interest_debt": 10316.0, "cash": 36219.0})
    text = format_card(StockCard.model_validate(payload))
    assert "官方數字：有息負債 10,316、現金 36,219（億元，不含租賃）" in text
    assert "含租賃）" not in text.replace("不含租賃", "")


def test_a_raised_peak_scenario_is_explained_on_the_card():
    payload = ready_card().model_dump()
    payload["numbers"].update({"peak_margin_raised": True, "operating_margin": 0.58})
    payload["estimates"] = {"interest_debt": 1.0, "cash": 1.0, "wacc": 0.08, "scenario_opm": {"trough": 0.3, "mid": 0.4, "peak": 0.5}}
    text = format_card(StockCard.model_validate(payload))
    assert "Claude 估的高點營業利益率 50.0% 低於現況，高點情境改取現況 58.0%" in text
    assert "改取現況" not in format_card(ready_card())


def test_both_ways_of_counting_roic_are_printed_side_by_side():
    payload = ready_card().model_dump()
    payload["numbers"].update({"roic_run_rate": 0.637, "nopat_run_rate": 29300.0, "estimated_fields": ["wacc"]})
    text = format_card(StockCard.model_validate(payload))
    assert "ROIC 兩種算法：四季合計 54.6%（稅後營業利益 25,476 億）／最新單季年化 63.7%（29,300 億）" in text
    assert "最新單季年化" not in format_card(ready_card())


def test_the_run_rate_is_marked_as_an_estimate_when_it_rests_on_estimated_debt_and_cash():
    payload = ready_card().model_dump()
    payload["numbers"].update({"roic_run_rate": 0.637, "nopat_run_rate": 29300.0, "estimated_fields": ["roic", "roic_run_rate"]})
    text = format_card(StockCard.model_validate(payload))
    assert "四季合計 54.6%（估）" in text and "最新單季年化 63.7%（估）" in text


def test_default_builder_adds_finmind_only_with_a_token(tmp_path):
    with_token = default_builder(Settings(anthropic_api_key="sk-ant-test", finmind_api_token="fm-token", output_dir=tmp_path))
    without = default_builder(Settings(anthropic_api_key="sk-ant-test", output_dir=tmp_path))
    assert with_token._finmind is not None
    assert without._finmind is None


def test_only_estimated_figures_carry_the_estimate_mark():
    text = format_card(ready_card())
    assert "市值 565,326 億　" in text and "市值 565,326 億（估）" not in text
    assert "股價 2,180.00　" in text and "股價 2,180.00（估）" not in text


def test_a_foreign_company_card_says_which_market_it_is_from():
    card = StockCard.model_validate(
        {"mention": {"name": "三星", "ticker": "005930", "market": "other"}, "status": "unsupported", "note": "外國市場"}
    )
    assert "■ 三星 005930（外國）" in format_card(card)


def test_incomplete_numbers_carry_a_warning():
    card = ready_card()
    numbers = card.numbers.model_copy(update={"incomplete": True, "uses_estimates": False, "estimated_fields": []})
    text = format_card(card.model_copy(update={"numbers": numbers}))
    assert "可能偏高" in text
    assert "（估）" not in text.split("情境")[0]


@pytest.mark.parametrize(
    "status, expected",
    [
        ("insufficient_data", "資料不足：金融業財報格式不同，尚未支援"),
        ("needs_check", "待確認：金融業財報格式不同，尚未支援"),
        ("unsupported", "ROIC 尚未支援：金融業財報格式不同，尚未支援"),
        ("context_only", "只有節目脈絡：金融業財報格式不同，尚未支援"),
    ],
)
def test_cards_without_numbers_show_the_status_and_the_reason(status, expected):
    card = StockCard.model_validate({"mention": {"name": "國泰金"}, "status": status, "note": "金融業財報格式不同，尚未支援"})
    assert expected in format_card(card)


def test_a_partial_card_keeps_its_numbers_and_says_the_judgment_failed():
    card = ready_card()
    partial = card.model_copy(update={"status": "partial", "judgment": None, "note": "判斷文字產生失敗，只顯示數字"})
    text = format_card(partial)
    assert "ROIC 54.6%" in text
    assert "[判斷文字產生失敗，只顯示數字]" in text
    assert "賺錢能力" not in text


# ---------------------------------------------------------------- --stock: look up US tickers directly
def test_stock_looks_up_the_tickers_without_touching_youtube_or_the_finder():
    run = Run(["--stock", "AAPL", "MSFT"])
    assert run.code == 0
    assert [(m.name, m.ticker, m.market) for m in run.builder.received] == [
        ("AAPL", "AAPL", "us"), ("MSFT", "MSFT", "us"),
    ]
    assert run.youtube.urls == []
    assert run.finders_made == 0


def test_stock_prints_the_cards_and_the_cost_of_building_them_without_saving_anything():
    run = Run(["--stock", "AAPL"], builder=FakeBuilder(usage={"input_tokens": 1000, "output_tokens": 500}))
    assert "■ AAPL" in run.printed
    assert "實際用量：輸入 1,000 + 輸出 500 token" in run.printed
    assert "US$0.007" in run.printed
    assert not (OUTPUT["dir"] / "results").exists()
    assert "已存檔" not in run.printed


def test_stock_card_does_not_show_a_host_view_or_repeat_the_ticker():
    run = Run(["--stock", "AAPL"])
    assert "主持人" not in run.printed
    assert "■ AAPL（美股）" in run.printed


def test_stock_tickers_are_uppercased_and_repeats_dropped():
    run = Run(["--stock", "aapl", "AAPL", "msft"])
    assert [m.ticker for m in run.builder.received] == ["AAPL", "MSFT"]


def test_stock_without_an_fmp_key_says_so_and_builds_nothing():
    run = Run(["--stock", "AAPL"], load=lambda: settings(fmp_key=""))
    assert run.code == 1
    assert "FMP_API_KEY" in run.err.getvalue()
    assert run.built == 0


@pytest.mark.parametrize(
    "argv",
    [
        [URL, "--stock", "AAPL"],  # a link and tickers together
        ["--stock"],  # no ticker
        [],  # nothing to do
        ["--stock", "AAPL", "--estimate"],
        ["--stock", "AAPL", "--refresh"],
        ["--stock", "AAPL;rm"],  # not a ticker
    ],
)
def test_stock_rejects_bad_combinations_before_spending_anything(argv):
    with pytest.raises(SystemExit) as exc:
        Run(argv)
    assert exc.value.code == 2


# ---------------------------------------------------------------- --report: a PDF of what was saved
class ReportRun:
    def __init__(self, argv, render_error=None, saved_files=()):
        from datetime import date as _date

        results = OUTPUT["dir"] / "results"
        results.mkdir(exist_ok=True)
        for name, saved_at in saved_files:
            payload = {
                "video_id": name, "model": "claude-sonnet-5-5", "saved_at": saved_at, "caption_line": "字幕：1 句",
                "usage": {"input_tokens": 1000, "output_tokens": 500}, "title": f"節目 {name}", "channel": "頻道",
                "cards": [ready_card().model_dump(mode="json")],
            }
            (results / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        self.rendered = []
        self.youtube = FakeYoutube()
        self.out, self.err = io.StringIO(), io.StringIO()

        def render(html, path):
            if render_error:
                raise render_error
            self.rendered.append((html, path))

        self.code = main(
            argv, load=lambda: settings(), youtube_factory=lambda: self.youtube,
            finder_factory=lambda _s: pytest.fail("--report must not look for stocks"),
            builder_factory=lambda _s: pytest.fail("--report must not build cards"),
            render=render, today=lambda: _date(2026, 11, 29), out=self.out, err=self.err,
        )


def test_report_makes_the_pdf_of_todays_saved_results_without_spending_anything():
    run = ReportRun(["--report"], saved_files=[("a", "2026-11-29T10:00:00"), ("b", "2026-11-28T10:00:00")])
    assert run.code == 0
    (html, path), = run.rendered
    assert path == OUTPUT["dir"] / "reports" / "summary_2026-11-29.pdf"
    assert "節目 a" in html and "節目 b" not in html
    assert str(path) in run.out.getvalue()
    assert run.youtube.urls == []


def test_report_for_a_given_day_and_for_all():
    both = [("a", "2026-11-29T10:00:00"), ("b", "2026-11-28T10:00:00")]
    day = ReportRun(["--report", "2026-11-28"], saved_files=both)
    assert day.rendered[0][1].name == "summary_2026-11-28.pdf" and "節目 b" in day.rendered[0][0]
    everything = ReportRun(["--report", "all"], saved_files=both)
    assert everything.rendered[0][1].name == "summary_all.pdf"
    assert "節目 a" in everything.rendered[0][0] and "節目 b" in everything.rendered[0][0]


def test_report_with_nothing_saved_that_day_says_so_and_makes_no_file():
    run = ReportRun(["--report"], saved_files=[("b", "2026-11-28T10:00:00")])
    assert run.code == 1
    assert "2026-11-29" in run.err.getvalue() and "沒有" in run.err.getvalue()
    assert run.rendered == []


def test_report_failure_is_reported_not_raised():
    from cli.daily_report import ReportError

    run = ReportRun(["--report", "all"], render_error=ReportError("找不到 Chrome"), saved_files=[("a", "2026-11-29T10:00:00")])
    assert run.code == 1
    assert "找不到 Chrome" in run.err.getvalue()


@pytest.mark.parametrize(
    "argv",
    [[URL, "--report"], ["--report", "--stock", "AAPL"], ["--report", "--estimate"], ["--report", "--refresh"], ["--report", "yesterday"]],
)
def test_report_rejects_bad_combinations_and_dates(argv):
    with pytest.raises(SystemExit) as exc:
        ReportRun(argv)
    assert exc.value.code == 2


def test_a_finished_run_keeps_the_video_title_so_the_report_can_show_it():
    run = Run([URL], finder=FakeFinder(stocks=["台積電"]))
    saved = json.loads((OUTPUT["dir"] / "results" / "abc123.json").read_text(encoding="utf-8"))
    assert (saved["title"], saved["channel"], saved["upload_date"], saved["url"]) == ("早晨財經速解讀", "財經皓角", "2026-11-27", URL)
