"""Builds the stock cards for one episode (listed Taiwan stocks first, see design doc 6).

Taiwan companies take their debt and cash from a ``FinmindProvider`` when one is given (listed
ones fall back to the exchange data and Claude's estimates when FinMind has nothing or is down;
over-the-counter ones need FinMind and are "unsupported" without it).

US stocks are handled when an ``FmpProvider`` is given: their ticker is looked up directly and
their filings report debt and cash, so only the cost of capital and the scenario margins are
estimated. Without that provider US stocks stay "unsupported".

For every mentioned stock: match the name to a listed company, fetch its filing and price, ask
Claude once for the fields the exchange lacks, compute the numbers in ``core.roic``, then ask
Claude for a written judgment per stock. Cards are reported as each phase finishes, so a page can
show the host's remarks first and fill in numbers and judgment afterwards.
"""

from collections.abc import Callable
from dataclasses import dataclass

import anthropic

from core.config import Settings
from core.roic import Financials, compute_card_numbers
from core.structured_output import ClaudeRequestError, StructuredRequester
from models.analysis_data import MentionedStock
from models.stock_card_data import CardNumbers, EstimateBatch, Estimates, Judgment, StockCard
from providers.finmind import FinmindError, FinmindProvider
from providers.fmp import FmpError, FmpProvider
from providers.twse import CompanyData, TwseError, TwseProvider

ESTIMATE_MAX_TOKENS = 4000
JUDGMENT_MAX_TOKENS = 3000
EFFORT = "medium"
MAX_NOTE_CHARS = 200
NEAR_PEAK_RATIO = 0.9  # today's margin at or above this share of the estimated peak counts as near it

NOTE_UNSUPPORTED = {
    "tw_otc": "上櫃股票的 ROIC 尚未支援",
    "us": "美股的 ROIC 尚未支援",
    "other": "外國公司（非台股、美股）的 ROIC 尚未支援",  # never looked up among Taiwan listings: names can collide
}
NOTE_EXCHANGE_DOWN = "證交所資料暫時無法取得，稍後再試"
NOTE_US_DOWN = "美股資料（FMP）暫時無法取得，稍後再試"
NOTE_FINMIND_DOWN = "上櫃資料（FinMind）暫時無法取得，稍後再試"
NOTE_OFFICIAL_TW = "有息負債與現金取自 FinMind 財報（不含租賃負債）"
NOTE_NO_TICKER = "沒有股票代號，無法查美股財報，只顯示節目脈絡"
NOTE_NO_PRICE = "證交所沒有這檔的最新收盤價"
NOTE_NO_ESTIMATES = "沒有取得估計值，ROIC 以權益計算，標為不完整"
NOTE_JUDGMENT_FAILED = "判斷文字產生失敗，只顯示數字"

ESTIMATE_SYSTEM = """你是台股與美股財務分析助手。官方財報沒有有息負債、現金、資金成本與景氣情境的利潤率，需要你依公開資訊合理估計。

規則：
- 每一家公司都要回覆一組估計，code 必須與輸入的代號完全相同，不可漏、不可多。
- interest_debt（有息負債，含短長期借款與公司債）與 cash（現金及約當現金、短期投資），單位依輸入：台股是億元，美股是億美元，不能為負。輸入已附官方有息負債與現金的公司，這兩欄直接填輸入的數字。
- wacc 是加權平均資金成本，用小數表示（0.08 代表 8%）。
- scenario_opm 是營業利益率（小數），描述公司過去數個景氣循環的區間，不是現況：trough 是景氣谷底年，mid 是循環平均，peak 是過去景氣循環中最好的年度。輸入會附最近四季的營業利益率（現況），peak 不要直接填現況；只有現況本身已是公司歷史最佳時，peak 才可以等於或高於現況。
- 這些都是估計值，網頁上會標示「估計」。不確定時給出保守、合理的數字，不要拒絕回答。
- 不要輸出任何輸入裡沒有的公司。"""

JUDGMENT_SYSTEM = """你是依 Vincent 商用課程 ROIC 框架（Economics × Duration × Governance）寫個股判斷的分析助手。

規則：
- 全部使用繁體中文，寫成能直接放進卡片的精簡短句；各欄位有長度限制。
- 數字以輸入提供的為準，不要自己重新計算，也不要編造輸入沒有的數字。
- 能不能說「現況接近景氣高點」，只看輸入裡「目前營業利益率相對估計高點」那一行：明顯低於就不可以說現況在高點；已達或超過時，要說明這是依估計的高點得出，仍屬估計。不可以只因為 ROIC 和某個情境 ROIC 數字相近就說現況是景氣高點。輸入說高點情境已改取目前營業利益率時，只能說現況已是估計中的高檔，不可以寫成現況之外還有高點空間。
- 標示為「估計」的數字要在文字裡視為估計，不可當成確定的事實。
- 沒有現金流資料，不要推測現金流的數值或品質。
- 輸入若附「最新單季年化」，它只是把最近一季的單季放大四倍，沒考慮季節性，不代表未來；可以用它說明公司成長加速或放緩（高於四季合計代表最新一季比過去一年平均更好），但不要當成預測。
- Economics：ROIC 與 spread 代表什麼、高低的可能來源。Duration：高報酬能撐多久、再投資空間。Governance：資本配置與利益結構，只寫你有把握的部分。
- company_type 只能是：long_term_compounder（ROIC 長期明顯高於資金成本且有高報酬再投資）、cyclical_value（ROIC 接近資金成本、隨景氣波動）、value_trap（估值低但內在價值在下降）。company_type_note 說明該型態應該看什麼。
- blind_spots 只列你確實發現的疑點（例如 ROIC 可能被景氣高點墊高、資本結構造成的錯覺），沒有就留空。
- 不提供買賣建議，也不預測股價。"""

CardUpdate = Callable[[int, StockCard], None]


class CardError(ClaudeRequestError):
    """Raised when Claude cannot produce a valid reply for a card step."""


@dataclass
class _Run:
    """State of one build: which stocks still have a card in progress."""

    cards: list[StockCard]
    companies: dict[int, CompanyData]
    exchange_down: bool = False
    us_down: bool = False
    finmind_down: bool = False


class CardBuilder:
    def __init__(
        self,
        provider: TwseProvider,
        estimate_requester: StructuredRequester,
        judgment_requester: StructuredRequester,
        us_provider: FmpProvider | None = None,
        finmind_provider: FinmindProvider | None = None,
    ):
        self._provider = provider
        self._us_provider = us_provider
        self._finmind = finmind_provider
        self._estimate_requester = estimate_requester
        self._judgment_requester = judgment_requester

    @property
    def total_usage(self) -> dict[str, int]:
        """Tokens used so far by both kinds of Claude call, for reporting what a run cost."""
        estimate, judgment = self._estimate_requester.total_usage, self._judgment_requester.total_usage
        return {name: estimate[name] + judgment[name] for name in estimate}

    def build_cards(
        self, mentions: list[MentionedStock], on_update: CardUpdate | None = None
    ) -> list[StockCard]:
        """One card per mention, in order. ``on_update(index, card)`` fires after every phase."""
        emit = on_update or (lambda index, card: None)
        run = _Run(cards=[], companies={})

        for index, mention in enumerate(mentions):
            card, company = self._classify(mention, run)
            run.cards.append(card)
            if company is not None:
                run.companies[index] = company
            emit(index, card)
        if not run.companies:
            return run.cards

        estimates = self._estimate(run.companies)
        for index, company in run.companies.items():
            run.cards[index] = self._with_numbers(run.cards[index], company, estimates.get(company.code))
            emit(index, run.cards[index])

        for index, company in run.companies.items():
            card = run.cards[index]
            if card.status != "pending":
                continue
            run.cards[index] = self._with_judgment(card, company)
            emit(index, run.cards[index])
        return run.cards

    # ------------------------------------------------------------------ phase 1: match and fetch
    def _classify(self, mention: MentionedStock, run: _Run) -> tuple[StockCard, CompanyData | None]:
        if mention.market == "us" and self._us_provider is not None:
            return self._classify_us(mention, run)
        if mention.market == "tw_otc" and self._finmind is not None:
            return self._classify_otc(mention, run)
        if mention.market in NOTE_UNSUPPORTED:
            return StockCard(mention=mention, status="unsupported", note=NOTE_UNSUPPORTED[mention.market]), None
        if run.exchange_down:
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_EXCHANGE_DOWN), None

        try:
            resolution = self._provider.resolve(mention.name, mention.ticker)
            if resolution.status == "matched":
                company = self._official_company(resolution.code, run) or self._provider.get_company(resolution.code)
        except TwseError:
            run.exchange_down = True  # do not retry the exchange for every remaining stock
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_EXCHANGE_DOWN), None

        if resolution.status == "needs_check":
            return StockCard(mention=mention, status="needs_check", note=_clip(resolution.reason)), None
        if resolution.status == "not_found":
            if mention.market == "tw_listed":
                return StockCard(mention=mention, status="needs_check", note=_clip(resolution.reason)), None
            note = f"{resolution.reason}，只顯示節目脈絡"
            return StockCard(mention=mention, status="context_only", note=_clip(note)), None

        if company.financials is None:
            return StockCard(mention=mention, status="insufficient_data", note=_clip(company.unavailable_reason)), None
        if company.price is None:
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_NO_PRICE), None
        resolved = mention.model_copy(update={"ticker": company.code, "market": "tw_listed"})
        return StockCard(mention=resolved, status="pending", note=_official_note(company)), company

    def _official_company(self, code: str, run: _Run) -> CompanyData | None:
        """The company with FinMind's official debt and cash, or None to use the exchange data instead."""
        if self._finmind is None or run.finmind_down:
            return None
        try:
            company = self._finmind.get_company(code)
        except FinmindError:
            run.finmind_down = True  # do not retry the service for every remaining stock
            return None
        return company if company.financials is not None and company.price is not None else None

    def _classify_otc(self, mention: MentionedStock, run: _Run) -> tuple[StockCard, CompanyData | None]:
        if run.finmind_down:
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_FINMIND_DOWN), None
        try:
            resolution = self._finmind.resolve_otc(mention.name, mention.ticker)
            company = self._finmind.get_company(resolution.code) if resolution.status == "matched" else None
        except FinmindError:
            run.finmind_down = True
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_FINMIND_DOWN), None

        if resolution.status != "matched":
            return StockCard(mention=mention, status="needs_check", note=_clip(resolution.reason)), None
        if company.financials is None:
            return StockCard(mention=mention, status="insufficient_data", note=_clip(company.unavailable_reason)), None
        if company.price is None:
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_NO_PRICE), None
        resolved = mention.model_copy(update={"ticker": company.code, "market": "tw_otc"})
        return StockCard(mention=resolved, status="pending", note=_official_note(company)), company

    def _classify_us(self, mention: MentionedStock, run: _Run) -> tuple[StockCard, CompanyData | None]:
        symbol = (mention.ticker or "").strip()
        if not symbol:
            return StockCard(mention=mention, status="context_only", note=NOTE_NO_TICKER), None
        if run.us_down:
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_US_DOWN), None
        try:
            company = self._us_provider.get_company(symbol)
        except FmpError:
            run.us_down = True  # do not retry the service for every remaining stock
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_US_DOWN), None
        if company.financials is None:
            return StockCard(mention=mention, status="insufficient_data", note=_clip(company.unavailable_reason)), None
        if company.price is None:
            return StockCard(mention=mention, status="insufficient_data", note=NOTE_NO_PRICE), None
        # Name the company the ticker was matched to, so a ticker Claude got wrong is visible on the card.
        note = f"資料來源公司：{company.name}（{company.code}）"
        return StockCard(mention=mention, status="pending", note=note), company

    # ------------------------------------------------------------------ phase 2: estimates and numbers
    def _estimate(self, companies: dict[int, CompanyData]) -> dict[str, Estimates]:
        """One Claude call for every company of the episode. Empty when the call fails."""
        unique = {company.code: company for company in companies.values()}
        prompt = "請估計以下公司缺少的欄位：\n\n" + "\n\n".join(_describe_company(c) for c in unique.values())
        try:
            batch = self._estimate_requester.request(ESTIMATE_SYSTEM, prompt, EstimateBatch)
        except ClaudeRequestError:
            return {}
        estimates: dict[str, Estimates] = {}
        for item in batch.items:
            if item.code in unique and item.code not in estimates:  # ignore unknown and repeated codes
                estimates[item.code] = item.estimates
        return estimates

    @staticmethod
    def _with_numbers(card: StockCard, company: CompanyData, estimates: Estimates | None) -> StockCard:
        try:
            numbers = compute_card_numbers(company.financials, company.price, estimates, currency=company.currency)
        except ValueError:
            return card.model_copy(update={"status": "insufficient_data", "note": "財報數字無法計算"})
        update: dict = {"numbers": numbers, "estimates": estimates}
        if estimates is None:
            update["note"] = _add_note(card.note, NOTE_NO_ESTIMATES)
        return card.model_copy(update=update)

    # ------------------------------------------------------------------ phase 3: judgment
    def _with_judgment(self, card: StockCard, company: CompanyData) -> StockCard:
        prompt = _judgment_prompt(card, company)
        try:
            judgment = self._judgment_requester.request(JUDGMENT_SYSTEM, prompt, Judgment)
        except ClaudeRequestError:
            return card.model_copy(
                update={"status": "partial", "note": _add_note(card.note, NOTE_JUDGMENT_FAILED)}
            )
        return card.model_copy(update={"status": "ready", "judgment": judgment})


def create_card_builder(
    settings: Settings,
    provider: TwseProvider,
    us_provider: FmpProvider | None = None,
    finmind_provider: FinmindProvider | None = None,
) -> CardBuilder:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
    model = settings.claude_model
    return CardBuilder(
        provider,
        StructuredRequester(client, model, ESTIMATE_MAX_TOKENS, EFFORT, error_cls=CardError),
        StructuredRequester(client, model, JUDGMENT_MAX_TOKENS, EFFORT, error_cls=CardError),
        us_provider,
        finmind_provider,
    )


def _describe_company(company: CompanyData) -> str:
    f = company.financials
    unit = _unit(company.currency)
    shares = f"流通股數 {f.shares_m:,.0f} 百萬股"
    if company.currency == "USD":
        return (
            f"代號 {company.code} {company.name}（美股，產業別 {company.industry}，金額單位{unit}）\n"
            f"- {company.period_label}：營收 {_yi(f.revenue, unit)}、營業利益 {_yi(f.operating_income, unit)}、"
            f"稅率 {_pct(f.tax_rate)}\n"
            f"- 權益總計 {_yi(f.equity_total, unit)}（含非控制權益 {_yi(f.nci, unit)}）\n"
            f"- {_current_margin(f)}\n"
            f"- 官方有息負債（含租賃）{_yi(f.interest_debt, unit)}、現金及短期投資 {_yi(f.cash, unit)}"
            "（財報數字，不必估計）\n"
            f"- 股價 {company.price:,.2f}、{shares}"
        )
    price_date = company.price_date.isoformat() if company.price_date else "日期不明"
    period = company.period_label or f"累計 {f.quarter} 季（民國 {company.fiscal_year_roc} 年）"
    official = (
        f"- 官方有息負債（不含租賃）{_yi(f.interest_debt)}、現金及約當現金 {_yi(f.cash)}（財報數字，不必估計）\n"
        if f.interest_debt is not None
        else ""
    )
    return (
        f"代號 {company.code} {company.name}（產業別 {company.industry}）\n"
        f"- {period}：營收 {_yi(f.revenue)}、營業利益 {_yi(f.operating_income)}、稅率 {_pct(f.tax_rate)}\n"
        f"- 權益總計 {_yi(f.equity_total)}（含非控制權益 {_yi(f.nci)}）\n"
        f"- {_current_margin(f)}\n"
        f"{official}"
        f"- 股價 {company.price:,.2f}（{price_date}）、{shares}"
    )


def _judgment_prompt(card: StockCard, company: CompanyData) -> str:
    mention, numbers = card.mention, card.numbers
    unit = _unit(numbers.currency)
    lines = [
        f"公司：{company.code} {company.name}",
        f"主持人這集對它的看法：{_SENTIMENT[mention.sentiment]}",
    ]
    if mention.quote:
        lines.append(f"節目原文：{mention.quote}")
    lines += [
        "",
        f"程式算好的數字（單位{_unit(numbers.currency)}，比率為百分比）：",
        f"- ROIC {_pct(numbers.roic)}、資金成本 WACC {_pct(numbers.wacc)}、spread {_pct(numbers.spread)}",
        f"- NOPAT（年化）{_yi(numbers.nopat_annualized, unit)}、投入資本 {_yi(numbers.invested_capital, unit)}",
        f"- 市值 {_yi(numbers.market_cap, unit)}、企業價值 {_yi(numbers.enterprise_value, unit)}",
        f"- 本益比 {_ratio(numbers.pe_annualized)}、股價淨值比 {_ratio(numbers.pb)}",
        f"- 現價隱含的 NOPAT 是目前的 {_ratio(numbers.required_vs_current_x)} 倍",
    ]
    if numbers.roic_run_rate is not None and numbers.roic is not None:
        lines.append(
            f"- ROIC 兩種算法：四季合計 {_pct(numbers.roic)}、最新單季年化 {_pct(numbers.roic_run_rate)}"
            f"（最新單季年化 NOPAT {_yi(numbers.nopat_run_rate, unit)}，四季合計 {_yi(numbers.nopat_annualized, unit)}）"
        )
    if numbers.scenario_roic:
        names = {"trough": "谷底", "mid": "中位", "peak": "高點"}
        scenarios = "、".join(f"{names.get(k, k)} {v:.1%}" for k, v in numbers.scenario_roic.items())
        lines.append(f"- 景氣情境 ROIC：{scenarios}")
    if card.estimates and numbers.operating_margin is not None:
        margins = card.estimates.scenario_opm
        lines.append(
            f"- 目前營業利益率 {numbers.operating_margin:.1%}；Claude 估計的情境營業利益率：谷底 {margins.trough:.1%}、"
            f"中位 {margins.mid:.1%}、高點 {margins.peak:.1%}"
        )
        lines.append(f"- 目前營業利益率相對估計高點：{_against_peak(numbers.operating_margin, margins.peak)}")
        if numbers.peak_margin_raised:
            lines.append(
                f"- 高點情境 ROIC 已改取目前營業利益率 {numbers.operating_margin:.1%}（Claude 估計的高點低於現況），"
                "所以高點 ROIC 等於現況，並非另有高點"
            )
    if numbers.uses_estimates:
        lines.append(f"- 注意：以下數字用到估計值，不是官方資料：{'、'.join(numbers.estimated_fields)}")
    if numbers.incomplete:
        lines.append("- 注意：沒有有息負債與現金的估計，ROIC 只用權益計算，偏向高估")
    return "\n".join(lines)


_SENTIMENT = {"bullish": "看多", "bearish": "看空", "neutral": "沒有明確表態"}


def _current_margin(f: Financials) -> str:
    return f"最近四季營業利益率 {f.operating_income / f.revenue:.1%}（現況，不是景氣情境）" if f.revenue > 0 else "最近四季營收為零"


def _against_peak(margin: float, peak: float) -> str:
    """Where today's margin stands against the estimated peak margin, as a fact the judgment must go by."""
    if peak <= 0 or margin >= peak:
        return "已達或超過估計的高點"
    return "接近估計的高點" if margin / peak >= NEAR_PEAK_RATIO else "明顯低於估計的高點"


def _official_note(company: CompanyData) -> str | None:
    """Tells the reader the debt and cash are the filing's own figures, and that leases are not in them."""
    return NOTE_OFFICIAL_TW if company.financials.interest_debt is not None else None


def _unit(currency: str) -> str:
    return "億美元" if currency == "USD" else "億"


def _yi(value: float, unit: str = "億") -> str:
    return f"{value:,.0f} {unit}"


def _pct(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "無法計算"


def _ratio(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "無法計算"


def _clip(text: str | None) -> str | None:
    return text[:MAX_NOTE_CHARS] if text else text


def _add_note(existing: str | None, extra: str) -> str:
    return _clip(f"{existing}；{extra}" if existing else extra)
