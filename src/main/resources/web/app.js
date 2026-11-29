"use strict";

/* Single-page client for the stock podcast site.
   Everything that comes from the server (titles, Claude's text, the transcript) is put on the
   page as text nodes, never as HTML. */

const POLL_MS = 3000;

const STEPS = [
  { key: "download", label: "下載音檔" },
  { key: "transcribe", label: "轉成文字" },
  { key: "analyze", label: "整理重點" },
  { key: "stocks", label: "抓股票資料" },
  { key: "slides", label: "產生簡報" },
];
const STEP_STATE = { pending: "等待中", running: "進行中", done: "完成", failed: "失敗", skipped: "略過" };
const STEP_MARK = { done: "✓", failed: "✕", skipped: "–", pending: "", running: "" };
const FILTERS = [
  { value: "", label: "全部" },
  { value: "stock_analysis", label: "個股分析" },
  { value: "summary_only", label: "只有重點" },
];
const TABS = [
  { key: "summary", label: "重點" },
  { key: "stocks", label: "股票" },
  { key: "transcript", label: "逐字稿" },
];
const MODE_LABEL = { stock_analysis: "整理重點並分析個股", summary_only: "只整理重點", unknown: "尚未選擇" };
const MARKET = { tw_listed: "上市", tw_otc: "上櫃", us: "美股", other: "外國" };
const VIEW = { bullish: "看多", bearish: "看空", neutral: "沒有表態" };
const COMPANY_TYPE = {
  long_term_compounder: "長期複利",
  cyclical_value: "價值／景氣循環",
  value_trap: "價值陷阱",
};
const STATUS_TEXT = {
  pending: "計算中",
  context_only: "只有節目脈絡",
  ready: "",
  partial: "判斷文字產生失敗，只顯示數字",
  insufficient_data: "資料不足",
  needs_check: "待確認",
  unsupported: "ROIC 尚未支援",
};
const ATTENTION = new Set(["partial", "insufficient_data", "needs_check"]);

const state = {
  filter: "",
  episodes: [],
  selected: null,
  detail: null,
  tab: "summary",
  transcript: null,
  transcriptStatus: "idle", // idle | loading | ready | missing | error
  query: "",
  expanded: new Set(),
  pollTimer: null,
};
const drawn = { progress: null, head: null, tabs: null, panel: null };

const $ = (id) => document.getElementById(id);

/* ---------- small helpers ---------- */

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs || {})) {
    if (value == null || value === false) continue;
    if (name === "class") el.className = value;
    else if (name.startsWith("on")) el.addEventListener(name.slice(2), value);
    else el.setAttribute(name, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    el.append(child);
  }
  return el;
}

const isActive = (status) => status === "pending" || status === "running";
const isFiniteNumber = (v) => typeof v === "number" && Number.isFinite(v);
const nf = (v, digits = 0) =>
  isFiniteNumber(v) ? v.toLocaleString("zh-TW", { minimumFractionDigits: digits, maximumFractionDigits: digits }) : "—";
const pct = (v, digits = 1) => (isFiniteNumber(v) ? `${(v * 100).toFixed(digits)}%` : "—");
const signedPct = (v) => (isFiniteNumber(v) ? `${v > 0 ? "+" : ""}${(v * 100).toFixed(1)}%` : "—");
const yi = (v, unit = "億") => (isFiniteNumber(v) ? `${nf(v)} ${unit}` : "—");
const unitOf = (currency) => (currency === "USD" ? "億美元" : "億");
// Debt and cash are the filing's own figures (not Claude's guess) when the numbers do not mark them estimated.
const officialDebtAndCash = (n) => isFiniteNumber(n.interest_debt) && !n.estimated_fields.includes("invested_capital");
const ratio = (v) => (isFiniteNumber(v) ? `${nf(v, 1)} 倍` : "—");

function formatTime(seconds) {
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const mm = String(minutes).padStart(2, "0");
  const ss = String(secs).padStart(2, "0");
  return hours ? `${hours}:${mm}:${ss}` : `${mm}:${ss}`;
}

/* Redraw a region only when what it shows has changed, so polling does not disturb the page. */
function drawOnce(slot, signature, draw) {
  const text = JSON.stringify(signature);
  if (drawn[slot] === text) return;
  drawn[slot] = text;
  draw();
}

/* ---------- server access ---------- */

class ApiError extends Error {
  constructor(status, code, message, detail) {
    super(message);
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "content-type": "application/json" }, ...options });
  if (response.ok) return response.json();
  let detail = {};
  try {
    detail = (await response.json()).detail ?? {};
  } catch {
    // the body was not JSON
  }
  if (typeof detail === "string") detail = { message: detail };
  if (Array.isArray(detail)) detail = { code: "invalid_input", message: "輸入的內容格式不正確" };
  throw new ApiError(response.status, detail.code, detail.message || `伺服器回應 ${response.status}`, detail);
}

function errorText(error) {
  return error instanceof ApiError ? error.message : "連不上伺服器，請確認網站還在執行。";
}

function setMessage(text) {
  $("form-message").textContent = text || "";
}

/* ---------- history ---------- */

function renderFilter() {
  const box = $("history-filter");
  box.replaceChildren(
    ...FILTERS.map(({ value, label }) =>
      h("button", { type: "button", "aria-pressed": String(state.filter === value), onclick: () => setFilter(value) }, label),
    ),
  );
}

async function setFilter(value) {
  state.filter = value;
  renderFilter();
  await refreshHistory();
}

async function refreshHistory() {
  const query = state.filter ? `?channel_mode=${encodeURIComponent(state.filter)}` : "";
  try {
    state.episodes = await api(`/api/episodes${query}`);
  } catch (error) {
    setMessage(errorText(error));
    return;
  }
  renderHistory();
}

function statusBadge(status) {
  if (isActive(status)) return h("span", { class: "badge" }, h("span", { class: "spinner", "aria-hidden": "true" }), "處理中");
  if (status === "failed") return h("span", { class: "badge failed" }, "失敗，點開可重試");
  return null;
}

function renderHistory() {
  const list = $("history-list");
  if (!state.episodes.length) {
    list.replaceChildren(
      h("li", { class: "history-empty" }, state.filter ? "這個分類還沒有集數。" : "還沒有分析過的集數。"),
    );
    return;
  }
  list.replaceChildren(
    ...state.episodes.map((episode) =>
      h(
        "li",
        {},
        h(
          "button",
          {
            class: "history-item",
            type: "button",
            "aria-current": episode.video_id === state.selected ? "true" : null,
            onclick: () => selectEpisode(episode.video_id),
          },
          h("span", { class: "history-title" }, episode.title),
          h("span", { class: "history-sub" }, episode.headline || "還沒有重點"),
          h("span", { class: "history-sub" }, [episode.upload_date, episode.channel].filter(Boolean).join("　")),
          statusBadge(episode.job_status),
        ),
      ),
    ),
  );
}

/* ---------- selecting and polling ---------- */

async function selectEpisode(id, historyMode = "push") {
  clearTimeout(state.pollTimer);
  state.selected = id;
  state.detail = null;
  state.tab = "summary";
  state.transcript = null;
  state.transcriptStatus = "idle";
  state.query = "";
  state.expanded = new Set();
  const hash = `#/${encodeURIComponent(id)}`;
  if (historyMode === "push") history.pushState(null, "", hash);
  else if (historyMode === "replace") history.replaceState(null, "", hash);
  renderHistory();
  renderEpisode();
  await loadDetail();
  armPolling();
}

function clearSelection() {
  clearTimeout(state.pollTimer);
  state.selected = null;
  state.detail = null;
  renderHistory();
  renderEpisode();
}

async function loadDetail() {
  const id = state.selected;
  if (!id) return;
  let detail;
  try {
    detail = await api(`/api/episodes/${encodeURIComponent(id)}`);
  } catch (error) {
    if (state.selected !== id) return;
    if (error.status === 404) {
      clearSelection();
      history.replaceState(null, "", location.pathname);
    }
    setMessage(errorText(error));
    return;
  }
  if (state.selected !== id) return; // the user opened another episode meanwhile
  state.detail = detail;
  renderEpisode();
  if (state.tab === "transcript") loadTranscript(true);
}

function needsPolling() {
  return isActive(state.detail?.job?.status) || state.episodes.some((episode) => isActive(episode.job_status));
}

function armPolling() {
  clearTimeout(state.pollTimer);
  state.pollTimer = needsPolling() ? setTimeout(poll, POLL_MS) : null;
}

async function poll() {
  await Promise.all([refreshHistory(), loadDetail()]);
  armPolling();
}

async function retry(jobId) {
  try {
    await api(`/api/jobs/${jobId}/retry`, { method: "POST" });
    setMessage("");
  } catch (error) {
    setMessage(errorText(error));
  }
  await Promise.all([refreshHistory(), loadDetail()]);
  armPolling();
}

/* ---------- submit form ---------- */

function setBusy(busy) {
  const button = $("submit-button");
  button.disabled = busy;
  button.textContent = busy ? "送出中…" : "開始分析";
}

async function submitForm(event) {
  event.preventDefault();
  const input = $("url-input");
  const select = $("mode-select");
  const url = input.value.trim();
  select.removeAttribute("aria-invalid");
  if (!url) {
    setMessage("請先貼上 YouTube 影片連結。");
    input.focus();
    return;
  }
  setMessage("");
  setBusy(true);
  try {
    const body = { url };
    if (select.value) body.channel_mode = select.value;
    const result = await api("/api/episodes", { method: "POST", body: JSON.stringify(body) });
    input.value = "";
    await refreshHistory();
    await selectEpisode(result.video_id);
  } catch (error) {
    showSubmitError(error, select);
  } finally {
    setBusy(false);
  }
}

function showSubmitError(error, select) {
  if (error.code === "channel_mode_required") {
    setMessage("這個頻道認不出來，請先在右邊選好整理方式，再按「開始分析」。");
    select.setAttribute("aria-invalid", "true");
    select.focus();
  } else if (error.code === "video_unavailable") {
    setMessage(`無法使用這部影片：${error.message}`);
  } else {
    setMessage(errorText(error));
  }
}

/* ---------- episode ---------- */

function renderEpisode() {
  const detail = state.detail;
  $("empty").hidden = Boolean(state.selected);
  $("episode").hidden = !detail;
  $("progress").hidden = !detail?.job;
  if (!detail) {
    for (const slot of Object.keys(drawn)) drawn[slot] = null;
    return;
  }
  drawOnce("progress", detail.job, renderProgress);
  drawOnce("head", [detail.title, detail.channel, detail.upload_date, detail.headline, detail.url, detail.channel_mode], renderHead);
  drawOnce("tabs", [state.tab, detail.cards.length], renderTabs);
  renderPanel();
}

function renderProgress() {
  const job = state.detail.job;
  const box = $("progress");
  const steps = h(
    "ol",
    { class: "steps" },
    STEPS.map(({ key, label }) => {
      const step = job.steps[key] || { state: "pending" };
      return h(
        "li",
        { class: `step ${step.state}` },
        h("span", { class: "step-mark", "aria-hidden": "true" }, STEP_MARK[step.state]),
        h("span", { class: "step-label" }, label),
        h("span", { class: "step-state" }, STEP_STATE[step.state]),
      );
    }),
  );
  box.replaceChildren(steps);
  const failed = STEPS.find(({ key }) => job.steps[key]?.state === "failed");
  if (failed) {
    box.append(
      h(
        "div",
        { class: "step-error" },
        h("p", {}, `「${failed.label}」失敗：${job.steps[failed.key].error || "原因不明"}`),
        h("button", { type: "button", onclick: () => retry(job.id) }, "重試"),
      ),
    );
  }
}

function renderHead() {
  const d = state.detail;
  const meta = [d.channel, d.upload_date, MODE_LABEL[d.channel_mode]].filter(Boolean);
  const link = /^https:\/\//.test(d.url)
    ? h("a", { href: d.url, target: "_blank", rel: "noopener noreferrer" }, "在 YouTube 開啟")
    : null;
  $("episode-head").replaceChildren(
    h("p", { class: "episode-title" }, d.title),
    h("h2", { class: "episode-headline" }, d.headline || "還沒有整理出重點"),
    h("div", { class: "episode-meta" }, meta.map((text) => h("span", {}, text)), link),
  );
}

function renderTabs() {
  const count = state.detail.cards.length;
  const tablist = $("tabs");
  tablist.replaceChildren(
    ...TABS.map(({ key, label }) =>
      h(
        "button",
        {
          class: "tab",
          type: "button",
          role: "tab",
          id: `tab-${key}`,
          "aria-selected": String(state.tab === key),
          tabindex: state.tab === key ? "0" : "-1",
          onclick: () => setTab(key),
        },
        key === "stocks" && count ? `${label}（${count}）` : label,
      ),
    ),
  );
}

$("tabs").addEventListener("keydown", (event) => {
  const keys = TABS.map((tab) => tab.key);
  const at = keys.indexOf(state.tab);
  const next = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: keys.length - 1 }[event.key];
  if (next === undefined) return;
  event.preventDefault();
  setTab(keys[(next + keys.length) % keys.length]);
  $(`tab-${state.tab}`).focus();
});

function setTab(key) {
  if (state.tab === key) return;
  state.tab = key;
  drawn.tabs = null;
  drawn.panel = null;
  renderEpisode();
  if (key === "transcript") loadTranscript(false);
}

function renderPanel() {
  const d = state.detail;
  const panel = $("panel");
  panel.setAttribute("aria-labelledby", `tab-${state.tab}`);
  const jobStatus = d.job?.status;
  if (state.tab === "summary") {
    drawOnce("panel", ["summary", d.analysis, jobStatus], () => panel.replaceChildren(summaryView(d)));
  } else if (state.tab === "stocks") {
    drawOnce("panel", ["stocks", d.cards, d.channel_mode, d.analysis?.mentioned_stocks, d.job?.steps?.stocks], () =>
      panel.replaceChildren(stocksView(d)),
    );
  } else {
    drawOnce("panel", ["transcript", state.transcriptStatus, state.transcript?.segments.length, d.cards.map((c) => c.mention.name), jobStatus], () =>
      panel.replaceChildren(transcriptView(d)),
    );
  }
}

/* ---------- 重點 ---------- */

function summaryView(d) {
  const a = d.analysis;
  if (!a) {
    const text = isActive(d.job?.status)
      ? "還在整理重點，完成後會自動出現在這裡。"
      : d.job?.status === "failed"
        ? "重點還沒有產生。原因在上方的進度區，修正後可以按「重試」。"
        : "這一集還沒有重點。";
    return h("p", { class: "note" }, text);
  }
  const views = (title, items) =>
    h("section", {}, h("h3", {}, title), h("dl", { class: "views" }, items.map((item) => [h("dt", {}, item.title), h("dd", {}, item.detail)])));
  return h(
    "div",
    { class: "reading" },
    h("section", {}, h("h3", {}, "本集重點"), h("ul", { class: "summary" }, a.summary.map((text) => h("li", {}, text)))),
    h(
      "section",
      {},
      h("h3", {}, "市場現況"),
      h("p", { class: "lead" }, a.market_overview.headline),
      h("ul", { class: "points" }, a.market_overview.points.map((text) => h("li", {}, text))),
    ),
    views("總經觀點", a.macro_views),
    views("產業趨勢", a.industry_trends),
    h("section", {}, h("h3", {}, "風險提醒"), h("ul", { class: "risks" }, a.risks.map((text) => h("li", {}, text)))),
  );
}

/* ---------- 股票 ---------- */

function stocksView(d) {
  if (d.channel_mode !== "stock_analysis") {
    const names = d.analysis?.mentioned_stocks ?? [];
    return h(
      "div",
      {},
      h("p", { class: "note" }, names.length ? "這個頻道只整理重點，不分析個股。節目提到：" : "這個頻道只整理重點，不分析個股。"),
      names.length ? h("ul", { class: "mentioned" }, names.map((stock) => h("li", {}, stock.name))) : null,
    );
  }
  if (!d.cards.length) {
    const stocksStep = d.job?.steps?.stocks?.state;
    const text = isActive(d.job?.status) && stocksStep !== "done"
      ? "還在整理這集提到的股票，完成後會自動出現在這裡。"
      : d.analysis
        ? "這一集沒有明確討論個別股票。"
        : "還沒有股票資料。";
    return h("p", { class: "note" }, text);
  }
  return h("div", {}, d.cards.map((card, index) => stockRow(card, index)));
}

function stockRow(card, index) {
  const mention = card.mention;
  const numbers = card.numbers;
  const open = state.expanded.has(index);
  const bodyId = `card-${index}-body`;
  const head = h(
    "button",
    { class: "stock-head", type: "button", "aria-expanded": String(open), "aria-controls": bodyId, onclick: () => toggleCard(index) },
    h(
      "span",
      {},
      h("span", { class: "stock-name" }, mention.name),
      mention.ticker ? h("span", { class: "stock-ticker" }, mention.ticker) : null,
      mention.market ? h("span", { class: "tag" }, MARKET[mention.market]) : null,
      numbers ? h("span", { class: "stock-price" }, `股價 ${nf(numbers.price, 2)}`) : null,
    ),
    h("span", { class: `view-${mention.sentiment}` }, VIEW[mention.sentiment]),
    summaryCells(card),
    h("span", { class: "chevron", "aria-hidden": "true" }),
  );
  return h(
    "article",
    { class: `stock ${mention.sentiment}`, id: `card-${index}` },
    head,
    h("div", { class: "stock-body", id: bodyId, hidden: !open }, stockDetail(card)),
  );
}

function summaryCells(card) {
  const numbers = card.numbers;
  if (!numbers) {
    const attention = ATTENTION.has(card.status);
    return h("span", { class: `stock-status${attention ? " attention" : ""}` }, STATUS_TEXT[card.status]);
  }
  const estimated = new Set(numbers.estimated_fields);
  // The row needs a short label; the full explanation is in the card's note.
  const type = card.judgment
    ? COMPANY_TYPE[card.judgment.company_type]
    : card.status === "partial"
      ? "判斷失敗"
      : STATUS_TEXT[card.status] || "";
  return [
    h(
      "span",
      { class: "spread" },
      gauge(numbers, false),
      h("span", { class: `spread-value${estimated.has("spread") ? " estimated" : ""}` }, signedPct(numbers.spread)),
    ),
    h("span", { class: card.status === "partial" ? "stock-type attention" : "stock-type" }, type),
  ];
}

/* The bar is ROIC, the black line is the cost of capital, the triangles are the trough, mid and peak cases. */
function gauge(numbers, large) {
  const scenarios = Object.entries(numbers.scenario_roic || {});
  const values = [numbers.roic, numbers.wacc, ...scenarios.map(([, v]) => v)].filter(isFiniteNumber);
  const top = Math.max(0.1, ...values) * 1.15;
  const at = (v) => `${Math.max(0, Math.min(100, (v / top) * 100))}%`;
  const label = `ROIC ${pct(numbers.roic)}，資金成本 ${pct(numbers.wacc)}`;
  return h(
    "span",
    { class: `gauge${large ? " gauge-large" : ""}`, role: "img", "aria-label": label },
    isFiniteNumber(numbers.roic) && numbers.roic > 0 ? h("span", { class: "gauge-fill", style: `width:${at(numbers.roic)}` }) : null,
    h("span", { class: "gauge-wacc", style: `left:${at(numbers.wacc)}` }),
    large ? scenarios.map(([name, v]) => h("span", { class: "gauge-scenario", style: `left:${at(v)}`, title: `${SCENARIO[name] || name} ${pct(v)}` })) : null,
  );
}

const SCENARIO = { trough: "谷底", mid: "中位", peak: "高點" };

function metric(label, value, { estimated = false, unavailable = false } = {}) {
  const text = h("span", { class: estimated ? "estimated" : unavailable ? "unavailable" : "" }, value);
  return h("div", { class: "metric" }, h("dt", {}, label), h("dd", {}, text, estimated ? h("span", { class: "est-tag" }, "估") : null));
}

function stockDetail(card) {
  const { mention, numbers, estimates, judgment } = card;
  const parts = [];
  if (mention.quote) parts.push(h("p", { class: "quote" }, `「${mention.quote}」`));
  if (card.note) parts.push(h("p", { class: "card-note" }, card.note));
  if (numbers) parts.push(numbersView(numbers));
  if (estimates) parts.push(estimatesView(estimates, numbers && officialDebtAndCash(numbers), unitOf(numbers?.currency)));
  if (judgment) parts.push(judgmentView(judgment));
  if (!numbers && !card.note) parts.push(h("p", { class: "card-note" }, STATUS_TEXT[card.status] || "還沒有資料。"));
  return h("div", { class: "detail" }, parts);
}

function numbersView(n) {
  const est = new Set(n.estimated_fields);
  const unit = unitOf(n.currency);
  const money = (v) => yi(v, unit);
  const both = isFiniteNumber(n.roic_run_rate); // the latest quarter is known: show it beside the year's total
  const scenarios = Object.entries(n.scenario_roic || {});
  return [
    h("h4", {}, "數字"),
    gauge(n, true),
    h(
      "p",
      { class: "gauge-legend" },
      h("span", {}, `長條：ROIC ${pct(n.roic)}`),
      h("span", {}, `黑線：資金成本 ${pct(n.wacc)}`),
      scenarios.length ? h("span", {}, `三角：${scenarios.map(([k, v]) => `${SCENARIO[k] || k} ${pct(v)}`).join("、")}`) : null,
    ),
    h(
      "dl",
      { class: "metrics" },
      metric(both ? "ROIC（四季合計）" : "ROIC", pct(n.roic), { estimated: est.has("roic") }),
      both ? metric("ROIC（最新單季年化）", pct(n.roic_run_rate), { estimated: est.has("roic_run_rate") }) : null,
      metric("資金成本 WACC", pct(n.wacc), { estimated: est.has("wacc") }),
      metric("與資金成本的差", signedPct(n.spread), { estimated: est.has("spread") }),
      metric(both ? "稅後營業利益（四季合計）" : "年化稅後營業利益", money(n.nopat_annualized)),
      both ? metric("稅後營業利益（最新單季年化）", money(n.nopat_run_rate)) : null,
      metric("投入資本", money(n.invested_capital), { estimated: est.has("invested_capital") }),
      metric("市值", money(n.market_cap)),
      metric("企業價值", money(n.enterprise_value), { estimated: est.has("enterprise_value") }),
      metric("EPS（年化）", nf(n.eps_annualized, 2)),
      metric("本益比（年化）", ratio(n.pe_annualized)),
      metric("股價淨值比", ratio(n.pb)),
      metric("現價隱含的獲利是目前的", ratio(n.required_vs_current_x), { estimated: est.has("required_vs_current_x") }),
      officialDebtAndCash(n) ? metric(n.currency === "USD" ? "官方有息負債（含租賃）" : "官方有息負債（不含租賃）", money(n.interest_debt)) : null,
      officialDebtAndCash(n) ? metric("官方現金", money(n.cash)) : null,
      metric("現金流", "資料不足", { unavailable: true }),
    ),
    n.peak_margin_raised
      ? h("p", { class: "caveat" }, `高點情境取目前營業利益率 ${pct(n.operating_margin)}（Claude 估計的高點低於現況）`)
      : null,
    n.incomplete ? h("p", { class: "caveat" }, "沒有取得有息負債與現金的估計，ROIC 只用權益計算，可能偏高。") : null,
  ];
}

function estimatesView(e, official, unit) {
  return [
    h("h4", {}, official ? "估計值（比率由 Claude 估計）" : "估計值（官方財報沒有，由 Claude 估計）"),
    h(
      "dl",
      { class: "metrics" },
      official ? null : metric("有息負債", yi(e.interest_debt, unit), { estimated: true }),
      official ? null : metric("現金", yi(e.cash, unit), { estimated: true }),
      metric("資金成本 WACC", pct(e.wacc), { estimated: true }),
      metric("營業利益率：谷底", pct(e.scenario_opm.trough), { estimated: true }),
      metric("營業利益率：中位", pct(e.scenario_opm.mid), { estimated: true }),
      metric("營業利益率：高點", pct(e.scenario_opm.peak), { estimated: true }),
    ),
  ];
}

function judgmentView(j) {
  return h(
    "div",
    { class: "judgment" },
    h("h4", {}, "賺錢能力（Economics）"),
    h("p", {}, j.economics),
    h("h4", {}, "能撐多久（Duration）"),
    h("p", {}, j.duration),
    h("h4", {}, "價值流向（Governance）"),
    h("p", {}, j.governance),
    h("h4", {}, `公司型態：${COMPANY_TYPE[j.company_type]}`),
    h("p", {}, j.company_type_note),
    j.blind_spots.length ? [h("h4", {}, "盲點檢查"), h("ul", { class: "points" }, j.blind_spots.map((text) => h("li", {}, text)))] : null,
  );
}

function toggleCard(index) {
  const open = !state.expanded.has(index);
  if (open) state.expanded.add(index);
  else state.expanded.delete(index);
  const row = $(`card-${index}`);
  row.querySelector(".stock-head").setAttribute("aria-expanded", String(open));
  row.querySelector(".stock-body").hidden = !open;
}

function jumpToCard(index) {
  state.expanded.add(index);
  state.tab = "stocks";
  drawn.tabs = null;
  drawn.panel = null;
  renderEpisode();
  const row = $(`card-${index}`);
  if (!row) return;
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  row.scrollIntoView({ block: "center", behavior: calm ? "auto" : "smooth" });
  row.querySelector(".stock-head").focus({ preventScroll: true });
}

/* ---------- 逐字稿 ---------- */

async function loadTranscript(automatic) {
  if (state.transcriptStatus === "ready" || state.transcriptStatus === "loading") return;
  const transcribed = state.detail?.job?.steps?.transcribe?.state === "done";
  // After a miss, look again only once the transcribe step has finished.
  if (automatic && state.transcriptStatus !== "idle" && !transcribed) return;
  const id = state.selected;
  if (!automatic || state.transcriptStatus === "idle") {
    state.transcriptStatus = "loading";
    drawn.panel = null;
    renderPanel();
  }
  try {
    state.transcript = await api(`/api/episodes/${encodeURIComponent(id)}/transcript`);
    if (state.selected !== id) return;
    state.transcriptStatus = "ready";
  } catch (error) {
    if (state.selected !== id) return;
    state.transcriptStatus = error.status === 404 ? "missing" : "error";
  }
  drawn.panel = null;
  renderPanel();
}

function transcriptView(d) {
  if (state.transcriptStatus === "loading" || state.transcriptStatus === "idle") {
    return h("p", { class: "note" }, "載入逐字稿…");
  }
  if (state.transcriptStatus !== "ready") {
    const text = isActive(d.job?.status) ? "逐字稿還在處理，完成後會自動出現在這裡。" : "逐字稿還沒有產生。";
    return h("p", { class: "note" }, state.transcriptStatus === "error" ? "讀取逐字稿失敗，請重新整理頁面。" : text);
  }
  const lines = h("div", {});
  const count = h("span", { class: "transcript-count", "aria-live": "polite" });
  let timer = null;
  const input = h("input", {
    type: "search",
    placeholder: "搜尋逐字稿",
    "aria-label": "搜尋逐字稿",
    value: state.query,
    oninput: (event) => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        state.query = event.target.value;
        fillLines(lines, count);
      }, 120);
    },
  });
  fillLines(lines, count);
  return h("div", {}, h("div", { class: "transcript-tools" }, input, count), lines);
}

function fillLines(box, count) {
  const query = state.query.trim();
  const needle = query.toLowerCase();
  const segments = state.transcript.segments;
  const targets = stockTargets();
  const fragment = document.createDocumentFragment();
  let shown = 0;
  for (const segment of segments) {
    if (needle && !segment.text.toLowerCase().includes(needle)) continue;
    shown += 1;
    fragment.append(h("p", { class: "line" }, h("time", {}, formatTime(segment.start)), h("span", {}, highlight(segment.text, targets, needle))));
  }
  box.replaceChildren(fragment);
  if (!shown) box.append(h("p", { class: "note" }, "沒有符合的內容。"));
  count.textContent = query ? `找到 ${shown} 段` : `共 ${segments.length} 段`;
}

/* Stock names to mark in the transcript, with the card each one opens (summary-only episodes have none). */
function stockTargets() {
  const d = state.detail;
  const targets = new Map();
  d.cards.forEach((card, index) => {
    if (!targets.has(card.mention.name)) targets.set(card.mention.name, { index, sentiment: card.mention.sentiment });
  });
  if (!targets.size) {
    for (const stock of d.analysis?.mentioned_stocks ?? []) {
      if (!targets.has(stock.name)) targets.set(stock.name, { index: null, sentiment: stock.sentiment });
    }
  }
  return targets;
}

function highlight(text, targets, needle) {
  const ranges = [];
  for (const [name, target] of targets) {
    for (let at = text.indexOf(name); at !== -1; at = text.indexOf(name, at + name.length)) {
      ranges.push({ start: at, end: at + name.length, target });
    }
  }
  if (needle) {
    const lower = text.toLowerCase();
    for (let at = lower.indexOf(needle); at !== -1; at = lower.indexOf(needle, at + needle.length)) {
      ranges.push({ start: at, end: at + needle.length, target: null });
    }
  }
  // At the same position the longer stock name wins; a range that overlaps an earlier one is dropped.
  ranges.sort((a, b) => a.start - b.start || b.end - a.end || Number(Boolean(b.target)) - Number(Boolean(a.target)));
  const nodes = [];
  let cursor = 0;
  for (const range of ranges) {
    if (range.start < cursor) continue;
    if (range.start > cursor) nodes.push(text.slice(cursor, range.start));
    const piece = text.slice(range.start, range.end);
    nodes.push(range.target ? mention(piece, range.target) : h("mark", {}, piece));
    cursor = range.end;
  }
  if (cursor < text.length) nodes.push(text.slice(cursor));
  return nodes;
}

function mention(text, target) {
  const kind = `mention ${target.sentiment}`;
  if (target.index === null) return h("span", { class: kind }, text);
  return h("button", { class: kind, type: "button", title: "看這檔股票的資料", onclick: () => jumpToCard(target.index) }, text);
}

/* ---------- start ---------- */

function idFromHash() {
  const match = location.hash.match(/^#\/(.+)$/);
  return match ? decodeURIComponent(match[1]) : null;
}

window.addEventListener("popstate", () => {
  const id = idFromHash();
  if (id) selectEpisode(id, "none");
  else clearSelection();
});

async function init() {
  renderFilter();
  $("submit-form").addEventListener("submit", submitForm);
  $("mode-select").addEventListener("change", (event) => event.target.removeAttribute("aria-invalid"));
  await refreshHistory();
  const id = idFromHash() || state.episodes[0]?.video_id;
  if (id) await selectEpisode(id, "replace");
  armPolling();
}

init();
