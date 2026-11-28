# 股票卡片（上市台股）實作計畫

日期：2026-11-28
依據：`2026-11-28-stock-cards-design.md`
慣例：測試放 `src/test/unit/`，程式放 `src/main/python/`（`conftest.py` 已把它加入 import 路徑）；每個任務完成就 commit 並 `git push origin main`。

## 相依關係

```
T1 驗證資料來源 ──┬─> T3 twse provider ──┐
T2 資料模型 ──────┼─> T4 roic.py ────────┼─> T6 卡片建構 ─> T7 流程編排 ─> T8 API ─> T9 網頁 ─> T10 整合驗證
                  └─> T5 儲存層 ─────────┘
```

T3、T4、T5 彼此獨立，T2 完成後可平行進行。

## 已完成的前置

- `fastapi`、`uvicorn` 已裝進 `.venv`，已加入 `requirements.txt`；另外加了測試用的 `httpx`。
- 可直接沿用：`YoutubeService`、`Transcriber`（有快取）、`Analyzer`、`Settings`、`AnalysisResult`。

## T1：驗證資料來源（先做，結果會改變 T3 的範圍）

設計文件列了兩項待驗證，另外還有一項實作細節要確認。用實際呼叫確認，不憑印象。

1. 證交所 OpenAPI 的財報資料集有沒有「公司簡稱」欄位；沒有的話，口語名稱（例如「台積電」）如何對到「台灣積體電路製造股份有限公司」。
2. 有沒有可用的公開現金流來源（營業現金流、資本支出）；沒有就在卡片標「資料不足」，並從設計中的卡片欄位拿掉相關判斷。
3. 證交所單日請求的限流行為，決定重試間隔。

產出：把結論寫進設計文件第 9 節的待辦（勾掉並補註），並存幾份真實回應當 T3 的測試資料（放 `src/test/fixtures/twse/`，只留必要欄位與少數公司）。

驗收：三項各有明確結論；fixture 檔案已存。

## T2：資料模型

新增 `models/stock_card_data.py`，用 pydantic，風格同 `analysis_data.py`。

- `CardStatus`：`context_only`（只有脈絡）、`pending`、`ready`、`insufficient_data`、`needs_check`（代號對不上）、`unsupported`（上櫃與美股）。
- `Estimates`：有息負債、現金、WACC、三種情境營業利益率；每個欄位帶 `estimated=True` 標記。以此模型當 Claude 的結構化輸出格式。
- `CardNumbers`：價格、PE、ROIC、spread、EPS、現價隱含 NOPAT 等，程式算出；記錄哪些欄位用到估計值。
- `Judgment`：Economics、Duration、Governance、公司型態、盲點檢查；長度限制比照 `AnalysisResult`。
- `StockCard`：組合以上，加上來源股票的脈絡（`MentionedStock`）。

測試：欄位驗證、長度限制、「用到估計值就必須有標記」的規則。

## T3：`providers/twse.py`（只負責抓資料）

- 抓損益表與資產負債表（全市場一次，當天快取到 `output/temp/`），金額由仟元換算成億元。
- 抓最新收盤價，只取近一到兩個月。
- 名稱對代號的對照表，依 T1 的結論實作；對不上回傳空值，不猜。
- 網路層做成可注入的函式（比照 `YoutubeService` 的 `runner`），測試時不打真實 API。
- 失敗時重試並拋出自訂的 `TwseError`。

測試：用 T1 存下的 fixture 驗證單位換算、名稱對照、對不上的情況、重試與最終失敗。

## T4：`core/roic.py`（公式只放一份）

純計算，不碰網路。輸入：財報數字、價格、`Estimates`；輸出 `CardNumbers`。

- NOPAT（累計年化）、投入資本、ROIC、spread、PE、EV/NOPAT、現價隱含的 NOPAT。
- 三種情境 ROIC。
- 沒有估計值時的行為：依設計用「權益 + 0 負債」並標不完整。

公式依 `tw-stock-roic-analysis` skill 的 `tw_data.py` 逐項對照，用同一組輸入驗證輸出相同。skill 本身不動，也不從專案 import 它。

測試：固定財報數字、有無估計值、稅率缺值的預設、投入資本為零或負值。

## T5：儲存層 `services/storage.py`

SQLite，三張表：集數、任務（含各步驟狀態）、股票卡片。逐字稿與分析結果的 JSON 仍放 `output/`，資料庫只存路徑與索引資訊。

測試：用暫存資料庫驗證寫入、讀取、更新卡片狀態、依日期排序的歷史清單。

## T6：卡片建構 `core/stock_cards.py`

- 一集一次呼叫 Claude，批次估計所有上市股票的缺口欄位（比每檔一次便宜）。
- 程式用 T3 與 T4 算數字。
- 每檔一次呼叫 Claude，依算好的數字寫判斷。
- 重試與格式驗證的邏輯目前寫在 `Analyzer` 裡。為避免複製貼上，先把它抽成共用的結構化請求函式，`Analyzer` 與卡片建構都使用，並用 `Analyzer` 既有測試當保護網。
- 套用設計第 7 節的錯誤處理：資料不足、待確認、格式不符重試一次、非上市股票只出脈絡。

測試：假的 Claude 客戶端與假的 provider，涵蓋每種卡片狀態與「估計」標記。

## T7：流程編排 `services/learning_service.py`

串起下載、轉錄、分析、卡片，五步進度寫進儲存層。

- 背景執行，不卡住 API。
- 每步失敗時保留已完成的結果，並可從失敗的步驟重試。
- 頻道模式為 `STOCK_ANALYSIS` 才跑卡片；`SUMMARY_ONLY` 跳過；`UNKNOWN` 由請求帶入使用者選擇。

測試：全部假元件跑完整流程，驗證步驟順序、失敗重試、模式分流。

## T8：API `api/main.py`、`api/routes.py`

- 啟動時檢查 `ANTHROPIC_API_KEY`，沒設定直接提示。
- `POST /api/episodes`：送出連結與頻道選擇，回傳任務編號。
- `GET /api/episodes`：歷史清單，可依頻道篩選。
- `GET /api/episodes/{id}`：重點、逐字稿、卡片與目前進度（網頁輪詢用）。
- 提供前端靜態檔案。

測試：用 FastAPI 測試用戶端，注入假的編排服務，驗證各端點與錯誤回應。

## T9：網頁 `src/main/resources/web/`

單頁，不用建置工具：頂部輸入區與五步進度、分頁籤（重點、股票、逐字稿）、左側歷史清單。股票卡片先顯示摘要，點開才展開；卡片先出脈絡，數字與判斷算完後在輪詢時補上；估計值明顯標示「估計」。

驗證：以瀏覽器實際操作，確認輪詢更新、卡片展開、錯誤狀態顯示。

## T10：整合驗證

- 用假元件跑整合測試，檢查從送出到卡片完成的資料流。
- 用現有音檔 `output/audio/s2maZNnHEvg.m4a` 手動跑一次真實流程，確認逐字稿、分析、卡片都能在網頁看到。
- 跑完整個 `pytest`，確認先前 82 個測試仍全數通過。

## 風險與決定點

- **Claude 費用**：一集約一次批次估計加每檔一次判斷。先用單集實測用量再決定是否要限制單集股票數量。
- **轉錄時間**：`medium` 模型在 CPU 上轉一整集會很久，這是已知限制。網頁只顯示進度，不處理加速。
- **估計值品質**：估計值可能不準，這是設計已接受的取捨，卡片明確標示即可。
- **範圍**：上櫃、美股、PPT 不在這份計畫內。
