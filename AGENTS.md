# AGENTS.md — financial-sentiment-market-analysis

## 開發目的與合作方式
- 本專案為 fiisual Data Scientist Intern 第二輪面試研究，以金融新聞三分類及市場表現分析為目標。
- 採用完整實作模式：AI 負責大部分程式撰寫、執行、測試、除錯及文件維護；使用者主要練習架構分析、研究設計、結果解讀及 code review。
- 每個 Session 聚焦一個開發階段。開始前閱讀本文件、README.md、experiment_log.md、TODO.md，以及相關原始碼與題目 PDF。
- 開始實作前簡述資料流、模組責任、設計取捨與驗收標準；例行可逆決策由 AI 執行，重大研究方向變更先討論。
- 程式碼使用清楚的英文命名、適量繁體中文註解；重要函式描述輸入、輸出、用途、假設及特殊情況。解釋「為什麼」而非逐行翻譯語法。
- 優先完整可執行的實作，不只提供片段或操作指令。Notebook 必須實際執行並儲存輸出；若環境限制則說明未完成部分，不捏造結果。
- 不自行更改原始資料、刪除歷史實驗或提交/推送 Git；每個完成版本提供英文 Conventional Commit 建議及摘要。

## 研究與工程規範
- 原始資料在 data/raw/，唯讀使用；清理與切分輸出至 data/processed/。
- 先 EDA 再確定清理及切分策略。保留金融數字、否定詞與語意；檢查重複及標籤衝突，防止跨切分洩漏。
- A/B/C 共用固定 train/validation/test；暫定 70/15/15、seed 42，切分後驗證類別比例與文字群組不重疊。
- TF-IDF、超參數及任何資料驅動轉換只用適當訓練資料；validation 選模，test 不參與調參。
- Macro-F1 為主指標，另報 accuracy、各類 precision/recall/F1、confusion matrix、錯誤案例及成本。
- D 是現成 FinBERT，不重新訓練；Kaggle 可能與其訓練資料重疊，不作公平排名依據。外部共同標註集比較 A/B/C/D。
- 採 Python、scikit-learn、PyTorch、Hugging Face；A 優先 CPU，C 採Colab GPU。前端 HTML/CSS/JavaScript，後端 FastAPI，支援本機 demo。
- 將可重用邏輯放 src/，notebooks/ 用於分析與展示；避免硬編碼絕對路徑、密鑰與未驗證套件版本。
- 市場研究必須區分新聞發布時點與後續報酬，避免 look-ahead bias；相關性不等於因果或保證預測能力。

## 每次版本交付
1. 檢查與執行相關測試，記錄指令、結果、限制與產物。
2. 自動檢查並同步四份 Markdown：AGENTS.md（規範）、README.md（現況及操作）、experiment_log.md（追加實驗紀錄）、TODO.md（完成與下一步）。AGENTS.md 規範沒有變化時不作無意義修改。
3. 最終說明已完成內容、架構與關鍵程式碼、驗證結果、待解決問題及下一步。
4. 提供建議 Git commit message（例如 feat(data): add reproducible preprocessing pipeline），後續由使用者親自執行 git add、commit、push；AI 僅提供相應指令，不自行執行，除非使用者另行明確要求。

專案版本控制採 main 分支；資料、面試 PDF、模型權重及憑證不得提交。

## Phase 1 decisions (2026-12-06)
- Use native Windows and PowerShell with a project `.venv` for local development; WSL is not required. Colab GPU remains the option for Model C/E.
- Minimal cleaning: normalize whitespace only in model input; preserve case, punctuation, numbers and negation. Group by NFC, whitespace and casefold for duplicate detection. Keep earliest same-label duplicate; exclude every row of conflicting groups.
- Fixed stratified 70/15/15 split, seed 42; retain row IDs and manifest.

## Phase 2 decisions (2026-12-06)
- Hybrid modular architecture: src/data, src/model_a, src/evaluation, src/utils. Use module entry points; no premature model packages.
- Train-only fitting including TF-IDF; select by validation macro-F1 and retain the fitted train-only model. Do not tune based on test. Keep per-row predictions in ignored private directories; publish aggregate outputs only.
- Model A lexical tokenization casefolds while preserving numbers, punctuation and negation. Fixed 12-candidate grid; ties choose first candidate in fixed enumeration.

## Phase 3 decisions (2026-12-06)
- Model B: frozen all-MiniLM-L6-v2, model-defined masked mean pooling, L2 normalization, CPU single thread, batch 32. Cache keyed by split SHA-256, immutable model revision and encoding settings.
- Six LR candidates only; train-only fitting and validation macro-F1, deterministic first tie. Save classifier and metadata before test feature extraction/evaluation. Exploratory PCA fit on train only.

## Phase 4 decisions (2026-12-06; GPU and test completed)
- Model C uses BERT full fine-tuning, validation-only checkpoint selection, immutable resolved revision, one candidate, and a benchmark-based wall-clock budget. Primary loss: balanced class-weighted cross-entropy, explicitly approved by user. Test and raw texts stay local; the Colab package contains only train/validation and the fixed manifest.

## Phase 5 decisions (2026-12-06)
- Model D: ProsusAI/finbert, safetensors only, immutable revision, CPU one thread, fixed max length 512 before evaluation. No extra training or selection. D results are reference-only; public model card confirms Financial PhraseBank training, exact checkpoint membership unknown.

## Phase 6 decisions (2026-12-06)
- Approved: 400 formal headlines, 30 independent pilot, single ChatGPT annotator, 60 random human reviews plus all ambiguous cases; pilot all human-reviewed. Eight sectors/40 tickers, seed 42; no model-based sampling. Yahoo preferred, authorized alternatives only. PhraseBank overlap audit canceled. No formal evaluations before labels and prompt locked.

Phase 6 Yahoo Finance update: user selected yfinance instead of Finnhub for the specified source. User-run yfinance 1.8.0 probe on 2026-12-06 returned 50/50 dated recent records each for AAPL/NVDA/JPM (150 raw, not deduplicated). Agent environment DNS failed. Added yahoo_collection.py with explicit permission gate and private snapshot/manifest output; two offline tests passed. Live bulk collection and rights confirmation pending.

Deadline revision approved by user: omit human verification, adjudication and kappa; ChatGPT-generated reference only. Frozen formal-v1 400 headlines, 50 per sector, 40 tickers with uneven within-sector quota based on availability; lexical relevance and lexical event proxy, not manually verified. Pilot excluded by exact normalized headline and URL, post-freeze lexical near-duplicate audit found zero at 0.92. Formal prompt v1 reused without human quality validation. Evaluation code prepared, real metrics pending.
## Phase 7 decisions (2026-12-06)
- Frozen analysis cutoff: 2026-12-06 Eastern (daily dates strictly before cutoff); next scheduled trading date close strictly after Eastern publication date for all news, conservatively excluding same-day reactions. Fixed calendar Oct 30-Dec 6 excludes Thanksgiving (NYSE official holiday calendar); do not use beyond its scope. Adjusted daily close, matched SPY endpoints, no zero imputation.
- Aggregate by ticker and entry date, mean probability spread and direction of mean ordinal label; ties neutral. Nominal independent-event tests with Holm correction across all executed tests; ticker-cluster bootstrap spread CI; residual overlapping windows and market-wide dependence limit inference. Sector analysis descriptive only.

## Phase 8 decisions (2026-12-06)
- Local-only FinSent demo: FastAPI serves explicit frontend routes and aggregate projections, no arbitrary data/result mounts. Native HTML/CSS/JS; no external assets or network calls; offline Hugging Face mode before imports. One CPU model registry with lazy loading and serialized inference; measure model load separately from inference.
- Use local OpenAPI explorer instead of CDN-dependent Swagger UI. All-model partial failure returns successful predictions plus per-model errors; total failure is HTTP 503. Inputs limited to 10,000 characters. No new training or data collection.

Final Phase 8 acceptance (2026-12-06): user-run full suite 64/64 passed in 35.573 s; all eight HTTP integration tests passed, including real A/B/C/D inference, probability validation, missing artifacts, private paths and static assets. Uvicorn startup and dashboard/API docs requests returned HTTP 200 in the user terminal. Agent browser observed populated dashboard, switched external/internal metrics (n=400/726), switched market horizon 3D to 5D (99 valid, 301 censored, 66 events), and clicked Analyze news; all four live result cards rendered positive with matching probabilities. Browser first load was slower (A/B/C/D 5.81/24.32/2.95/2.58 s); warm before interview. User-test first/repeat inference ms A 7.82/6.21, B 55.99/50.87, C 234.92/233.00, D 235.63/229.83. FutureWarning for MiniLM embedding dimension rename is nonfatal; favicon 404 is cosmetic. PDF re-read remains unverified because extraction dependency unavailable. No change to model research artifacts.
