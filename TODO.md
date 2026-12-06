# TODO — financial-sentiment-market-analysis

## 已完成
- [x] 初始化 Git 與排除規則。
- [x] 確認題目與研究方向。
- [x] 選定 Model A/B/C，自行訓練；D 現成 FinBERT；E 選配。
- [x] 決定 FastAPI + HTML/CSS/JavaScript 本機 demo。
- [x] 原始資料整理至 data/raw/all-data.csv，前次完成初步品質檢查。
- [x] 建立四份開發與研究文件。

## 下一個 Session：Data Preprocessing & EDA
- [x] 閱讀四份文件及題目 PDF，檢查資料與環境，建立可重現依賴。
- [x] 建立 notebooks/01_eda.ipynb，完整撰寫及執行，保存輸出。
- [x] 檢查 encoding、欄位、缺漏、類別分布、重複文字與標籤衝突。
- [x] 分析各類文本長度、詞頻、bigram、token 長度；說明方法、限制及圖表。
- [x] 根據 EDA 確定清理規則，保留否定詞、金融符號與數字；記錄清理前後統計。
- [x] 建立可重用 preprocessing 程式與固定 train/val/test；暫定 70/15/15、seed 42，避免重複文本跨集合。
- [x] 保存 CSV、穩定 row ID、split manifest 與統計；驗證比例、交集、標籤、可重現性。
- [x] 更新四份 md，提供架構解說、實際結果與 commit message 建議。

## 後續階段
- [x] Model A：majority baseline、TF-IDF + LR、validation 調參。
- [x] Model B：Frozen SBERT/MiniLM + LR。
- [ ] Model C：BERT fine-tuning。
- [ ] Model D：現成 FinBERT 推論與標籤對齊。
- [ ] 模型整合評估、錯誤分析及獨立 Yahoo Finance 標註集評估。
- [ ] 確定市場標的與新聞可取得性、時間窗口及報酬分析。
- [ ] FastAPI API 與本機 HTML/CSS/JS 前端、測試、離線 demo。
- [ ] 選配 Model E：FinBERT pretrain fine-tuning。
- [ ] 最終 PDF 報告與面試準備。

## 未決事項
- Python 版本、GPU 資源、套件版本待確認。
- 清理、分層及群組切分方式待完整 EDA 決定。
- 市場標的尚未確認，D 可能存在資料重疊。
- Git 初始化及首次遠端同步已完成，commit hash 一致；後續由使用者操作 Git。
- 本次檔案檢查時 CSV 被其他程序占用，未重新驗證 SHA-256；新階段先確認可讀性。



## Phase 1A checkpoint (2026-12-06)
- [x] Project docs, PDF and environment reviewed; dependencies recorded and virtual environment created (WSL and isolated package installation blocked).
- [x] EDA notebook executed and outputs saved; encoding, labels, length, unigram/bigram and duplicates audited.
- [x] Raw integrity and four EDA tests passed; README and experiment log synchronized; AGENTS unchanged.
- [x] Confirm conflict/duplicate handling and stratified split policy with user, then implement and validate pipeline.
- [ ] Verify true model subword lengths on train only in model phase; investigate near-duplicate leakage separately if necessary.

## Phase 1B complete (2026-12-06)
- [x] Windows + venv selected; minimal cleaning and fixed split approved.
- [x] Preprocessing pipeline, CSV splits, full manifest and aggregate summary generated.
- [x] Nine tests passed; raw integrity and reproducibility verified.
- [x] All four Markdown documents synchronized.
- [x] Model A baseline and validation tuning; test evaluated only after selection.

## Phase 2 complete
- [x] Hybrid modular architecture and LF attributes.
- [x] E00/E01/E02/E03, fixed split, 12 candidate validation results.
- [x] Locked test evaluation, coefficients, errors, latency and model artifacts.
- [x] Executed Notebook and 14 regression/model tests.
- [x] Phase 3: Model B frozen sentence encoder + LR on the same splits.

## Phase 3 checkpoint
- [x] Implement frozen encoder, cache, classifier selection, private paired analysis and notebook.
- [x] Fixed data integrity and 19 runnable tests passed.
- [x] Install actual torch/transformers/sentence-transformers and download immutable encoder revision.
- [x] Real encoder integration, training, saved artifact reload, paired comparison and executed notebook.
- [ ] Review actual results before commit or Phase 4.



Final verification: 20/20 tests passed (9.953 s), including actual frozen encoder and inference reload; Notebook executed with all three code cells and plotted outputs.

## Phase 4 checkpoint
- [x] Model C modular code, fixed split audit, allowlisted Colab input ZIP, notebooks.
- [x] CPU regression and tiny-model forward/backward/padding/reload tests (25 passed).
- [x] Primary loss approved: balanced class-weighted cross-entropy.
- [x] Execute real GPU benchmark and full fine-tuning within budget.
- [x] Return best checkpoint and executed Colab notebook; verify hashes, evaluate locked test, compare A/B/C, execute local analysis notebook.
- [ ] User code review and Git commit.

## Phase 5
- [x] Research ProsusAI checkpoint lineage and contamination risk.
- [x] Implement secure snapshot downloader, inference, evaluation, overlap audit and tests.
- [x] Fixed data and A/B/C prediction alignment; 29 passed, 5 skipped.
- [x] Download real snapshot (user PowerShell).
- [x] Run real integration tests and reference evaluation, execute notebook with actual metrics (34/34 tests passed).
- [x] PhraseBank overlap investigation canceled by user; no measured overlap.
- [ ] Review final results before committing.
- [x] Phase 6 independent external evaluation design approved.

## Phase 6A/B
- [x] Research design approved.
- [x] Candidate import, validation, fixed sampling, prompt, annotation batching and human review workflow.
- [ ] Collect authorized real pilot candidates and execute pilot freeze/export.
- [ ] ChatGPT pilot annotation and independent human review; approve final guideline.
- [ ] Collect and freeze 400 formal headlines, annotate and adjudicate.
- [ ] Phase 6C: evaluate locked models, statistical and sensitivity analyses.

- [x] Run 42 regression and external workflow tests; execute pending-data notebook.

Phase 6 Yahoo Finance update: user selected yfinance instead of Finnhub for the specified source. User-run yfinance 1.8.0 probe on 2026-12-06 returned 50/50 dated recent records each for AAPL/NVDA/JPM (150 raw, not deduplicated). Agent environment DNS failed. Added yahoo_collection.py with explicit permission gate and private snapshot/manifest output; two offline tests passed. Live bulk collection and rights confirmation pending.

Yahoo v1 actual collection: 40/40 snapshot hashes verified; 2000 raw, 1605 metadata/date eligible, 1400 distinct exact headlines; FNB 6 and OVV 7 before further dedup. Pilot: seed-42 candidate review pool 60 from high-availability tickers; 30 manually headline-screened records and provisional distinct event groups, no model predictions or labels. Frozen pilot-v1 and exported annotation batch. Formal 400 quota pending; no external scores.

Deadline revision approved by user: omit human verification, adjudication and kappa; ChatGPT-generated reference only. Frozen formal-v1 400 headlines, 50 per sector, 40 tickers with uneven within-sector quota based on availability; lexical relevance and lexical event proxy, not manually verified. Pilot excluded by exact normalized headline and URL, post-freeze lexical near-duplicate audit found zero at 0.92. Formal prompt v1 reused without human quality validation. Evaluation code prepared, real metrics pending.

Phase 6 actual evaluation complete: user supplied all 400 labels, validated exact IDs; positive/neutral/negative 152/152/96; ambiguous 231. A/B/C/D macro-F1 .365021/.573725/.562872/.598126; accuracy .4575/.5725/.5875/.615. D-C paired bootstrap CI [-.00857,.07988], exact McNemar p=.18485. No human validation, event dependency not resolved, no calibration training; no historical scores modified. See results/external/summary.json.

44/44 tests passed (7.908s). Added pairwise Holm-adjusted McNemar, calibration diagnostics and 50 all-model disagreements. Human verification canceled; cluster-aware inference and semantic event audit omitted. Reproduce: python -m src.external.fast_import; python -m src.external.fast_evaluate; python -m src.external.fast_analysis.
## Phase 7
- [x] Validate existing 400 IDs and four sets of probabilities.
- [x] Implement cached yfinance collection, fixed calendar, event alignment and return computation.
- [x] Implement aggregate statistics and figure generation, demo JSON schema, tests and notebook.
- [x] User-run Yahoo price collection; rerun pipeline and notebook, verify actual sample counts and results.
- [x] Interpret observed market results before Phase 8.
Phase 7 actual collection and analysis: completed 41/41 tickers, 211/142/99 valid news and 124/89/66 ticker-date groups. 96 tests and no Holm-significant associations. JSON, figures and notebook executed. Phase 8 can consume results/market/summary.json.

Final verification: 56/56 automated tests passed in 11.234 s; four notebook code cells executed with saved outputs, four public aggregate figures and one private scatter generated.

## Phase 8
- [x] FastAPI routers, schemas, lazy offline inference and aggregate-only services.
- [x] Five-section responsive dashboard, metrics and confusion matrices, market filters, offline API docs and startup script.
- [x] Direct real A/B/C/D inference and repeated-load verification; aggregate data service and JS syntax checks.
- [x] User-run HTTP integration, full test suite and browser verification.
- [ ] Review original interview PDF if PDF reader dependency becomes available.
- [ ] Final interview report and presentation.

Phase 8 regression rerun after test-package rename: all 56 original tests passed in 19.039 s (results/phase8_regression_log.txt). Eight new HTTP integration tests subsequently passed in the user environment. PDF re-read pending: pypdf unavailable and installation failed.

Final Phase 8 acceptance (2026-12-06): user-run full suite 64/64 passed in 35.573 s; all eight HTTP integration tests passed, including real A/B/C/D inference, probability validation, missing artifacts, private paths and static assets. Uvicorn startup and dashboard/API docs requests returned HTTP 200 in the user terminal. Agent browser observed populated dashboard, switched external/internal metrics (n=400/726), switched market horizon 3D to 5D (99 valid, 301 censored, 66 events), and clicked Analyze news; all four live result cards rendered positive with matching probabilities. Browser first load was slower (A/B/C/D 5.81/24.32/2.95/2.58 s); warm before interview. User-test first/repeat inference ms A 7.82/6.21, B 55.99/50.87, C 234.92/233.00, D 235.63/229.83. FutureWarning for MiniLM embedding dimension rename is nonfatal; favicon 404 is cosmetic. PDF re-read remains unverified because extraction dependency unavailable. No change to model research artifacts.

## Phase 9 report (2026-12-06)
- [x] Re-read original interview PDF and map requirements.
- [x] Verify aggregate metrics; produce editable English slides and PDF.
- [x] Generate Chinese script, interview Q&A, demo and evidence mapping.
- [x] Organize genuine dashboard screenshots (overview, analyzer input, D/3D adjusted).
- [x] Validate exported page counts, native charts, package integrity, link and rendered slide montage.
- [ ] Optional: capture actual all-model prediction cards and separate external performance chart.
- [ ] User review PDF, rehearse, confirm repository access for interviewers and submit manually.
- [ ] Future research: validated human labels and prospective stock-return forecasting; current study is exploratory only.
