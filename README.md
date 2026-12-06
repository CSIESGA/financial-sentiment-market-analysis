# financial-sentiment-market-analysis

fiisual Data Scientist Intern 第二輪面試研究專案。目標：訓練並比較金融新聞情緒分類模型，再研究近期新聞情緒與後續市場表現的關係，最後提供本地互動式 demo。

## 模型設計

| Model | 架構 | 訓練方式 |
|---|---|---|
| A | TF-IDF + Logistic Regression | CPU 訓練 |
| B | sentence-transformers/all-MiniLM-L6-v2 + LR | Frozen encoder + 訓練 LR |
| C | google-bert/bert-base-uncased | 三分類 full fine-tuning |
| D | ProsusAI/finbert | 現成三分類推論，不訓練 |
| E（選配） | yiyanghkust/finbert-pretrain | 金融領域 encoder fine-tuning |

主要問題：A/B 比較詞頻與語意特徵；B/C 比較固定 embedding 與端到端訓練（不同 checkpoint，無法單獨歸因於微調）；A/B/C/D 在獨立外部標註集比較泛化。D 在 Kaggle 的結果僅供參考，因可能有資料重疊。

## 專案架構

See Phase 2 below for the implemented hybrid modular architecture. Data flow: fixed CSV splits → Model A → aggregate evaluation → future models and market research → FastAPI demo.

## 資料與評估

原始 CSV 無 header，欄位為 sentiment、text，前次檢查以 cp1252 讀取，4,846 筆（positive 1,363、neutral 2,879、negative 604）。完整 EDA 尚未執行。三分類主要指標為 macro-F1；另提供 accuracy、各類指標、混淆矩陣、錯誤分析及推論成本。

## 執行與環境

規劃使用 Python 3.11 虛擬環境（實際版本待新 Session 驗證）、pandas、NumPy、Jupyter、Matplotlib、Seaborn、scikit-learn、PyTorch、Transformers、Sentence Transformers、FastAPI。

目前尚無可執行訓練程式、Notebook、固定依賴或 API，下一階段先確認可用 Python 環境並建立 EDA Notebook，不將規劃誤稱為已完成。

最終 demo 規劃由 FastAPI 提供本地網頁及預測 API，使用已下載的模型和資料快照，避免展示時依賴網路。

## 開發方式

採完整實作、分階段 Session。詳細規範見 AGENTS.md，歷史決策與結果見 experiment_log.md，當前進度見 TODO.md。每版提供建議 commit message 並同步四份文件。

## Git 與 GitHub

本機 Git 已初始化，採 main 分支。遠端：git@github.com:CSIESGA/financial-sentiment-market-analysis.git。2026-12-06 使用者於 WSL 完成首次 push，並驗證本機及遠端 main 的 commit hash 一致。後續由使用者執行 Git add、commit、push，AI 提供指令及建議 commit message。資料集、面試 PDF、模型權重和憑證不納入版本控制。

## Phase 1A: EDA (executed)

- Windows Python 3.13.2; `.venv` created with `--system-site-packages` because network DNS prevents pip downloads. WSL access denied in agent environment. Dependencies in `requirements.txt` reflect versions actually exercised; optional notebook tools in `requirements-notebook.txt` are not installed here.
- From repository root in PowerShell:

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m src.utils.run_notebook notebooks/01_eda.ipynb
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- On a network-enabled environment, use an isolated venv and `python -m pip install -r requirements-notebook.txt`, then run `jupyter lab` or `jupyter nbconvert --execute --to notebook --inplace notebooks/01_eda.ipynb`.
- Notebook has five executed code cells and seven figures. `src/data/data_utils.py` handles strict CSV reading, stable IDs and conservative text grouping; `results/eda_summary.json` contains aggregate audit results only.
- 4,846 rows; 6 extra exact same-label records; 2 conflicting text groups (4 rows); no blank or missing values. Raw SHA-256 unchanged. Four audit tests passed.
- Preprocessing policy approved and implemented in Phase 1B below. No training performed.

## Phase 1B: preprocessing complete

Native Windows + PowerShell + `.venv` is the selected local environment (no WSL required). Colab remains the GPU option. Existing venv uses system packages due to network restrictions.

```powershell
.\.venv\Scripts\python.exe -m src.data.preprocessing
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`src/data/preprocessing.py` applies minimal whitespace cleaning, removes 6 duplicate rows and excludes 4 conflicting rows. Fixed stratified split seed 42: train 3385, validation 725, test 726. `data/processed/` contains three UTF-8 CSVs and `split_manifest.csv` (all 4846 source rows with status and split). All data files remain ignored by Git. `results/preprocessing_summary.json` contains aggregate counts and output SHA-256 hashes. Nine tests passed, including deterministic regeneration, class proportions and normalized text disjointness. Near-duplicate paraphrases are not ruled out. Model A completed in Phase 2 below.

## Phase 2: Model A complete

Run from repository root in PowerShell (existing Windows .venv):
```powershell
.\.venv\Scripts\python.exe -m src.model_a.train
.\.venv\Scripts\python.exe -m src.utils.run_notebook notebooks/02_model_a.ipynb
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
The training command verifies the fixed Phase 1 hashes, fits 12 candidate pipelines on train only, selects by validation macro-F1, saves the locked model and evaluates test. Notebook displays saved results without retraining. Do not repeatedly tune based on test results.

```text
src/
  data/          data_utils.py, preprocessing.py
  model_a/       features.py, train.py, inference.py
  evaluation/    metrics.py, visualization.py, error_analysis.py
  utils/         run_notebook.py
tests/
  data/          Phase 1 regression tests
  model_a/       Model A tests
notebooks/       01_eda.ipynb, 02_model_a.ipynb
models/model_a/  pipeline.joblib, metadata.json (ignored)
results/model_a/ summary.json, private/test_predictions.csv (private ignored)
```

Selected model: (1,2), C=10, balanced. Validation Macro-F1 0.7268; test accuracy 0.7617, Macro-F1 0.7293, weighted-F1 0.7614. Majority test Macro-F1 0.2483. Coefficients and aggregate metrics are in summary.json; row-level predictions remain local. Use `from src.model_a.inference import ModelA; ModelA().predict(text)` for label and three named probabilities. Load only trusted local joblib files.

All 14 tests passed, including nine Phase 1 regression tests and train-only vocabulary/IDF verification. Notebook uses the existing IPython offline runner; no Jupyter package installation needed. Next: Model B, same split and metric. The evaluation protocol uses train-only fitting and validation selection; do not use Model A test observations to tune other candidates.

## Phase 3: Model B complete (2026-12-06)
Added src/model_b (encoder, features, train, inference, analysis), tests/model_b and notebooks/03_model_b.ipynb. Model weights/cache in ignored models/model_b; private paired cases and neighbors in results/model_b/private.
Install dependencies on a network-enabled Windows terminal in the existing venv, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-model-b.txt
.\.venv\Scripts\python.exe -m src.model_b.train
.\.venv\Scripts\python.exe -m src.utils.run_notebook notebooks/03_model_b.ipynb
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Python 3.13.2; torch 2.15.0+cpu, transformers 5.26.0, sentence-transformers 6.3.0. The user installed packages and downloaded the snapshot; the agent adapted pooling configuration compatibility. All three embedding caches generated; revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Selected C=1, balanced; validation macro-F1 0.7399, test macro-F1 0.7265, accuracy 0.7342, weighted-F1 0.7375, negative recall 0.9011. See results/model_b/summary.json, pca.png, norms.png and executed notebook. The model includes its own Normalize module, so norms before explicit L2 already approximate one. No test-driven tuning. Model A/B paired counts 451 both correct, 102 A only, 82 B only, 91 neither; exact McNemar p=0.1611. Private cases and cache remain ignored.

Final verification: 20/20 tests passed (9.953 s), including actual frozen encoder and inference reload; Notebook executed with all three code cells and plotted outputs.

## Phase 4: Model C implementation checkpoint (GPU pending)
- src/model_c: config, dataset, model, train, inference, analysis, package. CPU regression and tiny synthetic BERT tests passed (25 total); no actual GPU training or C test results yet.
- From repo root: `.\.venv\Scripts\python.exe -m src.model_c.package`. Upload notebooks/04_model_c_colab.ipynb to Colab, select GPU, run cells, upload artifacts/model_c_input.zip, mount Drive, use approved balanced loss, train, download output ZIP. Extract contents into models/model_c/ (metadata.json alongside config and weights). Keep ZIP under ignored artifacts/.
- Run `.\.venv\Scripts\python.exe -m src.model_c.analysis` then `.\.venv\Scripts\python.exe -m src.utils.run_notebook notebooks/04_model_c.ipynb`. No test results until actual checkpoint. GPU timer is cooperative, not a strict guarantee against blocked I/O or unusually slow batches; stop if budget cannot fit. Local notebook executed in pending state.

### Phase 4 actual results
Epoch 3 selected, Tesla T4, 83.91 s GPU phase; test accuracy 0.8471, macro-F1 0.8419, weighted-F1 0.8479, negative recall 0.9231. CPU single-item median 104.69 ms, P95 184.32 ms (concurrent regression activity may affect timing). Model files 438834445 bytes including metadata. Actual checkpoints verified and stored under ignored models/model_c; returned ZIP under artifacts. 26 tests passed. See results/model_c/summary.json and executed notebook.

## Phase 5 implementation checkpoint (FinBERT snapshot pending)
- Download on network-enabled PowerShell: ` .\.venv\Scripts\python.exe -m src.model_d.model ` (immutable revision, safetensors only, SHA-256 receipt under ignored models/model_d).
- Then run ` .\.venv\Scripts\python.exe -m src.model_d.analysis ` and ` .\.venv\Scripts\python.exe -m src.utils.run_notebook notebooks/05_model_d.ipynb `.
- D is reference-only due to Financial PhraseBank contamination risk. No training; fixed maximum length 512, CPU single thread, 10 warmups, same 726 rows.
- Historical optional method (canceled in Phase 6): ` .\.venv\Scripts\python.exe -m src.model_d.overlap data/external/Sentences_50Agree.txt --source "original release URL" `. Corpus matches do not prove training membership.
- Pending actual checkpoint, metrics and integration tests. 29 passed / 5 skipped in initial 34-test suite. See experiment log.

## Phase 5 actual reference evaluation
Revision 0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031; verified all local file hashes. BERT architecture 109484547 parameters, 438203128 bytes. Test macro-F1 0.892972, accuracy 0.899449, weighted-F1 0.900228, negative recall 0.967033. Reference only, not ranked with A/B/C. CPU median/mean/P95 87.715/92.933/136.426 ms; loading including integrity 4.797 s; 10.760 items/s. 34/34 tests passed after extracting shared data integrity and paired comparison helpers; executed notebook and saved test log. Original PhraseBank audit canceled by user; no actual membership claim.

## Phase 6A/B checkpoint
Approved single-LLM design: 400 formal, 30 pilot, 60 independent random human reviews plus ambiguous reviews. See docs/external/pilot_workflow.md for collection, batching, import and blind review instructions. Candidate templates under ignored data/external/raw. Real collection and human labels pending; no external metrics. PhraseBank corpus audit canceled by user.

Checkpoint tests: 42/42 passed; notebook executed in pending-data mode. See results/external/summary.json.

Phase 6 Yahoo Finance update: user selected yfinance instead of Finnhub for the specified source. User-run yfinance 1.8.0 probe on 2026-12-06 returned 50/50 dated recent records each for AAPL/NVDA/JPM (150 raw, not deduplicated). Agent environment DNS failed. Added yahoo_collection.py with explicit permission gate and private snapshot/manifest output; two offline tests passed. Live bulk collection and rights confirmation pending.

Yahoo v1 actual collection: 40/40 snapshot hashes verified; 2000 raw, 1605 metadata/date eligible, 1400 distinct exact headlines; FNB 6 and OVV 7 before further dedup. Pilot: seed-42 candidate review pool 60 from high-availability tickers; 30 manually headline-screened records and provisional distinct event groups, no model predictions or labels. Frozen pilot-v1 and exported annotation batch. Formal 400 quota pending; no external scores.

Deadline revision approved by user: omit human verification, adjudication and kappa; ChatGPT-generated reference only. Frozen formal-v1 400 headlines, 50 per sector, 40 tickers with uneven within-sector quota based on availability; lexical relevance and lexical event proxy, not manually verified. Pilot excluded by exact normalized headline and URL, post-freeze lexical near-duplicate audit found zero at 0.92. Formal prompt v1 reused without human quality validation. Evaluation code prepared, real metrics pending.

Phase 6 actual evaluation complete: user supplied all 400 labels, validated exact IDs; positive/neutral/negative 152/152/96; ambiguous 231. A/B/C/D macro-F1 .365021/.573725/.562872/.598126; accuracy .4575/.5725/.5875/.615. D-C paired bootstrap CI [-.00857,.07988], exact McNemar p=.18485. No human validation, event dependency not resolved, no calibration training; no historical scores modified. See results/external/summary.json.

44/44 tests passed (7.908s). Added pairwise Holm-adjusted McNemar, calibration diagnostics and 50 all-model disagreements. Human verification canceled; cluster-aware inference and semantic event audit omitted. Reproduce: python -m src.external.fast_import; python -m src.external.fast_evaluate; python -m src.external.fast_analysis.
## Phase 7: market analysis MVP
Reuse frozen 400 headlines and A/B/C/D prediction files; no additional inference. News range Nov 6-Dec 6, 2026 UTC. Run from root:
```powershell
.\.venv\Scripts\python.exe -m src.market.price_collection
.\.venv\Scripts\python.exe -m src.market.pipeline
.\.venv\Scripts\python.exe -m src.utils.run_notebook notebooks/07_market_analysis.ipynb
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Price cache and event records remain under ignored results/market/private. Calendar: https://www.nyse.com/trade/hours-calendars ; fixed cutoff, Thanksgiving closed, next-date close avoids same-day early-close issue. 1/3/5 session returns with identical SPY endpoints, missing endpoints excluded. Summary and statistical_results JSON are Phase 8 inputs. Scatter local/private; other figures aggregate. Tests and notebook executed; network DNS blocked SPY, so no observed market returns until successful user collection. No significance claim. Nominal tests assume independence; ticker-cluster bootstrap spread interval does not resolve cross-ticker dependence.
Phase 7 actual results: user collected all 41 tickers including SPY; each has 25 daily adjusted closes Oct 30-Dec 4, 2026. No missing event endpoints. Valid news 211/142/99 and aggregated ticker-entry-date groups 124/89/66 at 1/3/5D; right censored 189/258/301. 96 nominal tests, 11 unadjusted p<.05, zero Holm-adjusted p<.05. Strongest nominal result D 3D adjusted score Spearman rho=.285632, p=.006661, Holm=.639475. D 3D positive-minus-negative adjusted mean spread 2.3490 percentage points, ticker-cluster bootstrap 95% CI [-.3136,4.7351] pp. Model A negative groups n=2 per horizon; unreliable class comparisons. No causal/predictive claim. Aggregate figures and summary.json generated; local scatter ignored by Git.

Final verification: 56/56 automated tests passed in 11.234 s; four notebook code cells executed with saved outputs, four public aggregate figures and one private scatter generated.

## Phase 8: FinSent — Financial Sentiment Analytics

A local single-server dashboard for the classification and market research pipeline. From the repository root:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# or: powershell -ExecutionPolicy Bypass -File run_demo.ps1
```
Open http://127.0.0.1:8000 and /docs (offline interactive API explorer, /openapi.json schema).
Requires pre-existing trusted A/B/C/D local weights and Phase 1–7 aggregate results; model artifacts and data are not in Git. No retraining, downloads or live finance dependency during demo.

Architecture:
- frontend/index.html, css/styles.css: responsive five-section dashboard; js/api.js: HTTP client; js/charts.js: bar, diverging chart and table renderers; js/app.js: UI state and filters; api-docs.html and js/docs.js: offline API explorer.
- backend/main.py: FastAPI app, fixed static mounts; schemas.py: validated prediction request/response; routers/: HTTP coordination; services/model_service.py: lazy CPU model registry and timing; services/results_service.py: aggregate-only projections of saved JSON.
- src/model_[a-d]/inference.py: unchanged core inference; results/: prior frozen aggregate experiments.
- tests/demo/test_api.py: integration and security regression checks.

GET /api/health, /api/models, /api/overview, /api/metrics/internal, /api/metrics/external, /api/market/summary.
POST /api/predict with JSON {"text":"The company raised guidance.","model":"all"} (a/b/c/d/all); response includes named probabilities, label, positive-minus-negative score, load and inference milliseconds, and per-model errors. Invalid requests 422; all requested models failing 503. Probabilities are uncalibrated model outputs. First load includes imports and integrity checks; repeated requests reuse cached models. No input persistence. Bind loopback only.

Testing:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Direct service verification: all four models predicted positive for the original record-profit example, repeated without loading. First/repeated inference milliseconds A 2.06/1.77, B 30.22/15.11, C 90.99/98.86, D 94.22/93.48. One illustrative measurement, not a benchmark. Aggregate service reads 726 internal, 400 external, 24 market slices. HTTP/browser verification completed in user environment; see final acceptance below. See docs/demo_guide.md for the walkthrough.

Research interpretation: D internal reference-only (possible training overlap); external ChatGPT labels not human verified. Phase 7: none of 96 tests survived Holm correction; findings exploratory, not predictive.

Phase 8 regression rerun after test-package rename: all 56 original tests passed in 19.039 s (results/phase8_regression_log.txt). Eight new HTTP integration tests subsequently passed in the user environment. PDF re-read pending: pypdf unavailable and installation failed.

Final Phase 8 acceptance (2026-12-06): user-run full suite 64/64 passed in 35.573 s; all eight HTTP integration tests passed, including real A/B/C/D inference, probability validation, missing artifacts, private paths and static assets. Uvicorn startup and dashboard/API docs requests returned HTTP 200 in the user terminal. Agent browser observed populated dashboard, switched external/internal metrics (n=400/726), switched market horizon 3D to 5D (99 valid, 301 censored, 66 events), and clicked Analyze news; all four live result cards rendered positive with matching probabilities. Browser first load was slower (A/B/C/D 5.81/24.32/2.95/2.58 s); warm before interview. User-test first/repeat inference ms A 7.82/6.21, B 55.99/50.87, C 234.92/233.00, D 235.63/229.83. FutureWarning for MiniLM embedding dimension rename is nonfatal; favicon 404 is cosmetic. PDF re-read remains unverified because extraction dependency unavailable. No change to model research artifacts.

## Phase 9: Final research report (2026-12-06)
- Interview brief re-read successfully with pypdf: PDF is the required primary format; no slide/time limit specified. The project provides an empirical forward-return association study rather than a trained stock-price forecasting model.
- Deliverables in report/: editable 32-slide PPTX (24 main + 8 appendix), matching PDF, Chinese speaker script (15-minute and 5-minute routes), 43 interview Q&A, live demo, requirement and evidence mapping.
- Three user-provided genuine screenshots: overview, analyzer input, D/3D market-adjusted dashboard. The analyzer screenshot does not contain inference results; no separate external-results screenshot was supplied.
- Build from root: node report/source/build.mjs (requires installed artifact-tool runtime; ARTIFACT_TOOL_PATH can override). Export PDF with LibreOffice Impress. Research data and models unchanged.
