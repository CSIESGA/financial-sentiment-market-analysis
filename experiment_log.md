# financial-sentiment-market-analysis — 實驗紀錄

## 2026-12-06｜第 0 次：研究設計

狀態：已讀 fiisual 第二輪題目。以下為候選方案，尚未下載樣本、執行訓練或取得市場結果。保留每一版決策與理由，後續以日期追加。

### 研究問題與交付

1. 能否用指定 [Kaggle all-data.csv](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news?select=all-data.csv) 訓練模型，辨別正向、中立、負向金融文字？
2. 換成近期 [Yahoo Finance 新聞](https://finance.yahoo.com/news/) 標題後，模型判讀是否合理？每日情緒與選定標的的市場表現有何關係？
3. 題目正文要求比較趨勢，提交欄另提「實際預測股價」。建議分別交付描述圖及事前定義的方向預測表，列出預測方向、實際收盤價與報酬；報告明示預測目標為漲跌。若要交付價格點估計，可用先前資料估計報酬，再換算收盤價並與前收盤價基準比較。
4. 主要交付為 PDF，含設計、資料準備、訓練細節、實測結果、限制與改進。另附程式、可重現指令與本機展示。提交時寄至 hr@fiisual.com，信內附短摘要。題目未載明確切截止日期。

### D01｜先選新聞與價格的配對單位

| 路線 | 納入新聞 | 市場目標 | 選它的理由與代價 |
|---|---|---|---|
| A：單一公司（建議起點） | 標題明確提及公司或已定義的別名，如 NVIDIA／Nvidia | NVDA 日報酬 | 可逐則解釋；財報等單一事件可能主導全月 |
| B：大盤 | 事先定義涵蓋美股整體的市場新聞，標記收盤回顧 | S&P 500 指數日報酬 | 適合討論市場情緒；標題常直接描述已發生的漲跌 |
| C：同產業多公司 | 各公司各自篩選，同篇多公司標題另外標記 | 各自日報酬 | 可比較同日反應；需處理同篇新聞對不同公司的相反含義 |

暫定最近一個完整月。選定路線後先抽查 3 個交易日的可取得標題、時間戳、重複與相關性，再凍結完整日期、別名及排除規則。記錄無法取得的日期，避免只挑新聞多或結果漂亮的日子。

### 可依序完成的實驗

| 步驟 | 操作與選擇 | 完成時要能拿出的證據 |
|---|---|---|
| 1. 稽核資料 | 確認 CSV 編碼、表頭、欄位、標籤與缺失；檢查完全重複、近似句群及標籤衝突。保留否定詞、數字與比較語句 | 各類樣本數、清理前後筆數、衝突處理規則、原文例句 |
| 2. 固定評估 | 以重複句群為單位，近似分層切 train/val/test（目標 70/15/15，seed 42）；保存列 ID。只用 train 建字典，val 選設定，最後一次開 test | 各集合類別數、群組交集為零、可重建切分 |
| 3. 訓練基準 | 多數類別為下限。TF-IDF + multinomial logistic regression；在 val 比 unigram 或加 bigram、C=0.1/1/10。比較「profit」與「profit fell」這類詞組 | macro-F1 為主，另列 accuracy、各類 precision/recall/F1、混淆矩陣及誤判原句 |
| 4. 選擇對照模型 | 方案一只深化線性模型錯誤分析；方案二用未針對本題標籤訓練的英文 DistilBERT，加三分類頭並全模型微調，候選起點 max length 128、batch 16、learning rate 2e-5、最多 3 epochs，以 val macro-F1 選 checkpoint。FinBERT 候選需先核對訓練資料與本題是否重疊 | 相同切分比較品質、CPU 推論時間、模型大小；記錄 checkpoint 來源及訓練資料重疊疑慮 |
| 5. Yahoo 標題推論 | 快照保存原標題、網址、來源、發布時間與時區、擷取時間、公司及去重鍵。若自動取得的歷史不足，可手動整理可核實的近期樣本，記錄涵蓋範圍。抽樣先自行盲標再比模型，單列語意不明案例 | 每則標題的三類機率、預測標籤、人工核對案例與新聞覆蓋率 |
| 6. 對齊市場 | 對每個交易日 t，在開盤前凍結可見標題，只用前一交易日開盤至本日開盤前的新標題，週末併入下次開盤。使用交易所時區與交易日曆。s=P(正)−P(負)，日分數取去重標題平均，旁列篇數；無新聞記缺值 | 每日一列，含截止時間、情緒、篇數、當日開收盤與開盤至收盤報酬 close/open−1 |
| 7. 檢驗市場假設 | 情緒和報酬做散點圖及 Spearman 相關。以日分數正負事前預測當日開盤至收盤方向，零分或無新聞棄權。與「一律上漲」在相同有效日期比較，列出命中數/預測數、覆蓋率與逐日結果；零報酬另列 | 趨勢圖、基準對照、失敗日。短期樣本以探索性解讀，記下同事件重複報導、領先落後與標題轉述行情的影響 |
| 8. 本機展示與報告 | 前端讀共用推論函式與固定快照。頁一輸入標題、顯示三類機率；頁二點選日期查看情緒、價格和原標題。最後以全新環境及斷網模式排演 | 一條啟動指令、預載模型、快照日期、示範案例；PDF 包含正反例及下一輪想驗證的假設 |

### 執行環境與架構選項

- **CPU 優先**：Windows 本機或 WSL 擇一建立 Python 3.11 虛擬環境，使用 pandas、scikit-learn、joblib。記錄套件版本、資料雜湊、seed、訓練時間與機器規格。線性模型與前端皆可本機完成。
- **GPU 選配**：只有決定微調 Transformer 才配置 PyTorch 與 Transformers；有 CUDA GPU 可本機跑，否則選 Colab GPU。保存 tokenizer、類別順序與最佳權重，先驗證可搬回 CPU 離線推論。
- **前端 A：Streamlit + Plotly**。資料處理、訓練與推論放在 src/，前端只呼叫共用函式。預計以 streamlit run app.py 啟動。適合優先展示研究。
- **前端 B：FastAPI + HTML/JS**。同一服務提供頁面與預測、每日摘要 API。適合想展示既有 FastAPI 能力；需額外測 API 契約與錯誤狀態。兩種架構均在離線前預先產生每日結果。

### 討論節點與追加格式

依次決定 D01 標的 → D02 模型深度與運算預算 → D03 時間窗口與新聞涵蓋率 → D04 展示架構。每次決策寫下選擇、放棄其他方案的理由與重新考慮的條件。下一步為 D01 和新聞可得性抽查。

每次執行追加：日期／研究假設／資料版本與切分／相對前次唯一主要改動／環境與參數／結果與基準／代表性錯例／判讀與下一步。尚未執行的項目保留為待驗證。

## 2026-12-06｜第 1 次：情緒分類優先、雙模型架構

依使用者選擇，先完成指定 Kaggle 資料的情緒分類研究，市場標的延後決定。前端採 HTML、CSS、JavaScript，後端採 FastAPI；模型 A 與 B 共用輸入格式、切分、類別定義與評估指標。

### 實驗設計

| Run | 模型 | 訓練策略 | 驗證問題 |
|---|---|---|---|
| E00 | 多數類別 | train 類別頻率 | 最低比較基準 |
| E01 | TF-IDF + Logistic Regression | unigram、C=1、保留停用詞 | 詞彙資訊的表現 |
| E02 | TF-IDF + Logistic Regression | 加 bigram，其他與 E01 相同 | 詞組是否改善否定與情緒判斷 |
| E03 | TF-IDF + Logistic Regression | val 比較 C=0.1/1/10、class_weight=None/balanced | 正規化與類別不平衡的影響 |
| E04 | BERT-base-uncased | pretrained encoder + 三類分類頭，整體微調 | 上下文表示能否改善錯例 |
| E05（選配） | Frozen BERT 或 DistilBERT | 僅訓練分類頭，或微調小模型 | 訓練成本與效能取捨 |

E04 初始設定：max_length=128（依 train token 長度檢查調整）、batch_size=16、AdamW、learning rate=2e-5、3 epochs、cross entropy loss、val macro-F1 選最佳 checkpoint。使用未經本題情緒標籤監督的通用預訓練模型，避免 FinBERT 可能與指定資料重疊。所有設定暫定，待資料與硬體檢查。

各模型保存相同 test row IDs 的預測類別與三類機率。評估 macro-F1、accuracy、各類 precision/recall/F1、混淆矩陣、訓練時間、模型大小、同一 CPU 上的推論延遲。分析線性模型詞彙係數及兩模型共同錯誤、各自獨有的錯誤。val 選模型後才使用 test。

### 執行架構

- data/raw、data/processed：原始 CSV、清理後資料、固定切分。
- notebooks：EDA、baseline、BERT、後續市場分析。
- src：preprocessing.py、train_baseline.py、train_bert.py、evaluate.py、inference.py。
- models：baseline pipeline（TF-IDF 與 LR 一起保存）、BERT checkpoint 與 tokenizer。
- backend/main.py：FastAPI 啟動載入模型，提供 /api/predict、/api/compare、/api/metrics；之後新增 /api/news、/api/market。
- frontend：index.html、style.css、script.js，由同一 FastAPI 服務提供，透過 fetch 呼叫 JSON API。
- results：評估輸出與圖表。requirements.txt、README.md 記錄重現方式。

API 回傳模型名稱、預測類別、以標籤為鍵的三類機率；前端可切換或比較兩模型。訓練使用本機 CPU（baseline）與可用 CUDA 或 Colab GPU（BERT），部署測試本機 CPU，預先下載所有推論所需檔案。訓練及市場資料處理獨立於 HTTP 請求。

下一步：取得指定 CSV，先完成 EDA 和固定資料切分。尚未確認資料檔案與 GPU 環境，沒有模型實測結果。

## 2026-12-06｜第 2 次：確認四模型比較與延伸實驗

使用者確認模型選擇。以下為最新主實驗架構，優先於前次候選方案。

| 模型 | 初始模型或特徵 | 自行訓練範圍 | 環境 |
|---|---|---|---|
| A | TF-IDF + Logistic Regression | 訓練 TF-IDF 字典與 LR | 本機 CPU |
| B | sentence-transformers/all-MiniLM-L6-v2 + Logistic Regression | 固定句子 encoder，訓練 LR | 本機 CPU 或 GPU |
| C | google-bert/bert-base-uncased | 新增三分類 head，整體 fine-tuning | Colab GPU 或本機 CUDA |
| D | ProsusAI/finbert | 直接推論，保留已訓練權重 | 本機 CPU |
| E（有時間才做） | yiyanghkust/finbert-pretrain | 新增三分類 head，整體 fine-tuning | Colab GPU 或本機 CUDA |

模型 checkpoint 暫定為上述 ID；正式執行時記錄 revision、來源及授權。D 已經使用 Financial PhraseBank 進行情緒分類訓練，與指定 Kaggle 資料可能重疊。D 在 Kaggle test 的結果只能作為參考，不能作為獨立泛化能力的公平排名；在另外蒐集、先人工標註且查重的近期 Yahoo Finance 標題上，使用四模型共同評估，並記錄外部資料的侷限。E 的預訓練來源與授權需先確認。

### 研究比較

- A vs B：固定 LR 分類器，探討稀疏詞彙特徵與固定預訓練句向量的差異。兩者各自透過 validation 選擇 C 與 class weight。
- B vs C：比較固定句向量與端到端微調的實用效能；因 checkpoint、預訓練目標與架構可能不同，不能單獨歸因於是否 fine-tune。
- A/B/C：使用同一份 train/validation/test，macro-F1 為主，另比較 accuracy、各類指標、混淆矩陣、錯例、模型大小及 CPU 推論延遲。
- A/B/C vs D：在同一批獨立外部標題上比較分類品質與推論成本；Kaggle 結果標記 D 的資料重疊疑慮。
- C vs E：以一致的訓練設定比較通用與金融領域預訓練 checkpoint；解讀時保留 tokenizer、語料與預訓練策略差異。

### 執行順序

1. 取得 Kaggle CSV，做 EDA、確認標籤與重複群組、保存固定切分。
2. 訓練 A，建立基準與評估輸出。
3. 產生 B 的句向量，訓練 LR。
4. 微調 C，保存最佳權重與 tokenizer。
5. 載入 D，統一正向/中立/負向標籤映射與機率輸出，完成共同外部評估。
6. 時間允許再做 E；整合 FastAPI 與 HTML/CSS/JavaScript 本機展示，並進入市場分析。

參考模型卡：https://huggingface.co/ProsusAI/finbert 、https://huggingface.co/yiyanghkust/finbert-pretrain 。目前已確認研究方向，尚未執行資料下載或模型訓練。

## 2026-12-06｜第 3 次：資料集就緒與初步稽核

已將使用者提供的 all-data.csv 從專案根目錄移至 data/raw/all-data.csv，保留原始內容。

- 檔案大小：672,006 bytes。
- SHA-256：cadf7575d2cee573f77d7293337d0bc989c67ab976753f70322d0fae5e8b507d。
- UTF-8 解碼失敗；使用 Windows-1252 (cp1252) 可解析完整 CSV，原始編碼來源尚待確認。
- 共 4,846 筆、每筆兩欄，無表頭。依序為 sentiment、text。
- neutral 2,879；positive 1,363；negative 604。
- 空白文字 0；完全相同的列有 6 筆額外重複；以原始文字為鍵有 8 筆額外重複，提示存在跨標籤重複，需再檢查。
- 下一步：建立 EDA notebook，檢查重複與標籤衝突、各類文字長度及示例，再討論清理方式及固定 train/val/test 切分。尚未刪除任何樣本或訓練模型。

## 2026-12-06｜階段 4：開發協作規範與 Session 交接

使用者確認採完整實作模式：AI 負責撰寫、執行及驗證大部分程式，使用者著重架構分析、研究決策與 code review。重要程式碼須附清楚註解，每版提供英文 commit message 建議，並維護 AGENTS.md、README.md、experiment_log.md、TODO.md。

此次僅完成文件交接，不執行完整 EDA、不清理資料、不訓練模型。下個 Session 先建立及執行完整 EDA Notebook，再產出可重現 preprocessing 與共用切分。前次原始資料統計仍為歷史檢查結果；此次 CSV 被其他程序占用，未重新驗證雜湊。目錄尚未初始化 Git。

建議 commit message: docs: establish project workflow and preprocessing roadmap

## 2026-12-06｜階段 5：Git 初始化

WSL 存取遭拒（Wsl/E_ACCESSDENIED），改用 Windows Git 2.49.0，執行 git init -b main。建立 .gitignore 排除資料、面試 PDF、環境、模型與憑證。遠端同步須以實際 push 結果為準。本階段未更動原始資料或執行模型實驗。

Commit message: chore: initialize project repository

## 2026-12-06｜階段 5 補充：GitHub 同步驗證完成

使用者於 WSL 沿用既有 ED25519 SSH key，通過 GitHub CSIESGA 帳號驗證，將 origin 改為 SSH，執行 git push -u origin main 成功。git status 顯示 working tree clean，main 追蹤 origin/main；git rev-parse HEAD 與 git ls-remote origin refs/heads/main 均回傳 199d18b8b2df963db1af2e1a1990db675dd041cf。後續 Git 操作由使用者執行，AI 提供指令。原始資料未更動。

## 2026-12-06 Phase 1A — executed EDA

- Reviewed all four project documents and all three PDF pages (last page blank). Scope remains three-way classification and subsequent market analysis.
- Environment: Windows Python 3.13.2, pandas 2.2.3, sklearn 1.6.1; WSL/E_ACCESSDENIED. Created `.venv` with system packages; pip installation failed DNS. Executed actual notebook cells with IPython fallback, captured figures; disabled IPython history after initial readonly SQLite warning and reran successfully.
- Raw CSV SHA-256 unchanged (`cadf7575d2cee573f77d7293337d0bc989c67ab976753f70322d0fae5e8b507d`), UTF-8 fails, cp1252 succeeds, all rows have two fields. No blanks/missing/unknown labels.
- Counts: neutral 2879 (59.41%), positive 1363 (28.13%), negative 604 (12.46%). Median lexical token lengths: 22/25/23 respectively; overall median 23, p95 46, maximum 119. These are NOT BERT subword tokens.
- Financial terms include EUR (1414), net sales (246 bigrams); operating profit occurs for both negative (58) and positive (101), so context matters. No learned vocabulary used for model fitting.
- Exact same-label duplicates: 6 extra records. Exact text duplicates: 8 extra records. NFC/whitespace/casefold groups: 4838, 8 repeated groups, 2 label conflicts (IDs 79/80 and 789/790, neutral vs positive).
- Proposed (awaiting user decision): retain first same-label duplicate, exclude both conflicting groups, preserve financial language, stratify 70/15/15 seed 42; expected clean count 4836. No processed data/split produced yet. Near-duplicate paraphrases not established by exact normalization.
- Executed `.venv/Scripts/python.exe src/run_notebook.py notebooks/01_eda.ipynb` and `.venv/Scripts/python.exe -m unittest discover -s tests -v`; four tests passed. Seven plots saved in notebook. No Git staging/commit/push.

## 2026-12-06 Phase 1B — approved preprocessing and split

User approved Windows native development with `.venv` (WSL not required), minimal text cleaning, earliest same-label duplicate retained, all four conflicting rows excluded, stratified 70/15/15 seed 42. Model input retains case, punctuation, financial numbers and negation; normalized group hash is for leakage checks only.

Executed `python -m src.preprocessing` using `.venv`. Removed 6 duplicates and 4 conflicts; retained 4836 (positive 1361, neutral 2871, negative 604). Train 3385 (953/2009/423), validation 725 (204/431/90), test 726 (204/431/91), in positive/neutral/negative order. No normalized group or row ID overlap; raw SHA-256 unchanged. CSV output hashes and seed recorded in results/preprocessing_summary.json. Full source-row audit in ignored split_manifest.csv.

Executed `python -m unittest discover -s tests -v`: 9 tests passed, including byte-identical regeneration, preservation, class ratio, conflict removal and deliberate overlap rejection. Near-duplicate paraphrases not ruled out; no model fitted. No Git add/commit/push executed.


## 2026-12-06 Phase 2 — Model A executed

Reviewed project docs, all PDF pages, Phase 1 code and outputs. Nine regression tests passed before and after hybrid modular refactor; EDA outputs preserved, fixed split hashes unchanged. Added LF .gitattributes, protected row-level outputs. No new data split or Git writes.

Design: lexical tokenizer (casefold, financial numbers/punctuation, negation retained), smoothed TF-IDF, L2 normalization, multinomial lbfgs LR with L2 penalty. E00 training majority; E01/E02 C=1 and no weighting; E03 full 12-combination factorial grid. All fits train-only, select max validation macro-F1, ties first deterministic grid order; no validation refit. Lock/save before parsing test. One CPU thread for fitting and latency. Python 3.13.2, sklearn 1.6.1, joblib 1.4.2.

| ngram | C | weight | Val macro-F1 | Val accuracy | Val negative recall |
|---|---:|---|---:|---:|---:|
| [1, 1] | 0.1 | None | 0.4063 | 0.6593 | 0.0556 |
| [1, 1] | 0.1 | balanced | 0.6316 | 0.7131 | 0.5222 |
| [1, 1] | 1 | None | 0.6495 | 0.7586 | 0.3444 |
| [1, 1] | 1 | balanced | 0.7046 | 0.7586 | 0.6222 |
| [1, 1] | 10 | None | 0.6821 | 0.7614 | 0.4556 |
| [1, 1] | 10 | balanced | 0.7050 | 0.7614 | 0.5667 |
| [1, 2] | 0.1 | None | 0.3719 | 0.6441 | 0.0333 |
| [1, 2] | 0.1 | balanced | 0.6418 | 0.7255 | 0.5222 |
| [1, 2] | 1 | None | 0.6180 | 0.7434 | 0.3000 |
| [1, 2] | 1 | balanced | 0.7032 | 0.7655 | 0.5444 |
| [1, 2] | 10 | None | 0.6977 | 0.7766 | 0.4444 |
| [1, 2] | 10 | balanced | 0.7268 | 0.7821 | 0.5667 |

E00 validation macro-F1 0.2486; test 0.2483. Best (1,2), C=10, balanced: validation 0.7268; test accuracy 0.7617, macro-F1 0.7293, weighted-F1 0.7614. Test confusion rows negative/neutral/positive: [[61, 15, 15], [11, 359, 61], [7, 64, 133]]. Negative recall 0.6703. 173 errors; 125 between neutral and positive. High-confidence errors include implicit commercial benefits, uncertainty and mixed profit comparisons. Bigram alone hurts at default C; at C=10 balanced improves. Balanced improves negative recall across six matched pairs. Coefficients are associations, not causal effects. No test-based retuning.
Selected training 1.449s; pipeline 1207815 bytes; warm single-item CPU median 0.958ms, p95 1.428ms (726 samples; excludes loading/I/O). Timing machine-specific. Probabilities uncalibrated; possible near-duplicate paraphrases and external domain shift.

Executed python -m src.model_a.train, python -m src.utils.run_notebook notebooks/02_model_a.ipynb, python -m unittest discover -s tests -v (14 passed). Aggregate summary and notebook with plots tracked; pipeline/metadata and private row-level CSV ignored. Next: Model B, no implementation yet.

## 2026-12-06 Phase 3 checkpoint (blocked)
Frozen MiniLM, L2-normalized embeddings, CPU one thread, batch 32, six LR settings. B01 is grid index 2 (C=1, None), no duplicate fitting. Fixed hashes, raw source row/text/label alignment, manifest and group disjointness passed; existing 14 tests plus five new tests passed. Cache tests use a fake encoder only; no synthetic metrics presented as real. Local Python 3.13.2, Intel64; torch/transformers/sentence-transformers/huggingface_hub absent; no HF cache observed; nvidia-smi unavailable. pip install failed getaddrinfo 11001, explicit PyPI retry also failed. Training command stopped at import torch. PDF tools unavailable in this session; prior phase documented review of all three pages. No real extraction, training, latency, paired result, model files or revision. Notebook executed in blocked mode. No Git writes or historical changes. Pretraining overlap cannot be excluded.

Real encoder integration test added: skipped until dependencies and actual artifacts exist (19 passed, 1 skipped).

## 2026-12-06 Phase 3 actual experiment
User resolved dependencies and snapshot download; pooling legacy/new API compatibility fixed. Frozen CPU MiniLM revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41; torch 2.15.0+cpu, transformers 5.26.0, sentence-transformers 6.3.0. Fixed hashes and source alignment validated. First run produced all embeddings and locked predictions, then float32 histogram failed because output already unit-normalized by model's Normalize module. Histogram changed to float64; reran same predeclared grid using all three caches, no retuning.

| C | Weight | Validation Macro-F1 | Accuracy |
|---:|---|---:|---:|
| 0.1 | None | 0.610488 | 0.720000 |
| 0.1 | balanced | 0.706786 | 0.737931 |
| 1 | None | 0.706488 | 0.764138 |
| 1 | balanced | 0.739947 | 0.769655 |
| 10 | None | 0.729458 | 0.773793 |
| 10 | balanced | 0.727316 | 0.761379 |

Selected C=1 balanced; test macro-F1 0.726486, accuracy 0.734160, weighted-F1 0.737489; confusion [[82,5,4],[27,313,91],[14,52,138]]. Negative recall 0.901099. A/B paired 451/102/82/91; McNemar exact p=0.161122 (accuracy, not macro-F1). Extraction train/validation/test 38.435/8.273/8.945 s; selected LR 0.161 s; cold selected train compute 38.596 s; grid selection compute 47.780 s excluding loading and evaluation. CPU latency median/mean/p95 15.371/15.997/22.890 ms, 726 items, 10 warm-up, single thread. Encoder files 91,607,178 bytes, classifier 9,721 bytes. No truncation; max tokens 150/71/77. PCA first two axes 9.719% variance; exploratory only. General semantic similarity can remain high for negations, numeric magnitude, comparisons; domain errors remain. Pretraining overlap unknown; probability calibration not established. No historical data or Git changes.

Final verification: 20/20 tests passed (9.953 s), including actual frozen encoder and inference reload; Notebook executed with all three code cells and plotted outputs.

## 2026-12-06 Phase 4 implementation checkpoint (not completed)
Fixed raw/split/manifest hash and source alignment audit succeeded. Colab input contains train/validation and manifest (includes held-out row IDs/labels but no held-out text); test CSV and raw CSV excluded. Model C code and notebooks prepared; 25 local unit tests passed (2.995 s), including 20 prior tests and synthetic tiny BERT padding/forward/backprop/reload. Actual GPU tests, BERT tokenizer statistics, immutable revision, training, checkpoint and C evaluation pending. Local CPU torch 2.15.0+cpu, transformers 5.26.0; no CUDA. PDF could not be re-extracted with available local PDF libraries; prior phase documented PDF review. No Git writes. Primary loss explicitly approved: balanced class-weighted cross-entropy. No historical experiment artifacts changed.

## Phase 4 actual GPU and locked test evaluation (2026-12-06)
User Colab run: Tesla T4, FP16, revision 86b5e0934494bd15c9632b12f734a8a67f723594; train token median 28/p95 57/max 150; one truncated at 128. Three full epochs, validation macro-F1 0.775829/0.829317/0.838137; epoch 3 selected before test. GPU benchmark 3.72 s, train 63.35 s, validation 2.14 s, save 14.38 s, GPU wall 83.91 s, total 97.06 s. All returned artifact hashes matched; raw and splits verified. CPU test accuracy 0.847107, macro-F1 0.841932, weighted-F1 0.847915, negative recall 0.923077; confusion [[84,3,4],[13,369,49],[4,38,162]]. A/C discordant 37/99, exact p=1.026e-7; B/C 37/119, p=3.062e-11. All correct 437; all wrong 51; C-only 40. CPU median/mean/P95 104.69/112.52/184.32 ms, 726 single items, ten warmup, one thread; concurrent regression activity may influence timing. 26/26 tests passed including real checkpoint reload. No retuning or Git writes. Lexical subgroup flags exploratory and overlapping; not semantic annotations. Pretraining overlap unknown. Validation loss rises in epoch 3 despite macro-F1 improvement; one run only.

## 2026-12-06 Phase 5 implementation checkpoint (download pending)
- Research: https://arxiv.org/abs/1908.10063 ; https://huggingface.co/ProsusAI/finbert ; https://github.com/ProsusAI/finBERT ; https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news . Model card matches Araci research lineage, Reuters TRC2 domain adaptation and Financial PhraseBank sentiment fine-tuning. Exact checkpoint train membership unavailable; source corpus not locally available. No measured contamination ratio. Kaggle reference only.
- Fixed max length 512, no extra training, semantic mapping from both config maps (expected positive=0, negative=1, neutral=2). Download fails DNS 11001 in agent environment; user asked to run download command. No actual D metrics.
- 34 tests: 29 passed, 5 skipped (real weights unavailable), 5.840 s. All 26 prior regression tests passed; fixed data and A/B/C row alignment verified. No Git writes. PDF extraction unavailable locally (no pypdf/fitz/pdfplumber); prior review documented.

## Phase 5 actual run (2026-12-06)
Verified immutable revision 0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031 and local SHA-256 files, actual mapping positive=0 negative=1 neutral=2. 726 fixed test rows; accuracy .899449, macro-F1 .892972, weighted-F1 .900228, negative recall .967033; confusion [[88,3,0],[17,378,36],[2,15,187]]. C/D paired 598 both correct, 17 C only, 55 D only, 56 neither, exact p=8.14003e-6, agreement .895317. Contaminated reference benchmark only; no generalization claim. CPU median/mean/P95 87.715/92.933/136.426 ms, load including hashes 4.797s, throughput 10.760/sec; parameters 109484547; model files 438203128 bytes. No additional training; no retuning. 34 tests passed (7.709s) after shared integrity/paired refactor; notebook actual outputs persisted. Paper section 4.2 describes 3101 train samples, 20% test then 20% remaining validation, some CV; no exact published checkpoint membership verified. Author ZIP identified at https://huggingface.co/datasets/takala/financial_phrasebank/tree/main/data ; network-restricted user download requested. No overlap ratio yet. No Git writes.

## Phase 6A/B checkpoint (2026-12-06)
Research design approved: 400/30, headline only, 8 sectors/40 tickers, single ChatGPT and 15% random human audit plus all ambiguous. Source access and third-party transfer permission unverified; no unauthorized extraction or invented news. Existing 34 regression tests passed before implementation. Pilot prompt v1 draft, not yet validated. Original PhraseBank audit canceled; no measured overlap.

Final checkpoint verification: 42/42 tests passed (7.856 s), including synthetic annotation export/import/independent review/finalize and hash mismatch. Notebook three code cells executed in pending mode. Finnhub optional licensed API command not live-tested; manual collection template available.

Phase 6 Yahoo Finance update: user selected yfinance instead of Finnhub for the specified source. User-run yfinance 1.8.0 probe on 2026-12-06 returned 50/50 dated recent records each for AAPL/NVDA/JPM (150 raw, not deduplicated). Agent environment DNS failed. Added yahoo_collection.py with explicit permission gate and private snapshot/manifest output; two offline tests passed. Live bulk collection and rights confirmation pending.

Yahoo v1 actual collection: 40/40 snapshot hashes verified; 2000 raw, 1605 metadata/date eligible, 1400 distinct exact headlines; FNB 6 and OVV 7 before further dedup. Pilot: seed-42 candidate review pool 60 from high-availability tickers; 30 manually headline-screened records and provisional distinct event groups, no model predictions or labels. Frozen pilot-v1 and exported annotation batch. Formal 400 quota pending; no external scores.

Deadline revision approved by user: omit human verification, adjudication and kappa; ChatGPT-generated reference only. Frozen formal-v1 400 headlines, 50 per sector, 40 tickers with uneven within-sector quota based on availability; lexical relevance and lexical event proxy, not manually verified. Pilot excluded by exact normalized headline and URL, post-freeze lexical near-duplicate audit found zero at 0.92. Formal prompt v1 reused without human quality validation. Evaluation code prepared, real metrics pending.

Phase 6 actual evaluation complete: user supplied all 400 labels, validated exact IDs; positive/neutral/negative 152/152/96; ambiguous 231. A/B/C/D macro-F1 .365021/.573725/.562872/.598126; accuracy .4575/.5725/.5875/.615. D-C paired bootstrap CI [-.00857,.07988], exact McNemar p=.18485. No human validation, event dependency not resolved, no calibration training; no historical scores modified. See results/external/summary.json.

44/44 tests passed (7.908s). Added pairwise Holm-adjusted McNemar, calibration diagnostics and 50 all-model disagreements. Human verification canceled; cluster-aware inference and semantic event audit omitted. Reproduce: python -m src.external.fast_import; python -m src.external.fast_evaluate; python -m src.external.fast_analysis.
## Phase 7 checkpoint (2026-12-06)
- Actual input validation: 400 news IDs, 40 tickers, 8 sectors; four prediction tables matched exactly, probabilities valid. Timestamp range 2026-11-06T13:30:00Z to 2026-12-06T11:05:02Z.
- SPY Yahoo download failed with DNS resolution error; no live price results. 400 events per horizon status no_benchmark; zero eligible market groups, not zero returns. Notebook executed in blocked mode.
- Implemented collection cache, strict next-date alignment, adjusted returns, ticker-date aggregation, descriptive analysis, nominal Spearman/Kruskal/Mann-Whitney, rank-biserial effect, ticker-cluster bootstrap spread CI, Holm, sector summaries and plotting. Frozen cutoff; no market prediction claim. 55/55 tests passed in 7.637 s before calendar refinement.
## Phase 7 actual experiment (2026-12-06)
User-run download succeeded 41/41 including SPY, 25 observed sessions each, 2026-10-30 through 2026-12-04. All four prediction tables reused. Valid news 211/142/99; right censored 189/258/301; grouped 124/89/66. No missing endpoints. 96 tests, 11 nominal p<.05, 0 Holm p<.05. Model D 3D market-adjusted Spearman score rho=.285632, nominal p=.006661, Holm=.639475. D 3D adjusted means negative -1.483%, neutral .912%, positive .866%; spread 2.349 pp, bootstrap CI [-.314,4.735] pp. A negative n=2 per horizon, unstable. Industry descriptive only. No predictive or causal claims. JSON and figures generated from actual local cached data.

Final verification: 56/56 automated tests passed in 11.234 s; four notebook code cells executed with saved outputs, four public aggregate figures and one private scatter generated.

## Phase 8 implementation and direct verification (2026-12-06)
- User installed FastAPI 0.165.2, Uvicorn 0.55.0, HTTPX 0.29.0. No new research data or training. Local-only backend and frontend implemented with explicit routes, lazy registry, validated inputs, real inference and aggregate results. Offline API explorer avoids CDN.
- Direct model service example: "The company reported record profits and raised its annual revenue forecast." A/B/C/D all positive, P(positive) .558570/.957648/.989215/.953731; scores .503862/.949959/.983914/.933470; first inference ms 2.0578/30.2192/90.9881/94.2177; repeat ms 1.7712/15.1146/98.8631/93.4793, load_ms zero on repeats. Initial load ms 3185.52/11726.51/1091.27/1201.64. These are single observations.
- Direct results service verified internal 726, external 400, market 24 combinations, cleaned corpus 4836. JS syntax checks passed. First regression attempt ran 56 original tests successfully but demo import collided with tests/backend package; moved to tests/demo. Agent asyncio loop hangs on even a minimal sleep(0) under both Windows event loop policies, preventing TestClient/Uvicorn verification. Requested user-run startup and test suite. No claims of HTTP or browser verification until returned evidence.

Phase 8 regression rerun after test-package rename: all 56 original tests passed in 19.039 s (results/phase8_regression_log.txt). Eight new HTTP integration tests remain pending due to the agent asyncio hang. PDF re-read pending: pypdf unavailable and installation failed.

Final Phase 8 acceptance (2026-12-06): user-run full suite 64/64 passed in 35.573 s; all eight HTTP integration tests passed, including real A/B/C/D inference, probability validation, missing artifacts, private paths and static assets. Uvicorn startup and dashboard/API docs requests returned HTTP 200 in the user terminal. Agent browser observed populated dashboard, switched external/internal metrics (n=400/726), switched market horizon 3D to 5D (99 valid, 301 censored, 66 events), and clicked Analyze news; all four live result cards rendered positive with matching probabilities. Browser first load was slower (A/B/C/D 5.81/24.32/2.95/2.58 s); warm before interview. User-test first/repeat inference ms A 7.82/6.21, B 55.99/50.87, C 234.92/233.00, D 235.63/229.83. FutureWarning for MiniLM embedding dimension rename is nonfatal; favicon 404 is cosmetic. PDF re-read remains unverified because extraction dependency unavailable. No change to model research artifacts.

## Phase 9 (2026-12-06)
- pypdf successfully extracted all three original interview brief pages. PDF main submission; no page/time cap. Mapped requirements; explicit exploratory association rather than validated price prediction.
- Verified aggregate JSON: 4,846 raw / 4,836 cleaned, 3,385/725/726 splits; four internal/external model metrics; 400 external labels (231 ambiguous); 96 market tests (11 nominal / 0 Holm-significant); D 3D adjusted correlation and bootstrap interval consistent.
- Created editable PPTX and converted via LibreOffice to PDF; both 32 slides/pages, 8 native charts, 32 notes parts, ZIP integrity passed, GitHub link relationships verified, all 32 slides rendered and montage inspected. Not opened in PowerPoint itself. Three real screenshots supplied by user; one analyzer input only; no invented output. Reports, script, 43 Q&A, demo steps and mappings saved. No retraining, new market collection, or Git writes.
- Phase 8 tests remain the prior user-run 64/64 acceptance; Phase 9 report-only changes were not rerun as model tests.
