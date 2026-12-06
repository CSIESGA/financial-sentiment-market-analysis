# 逐頁中文講稿

主簡報約 15 分鐘（含停頓及圖表解讀）；附錄僅供問答。

## 1. Cover（20 秒）

開場：我想知道金融文字能否轉成可量化訊號，而不是只追求模型分數。

轉場：接著看下一項研究證據與設計取捨。

## 2. A classification score is only the starting point（35 秒）

三個研究問題：文字表徵有何差異、模型遇到新新聞是否仍有效，以及情緒是否與未來報酬有關。最後再考量成本與部署。

轉場：接著看下一項研究證據與設計取捨。

## 3. A reproducible pipeline separates selection from evaluation（35 秒）

先清資料再固定切分，訓練和選模不碰測試集；外部評估使用共用參考標籤，市場研究再做時序對齊。

轉場：接著看下一項研究證據與設計取捨。

## 4. Neutral dominates the original corpus（40 秒）

原始資料4846筆；中立約59%，若只預測中立也能拿到很高表面accuracy。文字長度中位23個詞，95百分位46。

轉場：接著看下一項研究證據與設計取捨。

## 5. Minimal cleaning preserves financial meaning（40 秒）

將同文字同標籤重複刪掉6筆，兩組衝突標籤共4筆全部排除。模型輸入只正規化空白，偵測重複才用casefold等方式。

轉場：接著看下一項研究證據與設計取捨。

## 6. Four models isolate different representation choices（50 秒）

A是詞彙稀疏向量，B固定語意encoder只訓練LR，C整個BERT與分類頭更新，D是金融專用已訓練分類器。B與C不是完全受控比較，因預訓練不同。

轉場：接著看下一項研究證據與設計取捨。

## 7. Validation chooses hyperparameters, not the test set（45 秒）

A共12組grid，選bigram加unigram、C=10、balanced；B六組選C=1 balanced。C使用加權交叉熵，三個epoch以validation macro-F1選第三輪。

轉場：接著看下一項研究證據與設計取捨。

## 8. Fine-tuned BERT leads the fair internal comparison（45 秒）

C的macro-F1 .842優於A .729與B .726。D表面最高但可能訓練資料重疊，不能當公平冠軍。多數類baseline macro-F1 .248。

轉場：接著看下一項研究證據與設計取捨。

## 9. Fine-tuning improves minority-class recognition（45 秒）

A負向recall較低，B對負向很敏感但也會把中立、正向搞混。C的負向recall 92.3%。每列是真實、每欄是預測；D僅參考。

轉場：接著看下一項研究證據與設計取捨。

## 10. External data tests behavior beyond the training corpus（45 秒）

每個產業50則，先凍結400筆，無模型分數抽樣。標註是ChatGPT生成，231則有歧義，未做人工驗證或一致性。

轉場：接著看下一項研究證據與設計取捨。

## 11. All models lose macro-F1 outside the original corpus（55 秒）

所有模型外部都降分；A跌最明顯，B外部macro-F1略高於C。D最高但與C差異未顯著：配對bootstrap區間跨0。

轉場：接著看下一項研究證據與設計取捨。

## 12. Lexical features over-predict neutral on external headlines（40 秒）

A外部負向recall只有11.46%，中立91.45%，呈現中立偏誤；語意模型可能處理措辭變化，但金融比較、否定、混合情緒仍難。不能把LLM偏差當客觀錯誤。

轉場：接著看下一項研究證據與設計取捨。

## 13. Deployment choices trade performance against inference cost（40 秒）

A不到1ms且很小，B約15ms；C與D較慢。不同歷史跑次可能有硬體差異，不混入dashboard單次量測。用途依延遲、準確、風險取捨。

轉場：接著看下一項研究證據與設計取捨。

## 14. Market analysis uses strictly future trading sessions（45 秒）

新聞發布日後第一個交易日收盤當entry，再往後1/3/5交易日收盤。避開同日價格反應及前視；代價是忽略即時反應。

轉場：接著看下一項研究證據與設計取捨。

## 15. Continuous sentiment preserves probability information（45 秒）

情緒score是正向機率減負向機率，介於負一正一。報酬用exit除entry減一；扣SPY同期報酬以去除部分大盤共同變動。相同ticker date取平均避免重複計數。

轉場：接著看下一項研究證據與設計取捨。

## 16. Longer horizons sharply reduce usable observations（40 秒）

1天211筆有效新聞，3天142，5天99；同ticker-date聚合後分別124、89、66組。近期新聞缺未來收盤價，不能補零。

轉場：接著看下一項研究證據與設計取捨。

## 17. Multiple testing is central to the research design（55 秒）

Spearman看單調關聯，KW看三組分布差異，MWU看正負向排序差異。ticker cluster重抽公司、保留公司內事件；Holm控制family-wise error。名目檢定仍有事件相依限制。

轉場：接著看下一項研究證據與設計取捨。

## 18. FinBERT shows an exploratory 3-day association（55 秒）

D三天adjusted負向平均-1.48%、中立0.91%、正向0.87%，不是單調類別平均。正負差2.35個百分點，但cluster bootstrap區間跨0。

轉場：接著看下一項研究證據與設計取捨。

## 19. No association survives multiplicity correction（50 秒）

96組中11組原始p小於.05，但Holm校正後0組。D 3天adjusted rho=.286、p=.0067、校正p=.6395。這是探索結果，不能當作交易預測。

轉場：接著看下一項研究證據與設計取捨。

## 20. Effects vary across models, sectors and horizons（40 秒）

不同模型和horizon的相關係數不一致；A負向事件每個horizon僅2組，非常不穩定。產業圖只能作描述性比較，不做推論排名。

轉場：接著看下一項研究證據與設計取捨。

## 21. FinSent makes research results inspectable（35 秒）

這是研究系統，不是券商交易工具。可以輸入自訂新聞，切換四模型與內外部基準，再查看報酬、統計和限制。

轉場：接著看下一項研究證據與設計取捨。

## 22. Local architecture isolates models and private data（40 秒）

瀏覽器透過FastAPI路由及Pydantic驗證，model service延遲載入且cache模型，results service只提供聚合JSON。64項測試由使用者執行通過。

轉場：接著看下一項研究證據與設計取捨。

## 23. The next study must address labels, time and dependence（45 秒）

下一步先用多人標註與一致性，擴大不同時間與產業，做time split、模型校正與金融領域fine-tuning，最後以更嚴謹event study與out-of-sample檢驗預測。

轉場：接著看下一項研究證據與設計取捨。

## 24. Three lessons from the end-to-end PoC（40 秒）

結論：C在公平內部比較領先，但外部降分明顯；D與B在效能和成本各有特色；市場證據未通過Holm校正。FinSent讓整套研究可重現及展示。

轉場：接著看下一項研究證據與設計取捨。

## 25. Appendix · exact held-out model metrics（備用 ）

備用：可以解釋weighted F1按照類別support加權，macro F1三類等權。

轉場：接著看下一項研究證據與設計取捨。

## 26. Appendix · internal class metrics（備用 ）

備用：各類precision代表預測該類的正確比例，recall是真實該類被找回的比例，F1是調和平均。

轉場：接著看下一項研究證據與設計取捨。

## 27. Appendix · external class metrics（備用 ）

備用：各類precision代表預測該類的正確比例，recall是真實該類被找回的比例，F1是調和平均。

轉場：接著看下一項研究證據與設計取捨。

## 28. Appendix · BERT training configuration（備用 ）

備用：batch16、eval32、三輪、learning rate 2e-5、weight decay .01、warmup .1、gradient clipping 1、FP16。

轉場：接著看下一項研究證據與設計取捨。

## 29. Appendix · market results by industry（備用 ）

備用：產業分組樣本太少，缺失類別不補0；不得挑最好產業當作因果或預測結果。

轉場：接著看下一項研究證據與設計取捨。

## 30. Appendix · reproducibility and references（備用 ）

備用：模型及資料來源、可重現流程；GitHub若private要確認面試官存取權，不自行調整。

轉場：接著看下一項研究證據與設計取捨。

## 31. Appendix · FinSent live analyzer input（備用 ）

備用：展示本機畫面；輸入表單本身並不代表已完成即時推論。

轉場：接著看下一項研究證據與設計取捨。

## 32. Appendix · FinSent market dashboard（備用 ）

備用：展示本機畫面；輸入表單本身並不代表已完成即時推論。

轉場：接著看下一項研究證據與設計取捨。

## 5 分鐘精簡版
1–3（35秒）：問題與架構。4–7（55秒）：清理、切分與模型。8–13（75秒）：C公平內部領先、外部降分、LLM標註限制及成本。14–19（90秒）：事件對齊、連續分數、統計校正，0/96。20–23（45秒）：本機系統、限制、結論。