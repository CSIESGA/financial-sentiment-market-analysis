# Interview Q&A — FinSent

## Data and experimental design
1. **為何做 EDA？** 先找類別不平衡、重複、長度與缺失，才能制定清理與訓練策略，避免用模型結果倒推資料規則。
2. **Data leakage 如何避免？** 先依正規化文字分組去重，固定互斥切分；TF-IDF、LR只用train，validation選參數，test鎖定後才評估。近似改寫仍有風險。
3. **為何保留數字與否定？** 財務數字大小、符號與 not、decline 等詞可能改變投資語境；過度清理會損失訊息。
4. **為何 stratify？** 讓三類比例在各split接近，降低少數類樣本分配波動；不表示時間泛化已證實。
5. **為何 seed 42？** 固定抽樣程序便於重現；不是最佳種子，也不代表結果沒有隨機性。
6. **如何處理類別不平衡？** balanced權重與類別頻率成反比，使少數類錯誤的loss較大；需看precision/recall取捨而非只追求recall。

## Models
7. **TF-IDF 是什麼？** TF衡量詞在文件內出現程度，IDF降低常見詞權重；每則新聞變成稀疏向量。只能捕捉詞彙與局部n-gram。
8. **Logistic Regression 為何可分類？** 線性分數經softmax轉成三類機率，訓練最小化交叉熵與正則化；分類不需要假設目標為連續值。
9. **C 是哪個超參數？** LR中正則化強度的倒數，C越大懲罰越弱；TF-IDF的ngram range是不同超參數。
10. **MiniLM frozen 是什麼？** encoder不更新權重；只訓練LR，減少計算成本及過擬合風險。
11. **Mean pooling 與 masking？** 對非padding token向量平均；padding不應影響句向量。L2正規化使向量長度一致。
12. **Embedding cache 用途？** 同一凍結模型、revision、split hash和encoder設定重用向量，避免每次LR grid都跑Transformer。
13. **BERT 如何產生分類？** tokenizer產生subword IDs與attention mask，雙向encoder取得語境表示，CLS經pooler及分類頭形成logits，softmax得到機率。
14. **Full fine-tuning 與 frozen 差異？** C更新整個encoder與分類頭；B固定encoder。兩者也有不同預訓練模型，不能把所有差距歸因於fine-tuning。
15. **Weighted cross entropy？** -w_y log p_y，真實類別權重提高少數類損失貢獻，影響梯度。
16. **如何選 checkpoint？** 每epoch看validation macro-F1，第3輪最高，鎖定後才評估test。避免test參與選模。
17. **FinBERT 為何不公平？** 金融領域預訓練且分類器用Financial PhraseBank訓練，與Kaggle語料可能重疊；未量化實際重疊。
18. **為什麼不是直接用 FinBERT？** 比較通用、傳統和金融專用模型的取捨；D可當外部參考，但不是內部公平冠軍。

## Evaluation
19. **Macro-F1 是什麼？** 各類F1=(2PR)/(P+R)，再做三類等權平均。相比accuracy不讓多數類支配。
20. **Weighted F1？** 各類F1按support加權；不等於macro-F1，通常較反映多數類。
21. **Confusion matrix 如何看？** 列是真實參考、欄是預測，對角線正確，非對角可找特定混淆。A外部傾向neutral。
22. **何謂 domain shift？** 來源、時間、字詞、類別先驗或標註定義改變；觀測到降分，無法完全隔離這些原因。
23. **LLM標註限制？** ChatGPT參考非人工ground truth，231筆有歧義；未測人工一致性，也可能共享偏見。
24. **D是否顯著優於C？** 外部D-C macro-F1配對bootstrap CI跨0（-.0086至.0799）；McNemar accuracy p=.185，不能宣稱差異顯著。
25. **McNemar為何使用paired？** 同新聞由兩模型預測，關心一對一正確結果不一致數量；不直接檢定macro-F1。
26. **概率能否當可信度？** 未做calibration，softmax不一定代表真實正確率。未來用獨立validation做temperature scaling與可靠度圖。

## Market analysis
27. **連續情緒指標？** P(positive)-P(negative)，介於-1至1；保留正負方向強度，不代表已校正的真實情緒。
28. **Event alignment 為何嚴格？** 將發布時間轉Eastern date，以嚴格晚於當日的下一交易日收盤作entry；排除可能同日反應，避免使用發布前價格。
29. **為何扣SPY？** 同entry/exit扣掉大盤報酬，減少共同市場變動；不是完整因子模型，不能消除所有混雜。
30. **Right censoring？** 觀測期截止前尚無exit價格，排除該horizon，不能填0；長horizon樣本減少且可能選擇偏差。
31. **Spearman correlation？** 對rank衡量單調關聯；不假設線性關係，但名目p仍受事件相依及ties影響。
32. **Kruskal-Wallis？** 三組rank分布是否存在差異；並非一般情況下直接檢定平均數不同。
33. **Mann-Whitney U？** 對正負組rank比較，可描述隨機抽取正向值高於負向值的傾向；不代表平均差或因果。
34. **Ticker cluster bootstrap？** 重抽ticker並保留公司內所有事件，估計正負平均報酬差的抽樣變異；不同公司仍可能有市場共變。
35. **Holm correction？** 將p排序，依次按尚未檢定數量調整並保持單調性，控制family-wise error rate。96組0顯著。
36. **p-value 與confidence interval？** p是虛無假設及模型假設成立時取得同等或更極端統計量的機率；CI是長期覆蓋率概念，不是固定參數95%概率。
37. **為何不能說沒有效果？** 未拒絕虛無假設不是證明零效果，樣本少、依賴及多重檢定降低power；需要獨立更大樣本。
38. **如何改進預測？** 先定義前瞻預測任務、time split與簡單baseline，避免資料洩漏，評估out-of-sample、交易成本及風險；目前只做關聯。

## Engineering
39. **FastAPI 架構？** Router接收HTTP，Pydantic驗證，model service統一推論，results service讀聚合JSON，frontend呈現。
40. **Lazy loading 與cache？** 首次請求載入模型，後續重用已載入instance；暖機避免面試時初次載入延遲。
41. **資料隔離？** 只提供指定路由及靜態前端，未掛載原始/私人資料目錄；模型權重與row-level預測不公開。
42. **為什麼不能稱 production-ready？** local PoC已驗證64測試，仍需授權、身份驗證、監控、負載測試、校正與部署安全設計。
43. **實務選哪個模型？** A適合低成本初篩，B較平衡，C/D較強語境；依新的人類驗證與硬體一致benchmark決定，不能用現有分數直接宣稱最佳產品。
