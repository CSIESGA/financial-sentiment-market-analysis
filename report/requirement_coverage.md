# Interview requirements coverage
Source: Data Scientist Intern 2nd Round 1.pdf, pages 1–3, parsed 2026-12-06.

| Requirement | Evidence in deck | Status |
|---|---|---|
| Project explanation, design choices and improvements (p1) | 2–7, 23–24 | Covered |
| Kaggle three-class model training, preparation and detailed process (p1) | 4–9, 25–28; notebooks 01–05 | Covered |
| Predict recent Yahoo Finance headlines (p1) | 10–12; 400 headline inference, notebook 06 | Covered |
| Compare sentiment with stock/index return (p1) | 14–20, 29; notebook 07 | Covered as association study, not validated stock-price prediction |
| Actual stock prediction result (p1) | 18–20, 23–24 | No predictive model was trained; exploratory actual forward-return comparison, no reliable predictive claim. Future work: prospective prediction. |
| Continuous score (optional, p2) | 15 | Implemented |
| Generalization (optional, p2) | 10–12, 23 | Implemented external evaluation, limited by LLM annotation |
| Financial platform practice (optional, p2) | 21–23; dashboard appendix | Local PoC; limitations and future directions |
| PDF main submission; optional GitHub/notebook (p2) | PDF and repository link | PDF produced from final deck; check file before sending |
| Short research abstract in email (p2) | Suggested abstract below | User sends; not sent |
| Clear reasoning, failure and interpretation (p2) | 2–24 | Explicit no-significance conclusion |
| Length/time | No specification found | Main 24 slides; appendix 8, use 15-minute script or 5-minute summary |

Suggested email abstract:
This project compares four financial-news sentiment classifiers using a controlled internal benchmark and 400 recent Yahoo Finance headlines. Fine-tuned BERT leads the fair internal comparison, while all models degrade on external reference labels. I further examine continuous sentiment and subsequent market-adjusted returns across 40 companies. None of 96 exploratory tests remains significant after Holm correction. The study emphasizes reproducible evaluation, limitations, and a local dashboard for inspecting model predictions and market associations.
