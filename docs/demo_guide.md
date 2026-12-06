# FinSent interview demo (3–5 minutes)

## Before the interview
Install requirements-demo.txt in the existing venv while online. Confirm local model artifacts and aggregate JSON exist. Launch from root:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Warm the four models with the original positive example before presenting. No network should be needed. Confirm /docs and all sections load. Run the full unittest suite beforehand.

## 0:00–0:40 — Research overview
Explain the 4,846 original and 4,836 retained headlines, fixed train/validation/test, four models, 400 external headlines, 40 companies and eight sectors. Walk through the pipeline.

## 0:40–1:40 — Analyzer
Choose All Models, click Analyze. Explain named probabilities, score P(positive) minus P(negative), first load versus repeat inference, and the difference between lexical and contextual models. Try neutral or negative original examples. Outputs are uncalibrated, not financial advice.

## 1:40–2:40 — Model performance
Switch Internal / External. Explain macro-F1, class imbalance, confusion matrices, CPU latency and artifact sizes. Internal D is reference-only because of possible training overlap. External labels are ChatGPT-generated and not manually verified; D's numerical lead is not conclusive.

## 2:40–3:40 — Market dashboard
Choose D / 3D / Market-adjusted. Show valid vs right-censored news, ticker-date groups, spread CI, Spearman rho .2856, nominal p .0067 and Holm p .6395. Switch horizon and return type. Explain SPY subtraction and that none of 96 tests survived Holm correction.

## 3:40–4:30 — Methods and engineering
Describe conservative next-session alignment, no look-ahead for entry, missing endpoints, clustering and dependence, fixed splits and no test tuning. Show /docs if asked about FastAPI. Emphasize no reliable predictive or causal conclusion.

## Troubleshooting
If a model fails, check the local server logs and artifact availability; use a working model to demonstrate while fixing the missing checkpoint. Do not present simulated outputs. If API startup fails, run the command from root and inspect terminal errors. User terminal passed all 64 tests and browser live inference was verified. Warm all models before the interview.
