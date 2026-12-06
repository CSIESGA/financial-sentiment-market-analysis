# Live demo (3–5 min)
Run from repository root:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Before interview choose All models and analyze “The company reported record profits and raised its annual revenue forecast.” All four previously returned positive (Phase 8). Wait for first load; repeat and check load time is zero. This is an original example, not a collected headline.

- 0:00–0:30 Overview: explain 3,385 train, 4,836 cleaned, 400 external and 40 companies/8 sectors.
- 0:30–1:30 Analyzer: input the example, choose All models, click Analyze news, explain class probabilities, score and warm latency. Then try original mixed example “Revenue rose, but the company lowered its earnings forecast.” Read actual outputs without promising disagreement.
- 1:30–2:15 Benchmarks: select internal (726) then external (400); explain accuracy and macro-F1 and emphasize unverified labels.
- 2:15–3:30 Market: choose model D, horizon 3, market-adjusted. Show 142 valid, 258 censored, 89 groups, 0/96 corrected significance. Explain positive-negative spread, CI and correction.
- 3:30–4:00 Methodology: note no causation or validated stock forecast, show local API docs if asked.

If inference is slow, use aggregate views while waiting, mention lazy loading. If request fails, show actual screenshot and historical outputs, not invented real-time results. Do not restart a warm server unnecessarily.

Available screenshots: overview, analyzer input, D/3D adjusted market. Analyzer input screenshot does not show prediction output.
