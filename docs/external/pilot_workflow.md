# Phase 6A/B: approved workflow
- 400 headlines; eight sectors, five tickers each and ten unique stories per ticker; 30 independent pilot; seed 42; 30-day publication window. Universe is a provisional fixed list of companies across sizes, not a verified market-cap stratification; validate listings, industry classification and cap coverage before formal collection.
- Yahoo Finance is preferred. yfinance get_news returns latest items only, not guaranteed complete history; unofficial and personal-use limitation. No automated Yahoo collection without permission. Do not bypass restrictions. Finnhub company news is an alternative only if the applicable license permits research and transfer to the LLM; check source publisher rights. Publicly accessible does not automatically mean unrestricted. SEC filing titles are not interchangeable with news headlines. No paid service without approval.
- Sources: https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_news.html ; https://github.com/ranaroussi/yfinance ; https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html ; https://finnhub.io/docs/api ; https://asistdl.onlinelibrary.wiley.com/doi/abs/10.1002/asi.23062
- Collect eligible English headlines manually or from a permitted export. Keep exact title, source, target ticker identifiable in title, UTC publication/collection times, URL, source_basis, and explicit yes/no LLM transfer permission. Assign same event_group_id to syndicated or substantially same event stories, even across tickers. No predictions or sentiments when sampling. Do not include raw news or annotations in Git.
- Fill data/external/raw/candidates.csv. Separate pilot candidates can be collected first; target 40+ to allow filtering. Formal candidate pool should exceed 400 and supply 10+ eligible per ticker after pilot exclusions. If a quota is short, collect additional eligible candidates before freeze (no label-based fill). Near-duplicate ratio 0.92 is a conservative lexical heuristic, not proof of semantic independence.
- For alternate authorized Finnhub snapshots, collection.import_finnhub converts records; fill event_group_id after review. Optional user-run API command below; requires confirmed license and local token, no automatic retry or payment.
- Pilot: run from repo root (PowerShell):
  1. .\.venv\Scripts\python.exe -m src.external.collection
  2. .\.venv\Scripts\python.exe -m src.external.sampling data/external/raw/candidates.csv 2026-12-06T10:00:00Z pilot-v1 --pilot-only
  3. .\.venv\Scripts\python.exe -m src.external.annotation export data/external/annotations/pilot-v1 --dataset data/external/processed/pilot-v1/pilot.csv
  Replace cutoff with actual predeclared collection cutoff (UTC); never expand window after seeing labels.
  4. Start a clean ChatGPT conversation, paste prompt.md and attach batch_01.json. Disable browsing. Save returned raw JSON array as batch_01_output.json in annotation directory. No model predictions or answers in context.
  5. Write annotation_metadata.json using template in docs/external; use actual provider/model/date and unknown for inaccessible settings. Retain failed outputs privately, log retries; re-run entire affected batch unchanged.
  6. .\.venv\Scripts\python.exe -m src.external.annotation import data/external/annotations/pilot-v1
  7. .\.venv\Scripts\python.exe -m src.external.annotation review data/external/annotations/pilot-v1 --dataset data/external/processed/pilot-v1/pilot.csv --pilot
  8. Independently label all 30 in human_blind.csv before viewing LLM results. Keep header/IDs unchanged, fill notes. Then run:
     .\.venv\Scripts\python.exe -m src.external.annotation finalize data/external/annotations/pilot-v1
- Pilot review: inspect agreement, disagreement, ambiguous rules and output integrity. Revise guideline only on pilot and save new version; approve formal prompt before formal labeling. Formal freeze command uses --pilot-manifest data/external/processed/pilot-v1/manifest.json and a new version, removes pilot IDs/events/near duplicates. Export using --prompt path/to/approved_version.md. Formal review without --pilot selects 60 truly random rows plus every ambiguous row. Human labels override LLM labels; agreement computed only on random subset, difficult cases separately. No model predictions until final labels locked. LLM-only labels are not gold standard.
- Estimated 8 formal batches plus 1 pilot batch. No real data collected, no labels or external evaluation metrics until source and human work complete.

## Optional authorized API collection
Only when the actual plan and publisher terms permit the intended research and third-party LLM transfer, set FINNHUB_API_KEY in your local terminal (do not paste it into chat). Run:

    .\.venv\Scripts\python.exe -m src.external.collection --finnhub --start 2026-11-06 --end 2026-12-06 --output data/external/raw/finnhub-pilot --tickers AAPL JPM JNJ AMZN WMT XOM CAT META --basis "document actual authorization here" --permission-confirmed

The command has not been live-tested; it stops on API errors. Review candidates_for_review.csv, fill real company names and event_group_id, exclude titles with no identifiable focal company, copy permitted rows to candidates.csv. Do not set permission flag unless true. No API key is written to disk by the script.
