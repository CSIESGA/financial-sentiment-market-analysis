"""Yahoo Finance candidate snapshot collector; no sentiment-based selection."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from .config import UNIVERSE, DATA
from .collection import FIELDS

def convert(records, ticker, sector, collected, basis):
    """Map current Yahoo response to review rows; skip incomplete metadata."""
    rows = []
    for item in records:
        c = item.get("content") or {}
        title = c.get("title")
        date = c.get("pubDate")
        publisher = (c.get("provider") or {}).get("displayName")
        url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
        if not all((title, date, publisher, url)):
            continue
        try:
            published = datetime.fromisoformat(date.replace("Z", "+00:00"))
        except ValueError:
            continue
        if published.tzinfo is None or not collected-timedelta(days=30) <= published <= collected:
            continue
        rows.append(dict(headline=title,ticker=ticker,company_name=ticker,sector=sector,publisher=publisher,
            published_at_utc=published.astimezone(timezone.utc).isoformat(),collected_at_utc=collected.isoformat(),
            source_url=url,event_group_id="",source_basis=basis,llm_transfer_allowed="yes"))
    return rows

def collect(output, basis, permission, count=50, tickers=None):
    if not permission or not basis.strip():
        raise ValueError("Confirm research collection and LLM transfer permission before collection.")
    import yfinance as yf
    universe={t:s for s,ts in UNIVERSE.items() for t in ts}
    tickers=tickers or list(universe)
    if not set(tickers)<=set(universe) or not 1<=count<=50:
        raise ValueError("Invalid ticker or count")
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    stats=[]
    with (output/"candidates_for_review.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
        for ticker in tickers:
            records=yf.Ticker(ticker).get_news(count=count)
            now=datetime.now(timezone.utc)
            path=output/(ticker+".json")
            path.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
            rows=convert(records,ticker,universe[ticker],now,basis)
            writer.writerows(rows);f.flush()
            stats.append(dict(ticker=ticker,returned=len(records),eligible_metadata=len(rows),collected_at_utc=now.isoformat(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            (output/"collection_manifest.json").write_text(json.dumps(dict(provider="Yahoo Finance",yfinance_version=yf.__version__,requested_count=count,records=stats),indent=2),encoding="utf-8")
            print(ticker,len(records),len(rows),flush=True)
            time.sleep(2)
    print("Saved",output,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True)
    p.add_argument("--basis",required=True)
    p.add_argument("--permission-confirmed",action="store_true")
    p.add_argument("--count",type=int,default=50)
    p.add_argument("--tickers",nargs="+")
    args=p.parse_args()
    collect(args.output,args.basis,args.permission_confirmed,args.count,args.tickers)
