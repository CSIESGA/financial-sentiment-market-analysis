"""Import authorized/manual candidate records; no unauthorized network access."""
import csv
from pathlib import Path
from .config import DATA,UNIVERSE
FIELDS=("headline","ticker","company_name","sector","publisher","published_at_utc","collected_at_utc","source_url","event_group_id","source_basis","llm_transfer_allowed")
def templates():
    directory=DATA/"raw"
    directory.mkdir(parents=True,exist_ok=True)
    for name,fields,rows in [
        ("candidates.csv",FIELDS,[]),
        ("universe.csv",("ticker","sector"),[(t,s) for s,ts in UNIVERSE.items() for t in ts])]:
        path=directory/name
        if not path.exists():
            with path.open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.writer(f);w.writerow(fields);w.writerows(rows)
def import_finnhub(snapshot, ticker, company_name, sector, collected, basis, transfer_allowed=False):
    """Convert an authorized saved company-news API response; event grouping still requires review."""
    import json
    from datetime import datetime,timezone
    if not transfer_allowed or not basis.strip(): raise ValueError("Confirm permission for research and LLM transfer first")
    if ticker not in UNIVERSE.get(sector,()): raise ValueError("Ticker/sector mismatch")
    records=json.loads(Path(snapshot).read_text(encoding="utf-8-sig"))
    if not isinstance(records,list): raise ValueError("Expected API news list")
    return [dict(headline=r["headline"],ticker=ticker,company_name=company_name,sector=sector,publisher=r["source"],published_at_utc=datetime.fromtimestamp(r["datetime"],timezone.utc).isoformat(),collected_at_utc=collected,source_url=r["url"],event_group_id="",source_basis=basis,llm_transfer_allowed="yes") for r in records]

def download_finnhub(start,end,output,basis,tickers,permission=False):
    """Optional user-run licensed API collection; never retry access or rate-limit errors."""
    import os,json,time
    from urllib.request import Request,urlopen
    from urllib.parse import urlencode
    from datetime import datetime,timezone,date
    if not permission or not basis.strip(): raise ValueError("Explicit research and LLM-transfer permission required")
    if date.fromisoformat(start)>date.fromisoformat(end): raise ValueError("Invalid date range")
    token=os.environ.get("FINNHUB_API_KEY")
    if not token: raise ValueError("Set FINNHUB_API_KEY locally")
    universe={t:s for s,ts in UNIVERSE.items() for t in ts}
    if not tickers or not set(tickers)<=set(universe): raise ValueError("Unknown ticker")
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for ticker in tickers:
        query=urlencode({"symbol":ticker,"from":start,"to":end})
        req=Request("https://finnhub.io/api/v1/company-news?"+query,headers={"X-Finnhub-Token":token})
        with urlopen(req,timeout=30) as response: data=json.load(response)
        path=output/(ticker+".json")
        path.write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
        rows.extend(import_finnhub(path,ticker,ticker,universe[ticker],datetime.now(timezone.utc).isoformat(),basis,True))
        time.sleep(1.2)
    with (output/"candidates_for_review.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
    return len(rows)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--finnhub",action="store_true");p.add_argument("--start");p.add_argument("--end");p.add_argument("--output");p.add_argument("--basis",default="");p.add_argument("--tickers",nargs="+");p.add_argument("--permission-confirmed",action="store_true")
    a=p.parse_args()
    if a.finnhub: print(download_finnhub(a.start,a.end,a.output,a.basis,a.tickers or [t for ts in UNIVERSE.values() for t in ts],a.permission_confirmed))
    else:templates()
