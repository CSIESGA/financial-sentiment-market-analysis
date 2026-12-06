"""Join existing predictions, align events, aggregate and export public summaries."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from .price_collection import NEWS, ROOT
from .event_alignment import align, trading_sessions
from .return_calculation import returns
from .statistical_analysis import analyze
from .visualization import plot

OUT=ROOT.parent
LABELS={"negative":-1,"neutral":0,"positive":1}

def merge_predictions(news, pred):
    if news.news_id.duplicated().any() or pred.row_id.duplicated().any() or set(news.news_id)!=set(pred.row_id):
        raise ValueError("Prediction IDs do not match news IDs exactly")
    p=pred[["p_negative","p_neutral","p_positive"]]
    if not np.isfinite(p).all().all() or not p.ge(0).all().all() or not np.allclose(p.sum(axis=1),1,atol=1e-5):
        raise ValueError("Invalid probabilities")
    if not pred.prediction.isin(LABELS).all(): raise ValueError("Invalid labels")
    return news.merge(pred,left_on="news_id",right_on="row_id",validate="one_to_one")

def run():
    news=pd.read_csv(NEWS)
    if news[["news_id","ticker","sector","published_at_utc"]].isna().any().any(): raise ValueError("Missing event metadata")
    dates=pd.to_datetime(news.published_at_utc,utc=True)
    models={m:merge_predictions(news,pd.read_csv(f"results/external/private/{m}.csv")) for m in "abcd"}
    manifest_path=ROOT/"prices_manifest.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    prices={}
    for ticker,meta in manifest.get("coverage",{}).items():
        if "file" in meta:
            frame=pd.read_csv(ROOT/meta["file"],dtype={"date":str})
            if frame.date.duplicated().any(): raise ValueError("Duplicate price dates")
            prices[ticker]=dict(zip(frame.date,frame.Close))
    benchmark=prices.get("SPY",{})
    sessions=trading_sessions(manifest["start"],manifest["end_exclusive"]) if benchmark else []
    external=json.loads(Path("results/external/summary.json").read_text(encoding="utf-8"))
    summary=dict(status="complete" if sessions else "blocked_no_benchmark",news_count=len(news),ticker_count=news.ticker.nunique(),sector_count=news.sector.nunique(),publication_range=[dates.min().isoformat(),dates.max().isoformat()],price_coverage={k:{a:b for a,b in v.items() if a not in ("file","error")} for k,v in manifest.get("coverage",{}).items()},available_tickers=len(prices),missing_tickers=sorted(set(news.ticker)-set(prices)),classification_reference=external["reference"],classification={m:{k:v["full"][k] for k in ["accuracy","macro_f1"]} for m,v in external["models"].items()},distribution={m:x.prediction.value_counts().to_dict() for m,x in models.items()},limitations=["Next Eastern trading date close; misses immediate response", "Frozen weekday calendar Oct 30-Dec 6 2026 excludes Thanksgiving; next-day rule handles early close; missing benchmark endpoints excluded", "Ticker-date groups reduce duplicate outcomes; overlapping horizons and cross-ticker dependence remain", "Nominal p-values assume independence; Holm controls multiplicity, not dependence", "Ticker-cluster bootstrap CI is exploratory", "Adjusted closes are retrospective total-return proxies", "No causality or predictive-performance claim", "ChatGPT reference labels have no human verification"])
    rows=[]
    for m,x in models.items():
        for r in x.itertuples():
            entry=align(r.published_at_utc,sessions)
            for h in [1,3,5]:
                ret=returns(prices.get(r.ticker,{}),benchmark,sessions,entry,h) if sessions else dict(stock_return=None,benchmark_return=None,adjusted_return=None,status="no_benchmark")
                rows.append(dict(news_id=r.news_id,model=m,ticker=r.ticker,sector=r.sector,entry=entry,horizon=h,label=r.prediction,ordinal=LABELS[r.prediction],score=r.p_positive-r.p_negative,**ret))
    detail=pd.DataFrame(rows)
    ROOT.mkdir(parents=True,exist_ok=True)
    detail.to_csv(ROOT/"events.csv",index=False)
    summary["event_status"]={str(h):g.status.value_counts().to_dict() for h,g in detail[detail.model=="a"].groupby("horizon")}
    valid=detail[detail.status=="valid"].copy()
    groups=valid.groupby(["model","ticker","sector","entry","horizon"],as_index=False).agg(score=("score","mean"),ordinal=("ordinal","mean"),stock_return=("stock_return","first"),adjusted_return=("adjusted_return","first"),benchmark_return=("benchmark_return","first"),news_count=("news_id","size"))
    # Majority direction by mean signed hard label; ties are neutral.
    groups["label"]=groups.ordinal.map(lambda x:"positive" if x>0 else "negative" if x<0 else "neutral")
    groups["ordinal"]=groups.label.map(LABELS)
    groups.to_csv(ROOT/"ticker_date.csv",index=False)
    stats=analyze(groups)
    summary["group_counts"]={str(h):int(len(g)) for h,g in groups[groups.model=="a"].groupby("horizon")}
    for h in [1,3,5]: summary["group_counts"].setdefault(str(h),0)
    summary["market_results"]=stats
    summary["price_snapshot"]={k:manifest.get(k) for k in ["downloaded_at_utc","start","end_exclusive","adjustment"]}
    tests=[t for r in stats for t in r["tests"].values()]
    summary["multiple_testing"]={"method":"Holm","alpha":0.05,"tested":len(tests),"nominal_significant":sum(t["p"]<.05 for t in tests),"holm_significant":sum(t["p_holm"]<.05 for t in tests)}
    summary["limitations"].append("Model A negative groups n=2 per horizon; estimates and bootstrap intervals especially unstable")
    for name,content in [("summary.json",summary),("statistical_results.json",stats)]:
        (OUT/name).write_text(json.dumps(content,indent=2,allow_nan=False,default=lambda x:x.item()),encoding="utf-8")
    if len(groups): plot(groups,stats,OUT/"figures")
    print(json.dumps({k:summary[k] for k in ["status","news_count","event_status","group_counts"]},indent=2))
    return summary

if __name__=="__main__": run()

