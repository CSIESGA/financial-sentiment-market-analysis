"""Exploratory ticker-date analyses; nominal tests, Holm across all tests."""
import numpy as np
from scipy import stats
import pandas as pd

def analyze(df):
    results=[]
    for (model,horizon), x in df.groupby(["model","horizon"]):
        for outcome in ["stock_return","adjusted_return"]:
            y=x.dropna(subset=[outcome])
            groups={k:y.loc[y.label==k,outcome].to_numpy() for k in ["negative","neutral","positive"]}
            row=dict(model=model,horizon=int(horizon),outcome=outcome,n=len(y),classes={},tests={})
            for k,v in groups.items():
                row["classes"][k]=dict(n=len(v),mean=float(v.mean()) if len(v) else None,median=float(np.median(v)) if len(v) else None,std=float(v.std(ddof=1)) if len(v)>1 else None)
            for field in ["score","ordinal"]:
                if len(y)>=3 and y[field].nunique()>1 and y[outcome].nunique()>1:
                    r,p=stats.spearmanr(y[field],y[outcome])
                    row["tests"]["spearman_"+field]=dict(effect=float(r),p=float(p))
            if all(len(v)>=2 for v in groups.values()) and y[outcome].nunique()>1:
                h,p=stats.kruskal(*groups.values())
                row["tests"]["kruskal"]=dict(effect=max(0,float((h-2)/(len(y)-3))),p=float(p))
            a,b=groups["positive"],groups["negative"]
            if len(a)>=2 and len(b)>=2:
                u,p=stats.mannwhitneyu(a,b,alternative="two-sided")
                # Bootstrap whole ticker clusters, preserving within-ticker dependence.
                rng=np.random.default_rng(42)
                blocks=[(g.loc[g.label=="positive",outcome].to_numpy(),g.loc[g.label=="negative",outcome].to_numpy()) for _,g in y.groupby("ticker")]
                boot=[]
                for _ in range(1000):
                    ids=rng.integers(len(blocks),size=len(blocks))
                    aa=np.concatenate([blocks[i][0] for i in ids]); bb=np.concatenate([blocks[i][1] for i in ids])
                    if len(aa) and len(bb): boot.append(aa.mean()-bb.mean())
                row["tests"]["positive_negative"]=dict(effect=float(2*u/(len(a)*len(b))-1),p=float(p),mean_spread=float(a.mean()-b.mean()),ci95=np.quantile(boot,[.025,.975]).tolist() if len(boot)>=100 and len(blocks)>=2 else None)
            row["industries"]=[dict(sector=s,label=l,n=len(g),mean=float(g[outcome].mean())) for (s,l),g in y.groupby(["sector","label"])]
            results.append(row)
    tests=sorted([t for r in results for t in r["tests"].values()],key=lambda t:t["p"])
    running=0
    for i,t in enumerate(tests):
        running=max(running,min(1,(len(tests)-i)*t["p"]))
        t["p_holm"]=running
    return results
