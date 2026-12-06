"""Freeze pilot/formal split before annotation; strict sector/ticker quotas."""
import argparse
import pandas as pd
from .config import *
from .preprocessing import clean
from .integrity import digest,write_new,save_json
def sample(frame):
    """Take 10 per ticker, then a disjoint random pilot from the remainder."""
    selected=[]
    for sector,tickers in UNIVERSE.items():
        for ticker in tickers:
            group=frame[frame.ticker.eq(ticker)].sort_values("news_id")
            if len(group)<10: raise ValueError(f"Insufficient candidates for {ticker}: {len(group)}/10")
            selected.extend(group.sample(n=10,random_state=SEED).index)
    formal=frame.loc[selected].sample(frac=1,random_state=SEED)
    remaining=frame.drop(selected).sort_values("news_id")
    if len(remaining)<PILOT_N: raise ValueError("Need 30 additional unique pilot candidates")
    pilot=remaining.sample(n=PILOT_N,random_state=SEED)
    return formal,pilot
def freeze(source,cutoff,version,pilot_only=False,pilot_manifest=None):
    source=Path(source); raw=pd.read_csv(source,dtype=str,keep_default_na=False)
    eligible,counts=clean(raw,cutoff)
    if pilot_only:
        if len(eligible)<PILOT_N: raise ValueError("Need 30 eligible pilot candidates")
        pilot=eligible.sort_values("news_id").sample(n=PILOT_N,random_state=SEED)
        splits=(("pilot",pilot),)
    elif pilot_manifest:
        import json
        from .integrity import verify
        from .preprocessing import normalize,SequenceMatcher
        pm=Path(pilot_manifest);m=json.loads(pm.read_text())
        pp=pm.parent/"pilot.csv";verify(pp,m["files"]["pilot.csv"])
        prior=pd.read_csv(pp,dtype=str)
        keys=list(prior.headline.map(normalize))
        eligible=eligible[~eligible.news_id.isin(prior.news_id)&~eligible.event_group_id.isin(prior.event_group_id)&~eligible.source_url.isin(prior.source_url)]
        eligible=eligible[~eligible.headline.map(lambda t:any(SequenceMatcher(None,normalize(t),k,autojunk=False).ratio()>=.92 for k in keys))]
        selected=[]
        for ts in UNIVERSE.values():
            for ticker in ts:
                g=eligible[eligible.ticker.eq(ticker)].sort_values("news_id")
                if len(g)<10: raise ValueError(f"Insufficient candidates for {ticker}: {len(g)}/10")
                selected.extend(g.sample(n=10,random_state=SEED).index)
        splits=(("formal",eligible.loc[selected].sample(frac=1,random_state=SEED)),)
    else:
        formal,pilot=sample(eligible);splits=(("formal",formal),("pilot",pilot))
    if not version.isascii() or not version.replace("-","").replace("_","").isalnum(): raise ValueError("Invalid version")
    out=DATA/"processed"/version
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    for name,frame in splits:
        write_new(out/f"{name}.csv",frame.to_csv(index=False))
    save_json(out/"manifest.json",dict(version=version,seed=SEED,cutoff=cutoff,source_sha256=digest(source),excluded=counts,eligible=len(eligible),pilot_manifest_sha256=digest(pilot_manifest) if pilot_manifest else None,files={name+".csv":digest(out/(name+".csv")) for name,_ in splits}))
    return out
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("source");parser.add_argument("cutoff");parser.add_argument("version")
    parser.add_argument("--pilot-only",action="store_true");parser.add_argument("--pilot-manifest")
    a=parser.parse_args();print(freeze(a.source,a.cutoff,a.version,a.pilot_only,a.pilot_manifest))
