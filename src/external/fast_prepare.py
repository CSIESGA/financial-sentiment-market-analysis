"""Deadline-adjusted sector-balanced external sample, with lexical focal-company screening."""
import re,json,hashlib
from pathlib import Path
import pandas as pd
from .config import DATA,UNIVERSE,SEED
from .preprocessing import clean,normalize
from .integrity import digest,verify,save_json,write_new
from .annotation import export
ALIASES=["Apple","Microsoft","Nvidia","AMD|Advanced Micro Devices","Axcelis","JPMorgan|JP Morgan|J[.]P[.] Morgan","Bank of America","Goldman Sachs","Ally Financial","F[.]N[.]B[.]|FNB","UnitedHealth","Johnson & Johnson|J&J","Pfizer","Incyte","Hims","Amazon","Tesla","Home Depot","Etsy","Crocs","Walmart","Costco","Procter & Gamble|P&G","Pilgrim.s Pride","Flowers Foods","Exxon","Chevron","ConocoPhillips","Ovintiv","Magnolia Oil","Caterpillar","GE Aerospace|General Electric","Honeywell","Comfort Systems","Matson","Alphabet|Google","Meta Platforms|Meta","Netflix","Trade Desk","Yelp"]
def main():
    base=DATA/"raw/yahoo-v1";source=base/"candidates_for_review.csv"
    f=pd.read_csv(source,dtype=str,keep_default_na=False)
    m=json.loads((base/"collection_manifest.json").read_text())
    for r in m["records"]: verify(base/(r["ticker"]+".json"),r["sha256"])
    cutoff=max(r["collected_at_utc"] for r in m["records"])
    aliases=dict(zip([t for ts in UNIVERSE.values() for t in ts],ALIASES))
    f=f[f.apply(lambda r:bool(re.search(r"\b(?:"+re.escape(r.ticker)+"|"+aliases[r.ticker]+r")\b",r.headline,re.I)),axis=1)].copy()
    f["event_group_id"]=f.headline.map(lambda h:"lexical-"+hashlib.sha256(normalize(h).encode()).hexdigest()[:24])
    pilot_path=DATA/"processed/pilot-v1/pilot.csv"
    pm=json.loads((pilot_path.parent/"manifest.json").read_text())
    verify(pilot_path,pm["files"]["pilot.csv"])
    pilot=pd.read_csv(pilot_path,dtype=str)
    f=f[~f.headline.map(normalize).isin(pilot.headline.map(normalize)) & ~f.source_url.isin(pilot.source_url)]
    eligible,counts=clean(f,cutoff)
    groups={s:g.sample(frac=1,random_state=SEED) for s,g in eligible.groupby("sector")}
    print("Available:",{s:len(g) for s,g in groups.items()})
    # Round-robin across sectors, then round-robin across tickers within each sector.
    queues={}
    for s,g in groups.items():
        ts=[list(x.index) for _,x in g.groupby("ticker")]
        queues[s]=[v[i] for i in range(max(map(len,ts))) for v in ts if i<len(v)]
    selected=[]
    while len(selected)<400:
        before=len(selected)
        for s in sorted(queues):
            if queues[s] and len(selected)<400:selected.append(queues[s].pop(0))
        if len(selected)==before:raise ValueError("Insufficient unique eligible headlines")
    formal=eligible.loc[selected].sample(frac=1,random_state=SEED)
    out=DATA/"processed/formal-v1";out.mkdir(parents=True,exist_ok=False)
    write_new(out/"formal.csv",formal.to_csv(index=False))
    save_json(out/"manifest.json",dict(seed=SEED,cutoff=cutoff,source_sha256=digest(source),pilot_sha256=digest(pilot_path),excluded=counts,eligible=len(eligible),sector_counts=formal.sector.value_counts().to_dict(),ticker_counts=formal.ticker.value_counts().to_dict(),method="lexical company mention; normalized/near duplicate; round robin sector/ticker, deficits redistributed; event groups lexical proxy only",files={"formal.csv":digest(out/"formal.csv")}))
    dest=DATA/"annotations/formal-v1";export(out/"formal.csv",dest)
    save_json(dest/"annotation_metadata.json",dict(provider="OpenAI",model="ChatGPT (exact model not supplied)",annotation_date="2026-12-06",temperature="unknown",seed="unknown",retry_log=[]))
    print("Frozen",len(formal),formal.sector.value_counts().to_dict(), "tickers",formal.ticker.nunique())
if __name__=="__main__":main()
