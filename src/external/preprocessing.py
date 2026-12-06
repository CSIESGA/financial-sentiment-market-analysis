"""Validate and deduplicate candidates before any sentiment labels exist."""
import hashlib
from datetime import datetime,timezone,timedelta
from urllib.parse import urlparse
from difflib import SequenceMatcher
import pandas as pd
from src.data.data_utils import normalize,read_raw
from .config import UNIVERSE,ROOT
from .collection import FIELDS
def timestamp(value):
    dt=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    if dt.tzinfo is None: raise ValueError("Timestamp requires explicit timezone")
    return dt.astimezone(timezone.utc)
def clean(frame, cutoff, kaggle_path=ROOT/"data/raw/all-data.csv"):
    """Return eligible unique rows and aggregate exclusions; near matches are conservatively excluded."""
    cutoff=timestamp(cutoff)
    if not set(FIELDS)<=set(frame.columns): raise ValueError("Missing required candidate fields")
    known={t:s for s,ts in UNIVERSE.items() for t in ts}
    old=set(read_raw(kaggle_path).group_key)
    accepted=[]; seen=set(); urls=set(); events=set(); counts={}
    def reject(reason): counts[reason]=counts.get(reason,0)+1
    for row in frame.sort_values(["published_at_utc","source_url","ticker"]).to_dict("records"):
        if any(pd.isna(row[k]) or not str(row[k]).strip() for k in FIELDS): raise ValueError("Blank required field")
        if known.get(row["ticker"])!=row["sector"]: raise ValueError("Unknown ticker/sector")
        pub=timestamp(row["published_at_utc"]); collected=timestamp(row["collected_at_utc"])
        if pub>collected: raise ValueError("Publication after collection")
        if not cutoff-timedelta(days=30)<=pub<=cutoff: reject("outside_window");continue
        url=urlparse(row["source_url"])
        if url.scheme not in ("https","http") or not url.netloc: raise ValueError("Bad URL")
        if str(row["llm_transfer_allowed"]).lower()!="yes": reject("no_transfer_permission");continue
        key=normalize(row["headline"])
        if key in old: reject("kaggle_exact");continue
        if key in seen or row["source_url"] in urls: reject("duplicate");continue
        if row["event_group_id"] in events: reject("event_duplicate");continue
        if any(SequenceMatcher(None,key,k,autojunk=False).ratio()>=.92 for k in seen): reject("near_duplicate");continue
        row={k:row[k] for k in FIELDS}
        row["published_at_utc"]=pub.isoformat()
        row["collected_at_utc"]=collected.isoformat()
        row["news_id"]=hashlib.sha256(key.encode()).hexdigest()[:24]
        accepted.append(row);seen.add(key);urls.add(row["source_url"]);events.add(row["event_group_id"])
    return pd.DataFrame(accepted,columns=("news_id",*FIELDS)),counts
