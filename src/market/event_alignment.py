"""Conservative alignment: next scheduled session strictly after Eastern publication date.
The frozen MVP covers Oct 30-Dec 6 2026 only; Thanksgiving is the sole weekday closure.
"""
import pandas as pd

def trading_sessions(start,end):
    if start < "2026-10-30" or end > "2026-12-07":
        raise ValueError("Frozen calendar supports Oct 30-Dec 6 2026 only")
    return [d.date().isoformat() for d in pd.date_range(start,end,inclusive="left",freq="B") if d.date().isoformat()!="2026-11-26"]

def align(timestamp, sessions):
    t = pd.Timestamp(timestamp)
    if t.tzinfo is None:
        raise ValueError("Timezone required")
    date = t.tz_convert("America/New_York").date().isoformat()
    return next((d for d in sessions if d > date), None)
