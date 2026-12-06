"""Approved Phase 6 protocol."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data/external"
SEED=42
FORMAL_N=400
PILOT_N=30
AUDIT_N=60
BATCH_SIZE=50
LABELS=("negative","neutral","positive")
UNIVERSE={
"technology": ("AAPL","MSFT","NVDA","AMD","ACLS"),
"financials": ("JPM","BAC","GS","ALLY","FNB"),
"healthcare": ("UNH","JNJ","PFE","INCY","HIMS"),
"consumer_discretionary": ("AMZN","TSLA","HD","ETSY","CROX"),
"consumer_staples": ("WMT","COST","PG","PPC","FLO"),
"energy": ("XOM","CVX","COP","OVV","MGY"),
"industrials": ("CAT","GE","HON","FIX","MATX"),
"communication": ("GOOGL","META","NFLX","TTD","YELP"),
}
