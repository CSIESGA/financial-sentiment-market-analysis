"""Download adjusted daily closes only; retain raw response metadata privately."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path("results/market/private")
NEWS = Path("data/external/processed/formal-v1/formal.csv")

def collect(refresh=False):
    import yfinance as yf
    ROOT.mkdir(parents=True, exist_ok=True)
    news = pd.read_csv(NEWS)
    dates = pd.to_datetime(news.published_at_utc, utc=True)
    start = (dates.min() - pd.Timedelta(days=7)).date().isoformat()
    now = pd.Timestamp.now(tz="UTC")
    # Exclude the current Eastern calendar date, even after close.
    end = min("2026-12-06", now.tz_convert("America/New_York").date().isoformat())
    coverage = {}
    for ticker in ["SPY"] + sorted(set(news.ticker) - {"SPY"}):
        path = ROOT / f"{ticker}_{start}_{end}.csv"
        try:
            if not path.exists() or refresh:
                data = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True, actions=True, timeout=10, raise_errors=True)
                if data.empty:
                    raise ValueError("empty history")
                data.index = data.index.strftime("%Y-%m-%d")
                data.index.name = "date"
                data.to_csv(path)
            data = pd.read_csv(path)
            coverage[ticker] = {"file": path.name, "n": len(data), "first": str(data.date.min()), "last": str(data.date.max()),
                "dividends": int(data.get("Dividends", pd.Series(dtype=float)).ne(0).sum()),
                "splits": int(data.get("Stock Splits", pd.Series(dtype=float)).ne(0).sum())}
        except Exception as exc:
            coverage[ticker] = {"error": str(exc)}
            # A failed benchmark indicates no usable network/source.
            if ticker == "SPY": break
    manifest = {"downloaded_at_utc": now.isoformat(), "start": start, "end_exclusive": end,
                "adjustment": "yfinance auto_adjust=True, dividends/splits retained", "coverage": coverage}
    (ROOT / "prices_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

if __name__ == "__main__":
    import sys
    print(json.dumps(collect("--refresh" in sys.argv), indent=2))


