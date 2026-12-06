"""Small Yahoo Finance news feasibility probe; outputs aggregate counts only."""
from datetime import datetime, timezone, timedelta
import yfinance as yf

def main():
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=30)
    print("yfinance:", yf.__version__, "UTC cutoff:", cutoff.isoformat())
    for symbol in ("AAPL", "NVDA", "JPM"):
        news = yf.Ticker(symbol).get_news(count=50)
        dates = []
        for article in news:
            value = (article.get("content") or {}).get("pubDate")
            if value:
                date = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if date.tzinfo is not None:
                    dates.append(date)
        print(symbol, "Total:", len(news), "Within 30 days:",
              sum(cutoff <= d <= now for d in dates),
              "Missing dates:", len(news)-len(dates),
              "Oldest:", min(dates, default=None), "Latest:", max(dates, default=None), flush=True)

if __name__ == "__main__":
    main()
