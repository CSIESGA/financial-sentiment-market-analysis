"""Exact common session endpoints; never skip missing stock observations."""
import math

def returns(stock, benchmark, sessions, entry, horizon):
    empty = dict(stock_return=None, benchmark_return=None, adjusted_return=None)
    if entry is None or sessions.index(entry)+horizon >= len(sessions):
        return dict(empty, status="right_censored")
    future = sessions[sessions.index(entry)+horizon]
    values = [stock.get(entry), stock.get(future), benchmark.get(entry), benchmark.get(future)]
    if any(v is None or not math.isfinite(v) or v <= 0 for v in values):
        return dict(empty, status="missing_price")
    a,b,c,d = values
    return dict(stock_return=b/a-1, benchmark_return=d/c-1, adjusted_return=b/a-d/c, status="valid")
