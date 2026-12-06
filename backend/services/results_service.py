"""Fixed aggregate-only projections; never serve arbitrary result paths."""
import json
from pathlib import Path
from .model_service import NAMES, TRAINING

ROOT = Path(__file__).resolve().parents[2] / "results"
LABELS = ["negative","neutral","positive"]

def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))

def metrics_projection(data):
    return {key:data[key] for key in ("accuracy","macro_f1","weighted_f1","per_class","confusion_matrix")}

def internal():
    models = {}
    for m in NAMES:
        d = read(f"model_{m}/summary.json")
        meta = d["metadata"]
        size = d.get("model_bytes",meta.get("model_bytes"))
        if m == "b":
            size = meta["classifier_bytes"] + meta["encoder_bytes"]
        models[m] = dict(**metrics_projection(d["test"]), median_latency_ms=d["latency"]["median_ms"],
                         model_bytes=size, parameters=d.get("parameters"), reference_only=m=="d")
    return dict(n=726, labels=LABELS, models=models, note="Model D is reference-only: possible training overlap.")

def external():
    d = read("external/summary.json")
    return dict(n=d["n"],labels=LABELS,class_counts=d["class_counts"],ambiguous_count=d["ambiguous_count"],
                note="ChatGPT-generated reference labels; no human verification.",
                models={m:dict(**metrics_projection(v["full"]),median_latency_ms=v["median_latency_ms"]) for m,v in d["models"].items()})

def market():
    d = read("market/summary.json")
    return {k:d[k] for k in ("news_count","ticker_count","sector_count","event_status","group_counts",
                             "distribution","limitations","multiple_testing","publication_range")} | {
         "market_results":read("market/statistical_results.json")}

def overview():
    d = read("preprocessing_summary.json")
    return dict(raw_rows=d["raw_rows"],retained=d["status_counts"]["retained"],splits=d["splits"])
