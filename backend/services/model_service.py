"""Reuse trusted local inference implementations; serialize CPU work."""
import os
import math
from pathlib import Path
from importlib import import_module
from threading import RLock
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
NAMES = {"a":"TF-IDF + Logistic Regression", "b":"Frozen MiniLM + Logistic Regression",
         "c":"BERT Full Fine-tuning", "d":"Pretrained FinBERT"}
TRAINING = {"a":"Train-only lexical features and LR", "b":"Frozen mean-pooled encoder; trained LR",
            "c":"All BERT weights fine-tuned with weighted cross-entropy", "d":"Frozen finance-domain checkpoint"}

class ModelService:
    def __init__(self):
        self.loaded = {}
        self.lock = RLock()

    def available(self, model):
        directory = ROOT / "models" / ("model_" + model)
        required = {"a":["pipeline.joblib"], "b":["classifier.joblib","metadata.json"],
                    "c":["metadata.json","model.safetensors","config.json","tokenizer.json"],
                    "d":["metadata.json"]}[model]
        return all((directory / f).is_file() for f in required) and (
            model not in "bd" or any(directory.rglob("model.safetensors")))

    def status(self):
        return [{"id": m, "name": n, "training": TRAINING[m],
                 "available": self.available(m), "loaded": m in self.loaded} for m,n in NAMES.items()]

    def predict(self, model, text):
        with self.lock:
            load_ms = 0.0
            if model not in self.loaded:
                if not self.available(model):
                    raise FileNotFoundError("Local model artifacts unavailable")
                start = perf_counter()
                if model != "a":
                    import torch
                    torch.set_num_threads(1)
                cls = getattr(import_module("src.model_" + model + ".inference"), "Model" + model.upper())
                self.loaded[model] = cls()
                load_ms = (perf_counter()-start)*1000
            start = perf_counter()
            result = self.loaded[model].predict(text)
            latency = (perf_counter()-start)*1000
            p = result["probabilities"]
            if set(p) != {"positive","neutral","negative"} or not all(math.isfinite(v) and 0 <= v <= 1 for v in p.values()) or abs(sum(p.values())-1)>1e-5:
                raise ValueError("Invalid model probabilities")
            if result["label"] not in p or p[result["label"]] != max(p.values()):
                raise ValueError("Invalid model label")
            return dict(model_id=model,model_name=NAMES[model],sentiment=result["label"],
                        probabilities=p,sentiment_score=p["positive"]-p["negative"],
                        latency_ms=latency,load_ms=load_ms)

service = ModelService()
