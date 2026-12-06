"""Frozen CPU inference with explicit semantic label normalization."""
import json
import re
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .config import DIRECTORY, MODEL_ID, MAX_LENGTH, LABELS
from .model import digest

def label_order(config):
    mapping = {int(k):v.lower() for k,v in config.id2label.items()}
    reverse = {k.lower():int(v) for k,v in config.label2id.items()}
    if set(mapping) != {0,1,2} or set(mapping.values()) != set(LABELS) or reverse != {v:k for k,v in mapping.items()}:
        raise ValueError("Invalid checkpoint label mapping")
    return [reverse[label] for label in LABELS]

class ModelD:
    def __init__(self, directory=DIRECTORY):
        self.meta = json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
        rev = self.meta["revision"]
        if self.meta["model_id"] != MODEL_ID or not re.fullmatch(r"[0-9a-f]{40}",rev):
            raise ValueError("Model provenance mismatch")
        path = directory/rev
        if not {"config.json","model.safetensors"} <= self.meta["files"].keys():
            raise ValueError("Missing required files")
        for name, expected in self.meta["files"].items():
            if digest(path/name) != expected:
                raise ValueError("Artifact hash mismatch")
        torch.set_num_threads(1)
        self.tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False).cpu().eval()
        self.model.requires_grad_(False)
        self.order = label_order(self.model.config)

    @torch.inference_mode()
    def predict_proba(self,texts):
        if not isinstance(texts,(list,tuple)) or not texts or any(not isinstance(t,str) or not t.strip() for t in texts):
            raise ValueError("Expected nonempty sequence of nonblank strings")
        inputs = self.tokenizer([" ".join(t.split()) for t in texts],padding=True,truncation=True,max_length=MAX_LENGTH,return_tensors="pt")
        probs = self.model(**inputs).logits.softmax(-1).numpy()[:,self.order]
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(1),1):
            raise ValueError("Invalid probabilities")
        return probs

    def predict_batch(self,texts):
        return [dict(label=LABELS[int(row.argmax())],probabilities=dict(zip(LABELS,map(float,row)))) for row in self.predict_proba(texts)]

    def predict(self,text):
        return self.predict_batch([text])[0]
