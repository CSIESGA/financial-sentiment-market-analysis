"""Single-item inference contract; load only trusted local artifacts."""
import json
import joblib
from src.model_a.train import ROOT
from src.evaluation.metrics import LABELS
from .encoder import Encoder
from .features import digest

class ModelB:
    def __init__(self, directory=ROOT/"models/model_b"):
        meta=json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
        path=directory/"classifier.joblib"
        if digest(path)!=meta["classifier_sha256"]:
            raise ValueError("Classifier hash mismatch")
        self.classifier=joblib.load(path)
        if set(self.classifier.classes_)!=set(LABELS):
            raise ValueError("Unexpected labels")
        self.encoder=Encoder(revision=meta["encoder"]["revision"],cache_dir=directory/"hf",batch_size=meta["encoder"]["batch_size"])
    def predict_proba(self,texts):
        if any(not isinstance(t,str) or not t.strip() for t in texts):
            raise ValueError("Expected nonblank news text")
        return self.classifier.predict_proba(self.encoder.encode([" ".join(t.split()) for t in texts]))
    def predict(self,text):
        probs=self.predict_proba([text])[0]
        mapping={str(k):float(v) for k,v in zip(self.classifier.classes_,probs)}
        return dict(label=max(mapping,key=mapping.get),probabilities=mapping)
