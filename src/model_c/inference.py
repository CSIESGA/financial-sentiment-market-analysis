import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .config import ROOT,LABEL_TO_ID
from .dataset import digest
class ModelC:
    def __init__(self,directory=ROOT/"models/model_c"):
        self.meta=json.loads((directory/"metadata.json").read_text())
        for name,expected in self.meta["files"].items():
            if digest(directory/name)!=expected: raise ValueError("Artifact hash mismatch")
        self.tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(directory,local_files_only=True).cpu().eval()
        if self.model.config.label2id!=LABEL_TO_ID or self.meta["labels"]!=LABEL_TO_ID: raise ValueError("Label mapping mismatch")
    @torch.inference_mode()
    def predict_proba(self,texts):
        if any(not isinstance(t,str) or not t.strip() for t in texts): raise ValueError("Expected nonblank news")
        inputs=self.tokenizer([" ".join(t.split()) for t in texts],padding=True,truncation=True,max_length=self.meta["max_length"],return_tensors="pt")
        return self.model(**inputs).logits.softmax(-1).numpy()
    def predict(self,text):
        mapping=dict(zip(LABEL_TO_ID,map(float,self.predict_proba([text])[0])))
        return dict(label=max(mapping,key=mapping.get),probabilities=mapping)
