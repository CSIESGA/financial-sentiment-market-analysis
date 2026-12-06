"""BERT sequence classifier and explicit weighted cross entropy."""
import torch
from transformers import AutoModelForSequenceClassification
from .config import MODEL,LABEL_TO_ID

def build(revision):
    return AutoModelForSequenceClassification.from_pretrained(MODEL,revision=revision,num_labels=3,
        label2id=LABEL_TO_ID,id2label={v:k for k,v in LABEL_TO_ID.items()})

def loss_fn(logits,labels,weights=None):
    return torch.nn.functional.cross_entropy(logits.float(),labels,weight=weights)

def better(score,best):
    return best is None or score>best
