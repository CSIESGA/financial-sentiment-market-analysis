"""Fixed split integrity and dynamic padding; no test data required on Colab."""
import hashlib, json
import pandas as pd
from src.data.data_utils import normalize, read_raw
from src.data.preprocessing import validate
from .config import ROOT, LABEL_TO_ID

from src.data.integrity import audit, digest

def weights(frame):
    return [len(frame)/(3*int(frame.sentiment.eq(label).sum())) for label in LABEL_TO_ID]

def token_lengths(tokenizer,frame):
    import numpy as np
    lengths=np.array([len(x) for x in tokenizer(frame.text.tolist(),truncation=False)["input_ids"]])
    return dict(max=int(lengths.max()),median=float(np.median(lengths)),p95=float(np.percentile(lengths,95)),
                truncated_128=int((lengths>128).sum()),truncated_256=int((lengths>256).sum()))

def encode(tokenizer,frame,max_length):
    data=tokenizer(frame.text.tolist(),truncation=True,max_length=max_length)
    return [dict(**{k:v[i] for k,v in data.items()},labels=LABEL_TO_ID[label]) for i,label in enumerate(frame.sentiment)]
