"""Fixed split integrity and dynamic padding; no test data required on Colab."""
import hashlib, json
import pandas as pd
from src.data.data_utils import normalize, read_raw
from src.data.preprocessing import validate
from .config import ROOT, LABEL_TO_ID

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(root=ROOT, local=False):
    summary=json.loads((root/"results/preprocessing_summary.json").read_text())
    assert summary["seed"]==42
    names=["train","validation"]+(["test"] if local else [])
    directory=root/"data/processed"
    for name in names+["split_manifest"]:
        filename=name+".csv"
        if digest(directory/filename)!=summary["output_sha256"][filename]:
            raise ValueError("Hash mismatch: "+filename)
    manifest=pd.read_csv(directory/"split_manifest.csv")
    frames={n:pd.read_csv(directory/(n+".csv")) for n in names}
    combined=pd.concat(frames.values())
    if not combined.row_id.is_unique or not combined.group_id.is_unique:
        raise ValueError("Overlap")
    for n,f in frames.items():
        m=manifest[manifest.split.eq(n)]
        if (not f.row_id.is_monotonic_increasing or list(f.row_id)!=list(m.row_id)
            or list(f.sentiment)!=list(m.sentiment)
            or f.sentiment.value_counts().to_dict()!=summary["splits"][n]["class_counts"]
            or not f.group_id.eq(f.text.map(lambda t:hashlib.sha256(normalize(t).encode()).hexdigest())).all()):
            raise ValueError("Alignment failure: "+n)
    if local:
        raw=root/"data/raw/all-data.csv"
        if digest(raw)!=summary["raw_sha256"]: raise ValueError("Raw hash mismatch")
        validate(frames,manifest)
        source=read_raw(raw).set_index("row_id").loc[combined.row_id]
        if list(source.sentiment)!=list(combined.sentiment) or list(source.text.map(lambda t:" ".join(t.split())))!=list(combined.text):
            raise ValueError("Source mismatch")
    return summary,frames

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
