"""Hash-keyed embeddings and fixed data integrity checks."""
import hashlib
import json
import time
import numpy as np
import pandas as pd
from src.model_a.train import verify_split, load_split, ROOT
from src.data.preprocessing import validate
from src.data.data_utils import read_raw
from .encoder import DIM

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(root=ROOT):
    manifest = verify_split(root)
    splits = {n:load_split(n,root) for n in ("train","validation","test")}
    source = read_raw(root/"data/raw/all-data.csv").set_index("row_id")
    rows = pd.read_csv(root/"data/processed/split_manifest.csv")
    validate(splits,rows)
    for name,frame in splits.items():
        if not frame.row_id.is_monotonic_increasing:
            raise ValueError("Unexpected row order")
        original = source.loc[frame.row_id]
        if list(original.sentiment)!=list(frame.sentiment) or list(original.text.map(lambda s:" ".join(s.split())))!=list(frame.text):
            raise ValueError("Source alignment mismatch")
        if frame.sentiment.value_counts().to_dict()!=manifest["splits"][name]["class_counts"]:
            raise ValueError("Class count mismatch")
    return manifest

def validate_embeddings(x, n):
    if x.shape != (n,DIM) or not np.isfinite(x).all():
        raise ValueError("Invalid embedding shape or NaN/Inf")
    if not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5):
        raise ValueError("Non-unit embedding")

def extract(encoder, frame, name, root=ROOT):
    directory = root/"models/model_b/cache"
    directory.mkdir(parents=True,exist_ok=True)
    identity = dict(settings=encoder.settings, data_sha256=digest(root/"data/processed"/f"{name}.csv"),
                    schema=1)
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    path = directory/f"{name}-{key}.npz"
    ids = frame.row_id.to_numpy()
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            x=data["x"]; norms=data["norms"]; lengths=data["lengths"]; seconds=float(data["seconds"])
            if not np.array_equal(data["ids"],ids):
                raise ValueError("Cache row alignment mismatch")
        hit=True
    else:
        start=time.perf_counter()
        texts=frame.text.tolist()
        lengths=np.asarray(encoder.token_lengths(texts))
        raw=np.asarray(encoder.encode(texts,normalize=False),dtype=np.float32)
        norms=np.linalg.norm(raw,axis=1)
        if not np.isfinite(raw).all() or np.any(norms<=0):
            raise ValueError("Invalid raw embedding")
        x=raw/norms[:,None]
        validate_embeddings(x,len(frame))
        seconds=time.perf_counter()-start
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,x=x,ids=ids,norms=norms,lengths=lengths,seconds=seconds)
        temp.replace(path)
        hit=False
    validate_embeddings(x,len(frame))
    if norms.shape!=(len(frame),) or lengths.shape!=(len(frame),) or not np.isfinite(norms).all() or np.any(norms<=0):
        raise ValueError("Invalid cached diagnostics")
    stats=dict(shape=list(x.shape),cache_hit=hit,extraction_seconds=seconds,
        raw_norm=dict(min=float(norms.min()),mean=float(norms.mean()),max=float(norms.max())),
        norm=dict(min=float(np.linalg.norm(x,axis=1).min()),max=float(np.linalg.norm(x,axis=1).max())),
        token_lengths=dict(median=float(np.median(lengths)),p95=float(np.percentile(lengths,95)),max=int(lengths.max()),
                          truncated=int((lengths>encoder.settings["max_length"]).sum()),
                          truncation_ratio=float((lengths>encoder.settings["max_length"]).mean())))
    return x,stats,norms
