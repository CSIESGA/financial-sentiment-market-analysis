"""Reference-only evaluation; never use test to select inference settings."""
import json, time, platform
import numpy as np
import pandas as pd
import torch, transformers
from threadpoolctl import threadpool_limits
from src.data.integrity import audit
from src.evaluation.paired import align, paired
from src.evaluation.metrics import evaluate, LABELS
from src.evaluation.error_analysis import error_summary
from .config import ROOT, MAX_LENGTH
from .inference import ModelD

def run(root=ROOT):
    audit_summary, frames = audit(root,local=True)
    rows=frames["test"][["row_id","sentiment","text"]].copy()
    historical={}
    previous={}
    for name in "abc":
        base=root/"results"/("model_"+name)
        summary=json.loads((base/"summary.json").read_text())
        if summary["metadata"]["split_hashes"] != audit_summary["output_sha256"]:
            raise ValueError("Historical hash mismatch")
        previous[name]=pd.read_csv(base/"private/test_predictions.csv")
        align(previous[name],rows)
        historical[name]={k:summary[k] for k in ("test","latency","model_bytes") if k in summary}
    start=time.perf_counter()
    model=ModelD(root/"models/model_d")
    loading=time.perf_counter()-start
    with threadpool_limits(limits=1):
        for text in rows.text.iloc[:10]: model.predict(text)
        probabilities=[]; latency=[]
        for text in rows.text:
            start=time.perf_counter()
            result=model.predict(text)
            latency.append((time.perf_counter()-start)*1000)
            probabilities.append([result["probabilities"][label] for label in LABELS])
    probs=np.asarray(probabilities)
    rows["prediction"]=np.array(LABELS)[probs.argmax(1)]
    rows["confidence"]=probs.max(1)
    for i,label in enumerate(LABELS): rows["p_"+label]=probs[:,i]
    rows["latency_ms"]=latency
    out=root/"results/model_d"; private=out/"private"; private.mkdir(parents=True,exist_ok=True)
    rows.to_csv(private/"test_predictions.csv",index=False)
    cases=rows.copy()
    for name in "abc": cases[name+"_prediction"]=previous[name].prediction
    cases.to_csv(private/"paired_cases.csv",index=False)
    bins=[]
    for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        group=rows[(rows.confidence>=lo)&((rows.confidence<hi) if hi<1 else (rows.confidence<=hi))]
        bins.append(dict(lower=float(lo),upper=float(hi),n=len(group),accuracy=float(group.prediction.eq(group.sentiment).mean()) if len(group) else None,mean_confidence=float(group.confidence.mean()) if len(group) else None))
    flags={"numeric":r"\d","negation":r"\b(?:not|no|never|without|cannot)\b|n't","comparison":r"\b(?:than|versus|compared|from|to)\b","contrast":r"\b(?:but|however|although|despite|while)\b"}
    subgroups={}
    for key,pattern in flags.items():
        group=cases[cases.text.str.contains(pattern,case=False,regex=True)]
        subgroups[key]=dict(n=len(group),c_accuracy=float(group.c_prediction.eq(group.sentiment).mean()) if len(group) else None,d_accuracy=float(group.prediction.eq(group.sentiment).mean()) if len(group) else None)
        group[group.prediction.ne(group.sentiment)|group.c_prediction.ne(group.sentiment)].to_csv(private/(key+"_errors.csv"),index=False)
    counts,edges=np.histogram(latency,bins=30)
    result=dict(protocol="Reference Benchmark - Potential Training Data Contamination",metadata=model.meta,split_hashes=audit_summary["output_sha256"],max_length=MAX_LENGTH,training_cost="not applicable: no additional training",test=evaluate(rows.sentiment,rows.prediction),errors=error_summary(rows),historical_fair=historical,paired_c_d=paired(previous["c"],rows),agreement=float(rows.prediction.eq(previous["c"].prediction).mean()),confidence_bins=bins,exploratory_subgroups=subgroups,latency=dict(samples=len(latency),warmup=10,mean_ms=float(np.mean(latency)),median_ms=float(np.median(latency)),p95_ms=float(np.percentile(latency,95)),throughput_per_sec=1000/float(np.mean(latency)),hist_counts=counts.tolist(),hist_edges=edges.tolist()),loading_seconds=loading,parameters=sum(p.numel() for p in model.model.parameters()),model_config=model.model.config.to_dict(),model_bytes=sum(p.stat().st_size for p in (root/"models/model_d"/model.meta["revision"]).iterdir() if p.is_file()),environment=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,threads=1))
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

if __name__=="__main__": print(run()["test"])
