"""Evaluate locked models against LLM-only reference labels (not gold truth)."""
import json,time
from pathlib import Path
import pandas as pd
import numpy as np
from .config import DATA,ROOT,LABELS
from .annotation import import_batches
from .integrity import verify,digest
from src.evaluation.metrics import evaluate
from src.evaluation.paired import paired

def main():
    import torch
    from src.model_a.inference import ModelA
    from src.model_b.inference import ModelB
    from src.model_c.inference import ModelC
    from src.model_d.inference import ModelD
    torch.set_num_threads(1)
    a=DATA/"annotations/formal-v1"; file=DATA/"processed/formal-v1/formal.csv"
    m=json.loads((a/"manifest.json").read_text());verify(file,m["dataset_sha256"])
    if not (a/"llm_labels.csv").exists():import_batches(a)
    receipt=json.loads((a/"import_receipt.json").read_text());verify(a/"llm_labels.csv",receipt["labels_sha256"])
    labels=pd.read_csv(a/"llm_labels.csv",dtype={"news_id":str})
    news=pd.read_csv(file,dtype=str)
    df=news.merge(labels,on="news_id",validate="one_to_one")
    if len(df)!=400 or set(df.news_id)!=set(news.news_id):raise ValueError("Alignment failed")
    out=ROOT/"results/external";private=out/"private";private.mkdir(parents=True,exist_ok=True)
    summary=dict(reference="ChatGPT-generated, no human verification",n=len(df),class_counts=df.label.value_counts().to_dict(),ambiguous_count=int(df.ambiguous_flag.sum()),models={})
    frames={}
    for name,cls in zip("abcd",(ModelA,ModelB,ModelC,ModelD)):
        model=cls();pred=[];probs=[];times=[]
        for t in df.headline:
            start=time.perf_counter();r=model.predict(t);times.append(time.perf_counter()-start)
            p=[r["probabilities"][k] for k in LABELS]
            if not np.isfinite(p).all() or not np.isclose(sum(p),1):raise ValueError("Invalid probabilities")
            pred.append(r["label"]);probs.append(p)
        x=pd.DataFrame(dict(row_id=df.news_id,sentiment=df.label,prediction=pred))
        frames[name]=x
        for i,k in enumerate(LABELS):x["p_"+k]=np.array(probs)[:,i]
        x.to_csv(private/f"{name}.csv",index=False)
        mask=~df.ambiguous_flag
        summary["models"][name]=dict(full=evaluate(df.label,pred),unambiguous=evaluate(df.label[mask],np.array(pred)[mask]) if mask.any() else None,median_latency_ms=float(np.median(times)*1000))
        print(name,summary["models"][name]["full"]["macro_f1"],flush=True)
        del model
    summary["paired_c_d"]=paired(frames["c"],frames["d"])
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
if __name__=="__main__":main()
