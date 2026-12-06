"""Locked local evaluation and paired comparison."""
import json,time,platform
import transformers
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from .config import ROOT,LABEL_TO_ID
from .dataset import audit
from .inference import ModelC
from src.evaluation.metrics import evaluate
from src.evaluation.error_analysis import error_summary

def align(a,b):
    cols=["row_id","sentiment"]
    if not a.row_id.is_unique or not b.row_id.is_unique or not a[cols].reset_index(drop=True).equals(b[cols].reset_index(drop=True)):
        raise ValueError("Paired row/label mismatch")

def paired(a,b):
    align(a,b)
    ac=a.prediction.eq(a.sentiment);bc=b.prediction.eq(b.sentiment)
    x=int((ac&~bc).sum()); y=int((~ac&bc).sum())
    return dict(both_correct=int((ac&bc).sum()),a_only=x,b_only=y,both_wrong=int((~ac&~bc).sum()),mcnemar_exact_p=float(binomtest(x,x+y,.5).pvalue) if x+y else 1.)

def run(root=ROOT):
    summary,frames=audit(root,local=True)
    torch.set_num_threads(1)
    model=ModelC(root/"models/model_c")
    if model.meta["split_hashes"]!=summary["output_sha256"]: raise ValueError("Split mismatch")
    test=frames["test"]; rows=test[["row_id","sentiment","text"]].copy()
    out=root/"results/model_c"; private=out/"private";private.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        for t in test.text.iloc[:10]: model.predict_proba([t])
        probs=[];times=[]
        for t in test.text:
            s=time.perf_counter(); probs.append(model.predict_proba([t])[0]);times.append((time.perf_counter()-s)*1000)
    probs=np.array(probs)
    if not np.allclose(probs.sum(1),1): raise ValueError("Probability sum")
    labels=list(LABEL_TO_ID); rows["prediction"]=np.array(labels)[probs.argmax(1)]
    for i,l in enumerate(labels): rows["p_"+l]=probs[:,i]
    rows["confidence"]=probs.max(1)
    rows.to_csv(private/"test_predictions.csv",index=False)
    result=dict(metadata=model.meta,test=evaluate(rows.sentiment,rows.prediction),errors=error_summary(rows),latency=dict(samples=len(times),median_ms=float(np.median(times)),mean_ms=float(np.mean(times)),p95_ms=float(np.percentile(times,95))),model_bytes=sum(p.stat().st_size for p in (root/"models/model_c").iterdir() if p.is_file()),baseline_test=evaluate(rows.sentiment,[frames["train"].sentiment.mode()[0]]*len(rows)))
    cases=rows[["row_id","sentiment","text"]].copy(); cases["c_prediction"]=rows.prediction
    for name in ("a","b"):
        base=root/"results"/("model_"+name)
        old=json.loads((base/"summary.json").read_text())
        if old["metadata"]["split_hashes"]!=summary["output_sha256"]: raise ValueError("Historical split mismatch")
        prev=pd.read_csv(base/"private/test_predictions.csv");align(prev,rows)
        result[name]=dict(test=old["test"],latency=old["latency"],metadata=old["metadata"],paired=paired(prev,rows))
        cases[name+"_prediction"]=prev.prediction
    pattern=cases.apply(lambda r:"".join(n.upper() for n in "abc" if r[n+"_prediction"]==r.sentiment) or "none",axis=1)
    cases["correct_models"]=pattern;result["correct_patterns"]=pattern.value_counts().to_dict()
    cases.to_csv(private/"paired_cases.csv",index=False)
    # Overlapping lexical flags, not hand-annotated semantic categories.
    patterns={"numeric":r"\d","negation":r"\b(?:not|no|never|without|cannot|n't)\b","comparison":r"\b(?:than|versus|compared|from|to)\b","contrast_marker":r"\b(?:but|however|although|despite|while)\b"}
    result["exploratory_subgroups"]={}
    for name,pat in patterns.items():
        g=cases[cases.text.str.contains(pat,case=False,regex=True)]
        result["exploratory_subgroups"][name]={"n":len(g),**{k:float(g[k.lower()+"_prediction"].eq(g.sentiment).mean()) if len(g) else None for k in "ABC"}}
    result["local_environment"]={"torch":torch.__version__,"transformers":transformers.__version__,"python":platform.python_version(),"cpu":platform.processor(),"threads":1}
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

if __name__=="__main__": print(run()["test"])
