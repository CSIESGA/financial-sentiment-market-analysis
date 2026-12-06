"""Aggregate external sensitivity and paired bootstrap; no training."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.external.config import ROOT,LABELS
def main():
    out=ROOT/"results/external"
    summary=json.loads((out/"summary.json").read_text(encoding="utf-8"))
    frames={m:pd.read_csv(out/"private"/f"{m}.csv") for m in "abcd"}
    y=frames["a"].sentiment.to_numpy()
    for f in frames.values():
        if not f[["row_id","sentiment"]].equals(frames["a"][["row_id","sentiment"]]):raise ValueError("Pair misalignment")
    rng=np.random.default_rng(42)
    scores={m:[] for m in frames}
    for _ in range(1000):
        i=rng.integers(0,len(y),len(y))
        for m,f in frames.items():scores[m].append(f1_score(y[i],f.prediction.to_numpy()[i],labels=list(LABELS),average="macro",zero_division=0))
    summary["bootstrap"]={"method":"paired row bootstrap, 1000 draws; ignores event dependence, conditional on LLM labels","macro_f1_ci95":{m:np.quantile(v,[.025,.975]).tolist() for m,v in scores.items()},"d_minus_c_ci95":np.quantile(np.array(scores["d"])-scores["c"],[.025,.975]).tolist()}
    summary["historical"]={m:json.loads((ROOT/f"results/model_{m}/summary.json").read_text(encoding="utf-8"))["test"]["macro_f1"] for m in frames}
    import itertools
    from src.evaluation.paired import paired
    comparisons={a+b:paired(frames[a],frames[b]) for a,b in itertools.combinations(frames,2)}
    running=0
    for i,(k,v) in enumerate(sorted(comparisons.items(),key=lambda x:x[1]["mcnemar_exact_p"])):
        running=max(running,min(1,(6-i)*v["mcnemar_exact_p"]));v["holm_p"]=running
    summary["paired_all"]=comparisons
    for m,f in frames.items():
        probs=f[["p_"+k for k in LABELS]].to_numpy()
        truth=np.array([LABELS.index(x) for x in f.sentiment])
        target=np.eye(3)[truth];conf=probs.max(1);correct=f.prediction.eq(f.sentiment).to_numpy()
        bins=[];ece=0
        for j in range(10):
            mask=(conf>=j/10)&((conf<(j+1)/10) if j<9 else (conf<=1))
            if mask.any():
                c=float(conf[mask].mean());acc=float(correct[mask].mean());n=int(mask.sum());ece+=n/len(f)*abs(c-acc);bins.append(dict(bin=j,n=n,confidence=c,agreement=acc))
        summary["models"][m]["calibration"]=dict(ece=ece,brier=float(((probs-target)**2).sum(1).mean()),nll=float(-np.log(np.clip(probs[np.arange(len(f)),truth],1e-15,1)).mean()),bins=bins,high_confidence_disagreements=int(((conf>=.9)&~correct).sum()))
    summary["all_wrong"]=int(np.logical_and.reduce([f.prediction.ne(f.sentiment) for f in frames.values()]).sum())
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
if __name__=="__main__":main()
