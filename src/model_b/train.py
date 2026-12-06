"""Train-only LR grid; lock model before test evaluation."""
import itertools
import json
import time
import platform
import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits
from src.model_a.train import ROOT,load_split,write_json,latency
from src.evaluation.metrics import evaluate
from src.evaluation.error_analysis import error_summary
from .encoder import Encoder
from .features import audit,extract,digest

def select_model(x,y,x_val,y_val):
    models=[]; grid=[]
    for C,weight in itertools.product([.1,1,10],[None,"balanced"]):
        model=LogisticRegression(C=C,class_weight=weight,solver="lbfgs",max_iter=2000,random_state=42)
        start=time.perf_counter()
        model.fit(x,y)
        elapsed=time.perf_counter()-start
        if model.n_iter_.max()>=model.max_iter:
            raise RuntimeError("LR convergence failure")
        grid.append(dict(C=C,class_weight=weight,train_seconds=elapsed,**evaluate(y_val,model.predict(x_val))))
        models.append(model)
    best=max(range(len(grid)),key=lambda i:grid[i]["macro_f1"])
    return models[best],grid,best

def paired(a,b):
    if not a.row_id.is_unique or not b.row_id.is_unique or not a[["row_id","sentiment"]].reset_index(drop=True).equals(b[["row_id","sentiment"]].reset_index(drop=True)):
        raise ValueError("Model A/B alignment mismatch")
    ac=a.prediction.eq(a.sentiment); bc=b.prediction.eq(b.sentiment)
    counts=dict(both_correct=int((ac&bc).sum()),a_only=int((ac&~bc).sum()),
                b_only=int((~ac&bc).sum()),both_wrong=int((~ac&~bc).sum()))
    discordant=counts["a_only"]+counts["b_only"]
    counts["mcnemar_exact_p"]=float(binomtest(counts["a_only"],discordant,.5).pvalue) if discordant else 1.
    cases=b[["row_id","sentiment","text"]].copy()
    cases["a_prediction"]=a.prediction.to_numpy(); cases["b_prediction"]=b.prediction.to_numpy()
    cases["category"]=np.select([ac&bc,ac&~bc,~ac&bc],["both_correct","a_only","b_only"],default="both_wrong")
    return counts,cases

def run(root=ROOT):
    root=root.resolve()
    manifest=audit(root)
    artifact=root/"models/model_b"; artifact.mkdir(parents=True,exist_ok=True)
    output=root/"results/model_b"; output.mkdir(parents=True,exist_ok=True)
    private=output/"private"; private.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        previous=artifact/"metadata.json"
        revision=json.loads(previous.read_text(encoding="utf-8"))["encoder"]["revision"] if previous.exists() else None
        encoder=Encoder(revision=revision,cache_dir=artifact/"hf")
        train,val=[load_split(n,root) for n in ("train","validation")]
        x,ts,tn=extract(encoder,train,"train",root)
        v,vs,vn=extract(encoder,val,"validation",root)
        model,grid,best=select_model(x,train.sentiment,v,val.sentiment)
        path=artifact/"classifier.joblib"; joblib.dump(model,path,compress=3)
        metadata=dict(encoder=encoder.settings,selected={k:grid[best][k] for k in ("C","class_weight")},
            best_index=best,train_only=True,seed=42,selection_metric="validation_macro_f1",
            split_hashes=manifest["output_sha256"],classifier_sha256=digest(path),
            classifier_bytes=path.stat().st_size,encoder_bytes=encoder.encoder_bytes,
            encoder_load_seconds=encoder.load_seconds,cpu_threads=1,python=platform.python_version(),cpu=platform.processor())
        write_json(artifact/"metadata.json",metadata)
        test=load_split("test",root)
        t,ss,sn=extract(encoder,test,"test",root)
        rows=test[["row_id","sentiment","text"]].copy()
        probs=model.predict_proba(t); rows["prediction"]=model.predict(t)
        for i,label in enumerate(model.classes_): rows["p_"+label]=probs[:,i]
        rows["confidence"]=probs.max(axis=1)
        rows.to_csv(private/"test_predictions.csv",index=False)
        a=pd.read_csv(root/"results/model_a/private/test_predictions.csv")
        a_metadata=json.loads((root/"results/model_a/summary.json").read_text(encoding="utf-8"))["metadata"]
        if a_metadata["split_hashes"]!=manifest["output_sha256"]:
            raise ValueError("Historical Model A split hashes differ")
        counts,cases=paired(a,rows)
        cases.to_csv(private/"paired_cases.csv",index=False)
        dummy=DummyClassifier(strategy="most_frequent").fit(x,train.sentiment)
        class EndToEnd:
            def predict_proba(self,texts): return model.predict_proba(encoder.encode(texts))
        from .analysis import analyze
        analysis=analyze(encoder,x,train.sentiment,v,val.sentiment,tn,vn,sn,private,output,train=train)
        result=dict(metadata=metadata,embedding={"train":ts,"validation":vs,"test":ss},
            grid_validation=grid,baseline_b01=grid[2],best_validation=grid[best],
            baseline_validation=evaluate(val.sentiment,dummy.predict(v)),
            baseline_test=evaluate(test.sentiment,dummy.predict(t)),
            test=evaluate(test.sentiment,rows.prediction),errors=error_summary(rows),
            latency=latency(EndToEnd(),test.text),paired=counts,analysis=analysis,
            selected_end_to_end_train_seconds=ts["extraction_seconds"]+grid[best]["train_seconds"],
            selection_seconds=ts["extraction_seconds"]+vs["extraction_seconds"]+sum(g["train_seconds"] for g in grid),
            model_a=json.loads((root/"results/model_a/summary.json").read_text(encoding="utf-8")))
        # Keep only safe aggregate Model A fields.
        result["model_a"]={k:result["model_a"][k] for k in ("test","best_validation","latency","metadata")}
        write_json(output/"summary.json",result)
        return result

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
