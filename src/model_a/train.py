"""Fixed-split Model A experiment; validation-only selection."""
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits
from src.model_a.features import build_pipeline
from src.evaluation.metrics import evaluate
from src.evaluation.error_analysis import coefficients,prediction_rows,error_summary

ROOT=Path(__file__).resolve().parents[2]
COUNTS={'train':3385,'validation':725,'test':726}


def verify_split(root=ROOT):
    """Verify all fixed Phase 1 hashes without regenerating any split."""
    root=Path(root)
    summary=json.loads((root/'results/preprocessing_summary.json').read_text(encoding='utf-8'))
    if summary['seed']!=42:
        raise ValueError('Wrong seed')
    for filename,digest in summary['output_sha256'].items():
        if hashlib.sha256((root/'data/processed'/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Hash mismatch: {filename}')
    if hashlib.sha256((root/'data/raw/all-data.csv').read_bytes()).hexdigest()!=summary['raw_sha256']:
        raise ValueError('Raw hash mismatch')
    return summary


def load_split(name,root=ROOT):
    frame=pd.read_csv(Path(root)/'data/processed'/f'{name}.csv')
    if len(frame)!=COUNTS[name]:
        raise ValueError('Wrong split count')
    return frame


def select_model(train,validation):
    """Fit exclusively on train, rank exclusively on validation; no test argument."""
    rows=[]; models=[]
    for ngram,C,weight in itertools.product([(1,1),(1,2)],[0.1,1,10],[None,'balanced']):
        model=build_pipeline(C,weight,ngram)
        start=time.perf_counter()
        model.fit(train.text,train.sentiment)
        elapsed=time.perf_counter()-start
        if model['lr'].n_iter_.max()>=model['lr'].max_iter:
            raise RuntimeError('LR did not converge')
        metrics=evaluate(validation.sentiment,model.predict(validation.text))
        rows.append(dict(ngram_range=list(ngram),C=C,class_weight=weight,
                         train_seconds=elapsed,vocab_size=len(model['tfidf'].vocabulary_),**metrics))
        models.append(model)
    best=max(range(len(rows)),key=lambda i:rows[i]['macro_f1'])
    return models[best],rows,best


def latency(model,texts):
    """Warm, single-item predict_proba latency, one CPU thread, no I/O."""
    texts=list(texts)
    for t in texts[:10]: model.predict_proba([t])
    samples=[]
    for t in texts:
        start=time.perf_counter()
        model.predict_proba([t])
        samples.append((time.perf_counter()-start)*1000)
    return {'samples':len(samples),'median_ms':float(np.median(samples)),
            'mean_ms':float(np.mean(samples)),'p95_ms':float(np.percentile(samples,95))}


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def run(root=ROOT):
    """Train and lock selection before reading test labels; save reproducible artifacts."""
    root=Path(root)
    manifest=verify_split(root)
    train,validation=[load_split(n,root) for n in ('train','validation')]
    output=root/'results/model_a'; output.mkdir(parents=True,exist_ok=True)
    private=output/'private'; private.mkdir(exist_ok=True)
    artifact=root/'models/model_a'; artifact.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        start=time.perf_counter()
        dummy=DummyClassifier(strategy='most_frequent').fit(train.text,train.sentiment)
        baseline_time=time.perf_counter()-start
        baseline=evaluate(validation.sentiment,dummy.predict(validation.text))
        model,grid,best=select_model(train,validation)
        config={k:grid[best][k] for k in ('ngram_range','C','class_weight')}
        path=artifact/'pipeline.joblib'
        joblib.dump(model,path,compress=3)
        metadata={'selection_metric':'validation_macro_f1','selected':config,'best_index':best,
                  'train_only':True,'seed':42,'classes':model.classes_.tolist(),
                  'split_hashes':manifest['output_sha256'],'python':platform.python_version(),
                  'platform':platform.platform(),'cpu':platform.processor(),'sklearn':sklearn.__version__,
                  'joblib':joblib.__version__,'cpu_threads':1,'model_bytes':path.stat().st_size,
                  'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        write_json(artifact/'metadata.json',metadata)
        # Test is first parsed here, after the model is serialized and locked.
        test=load_split('test',root)
        rows=prediction_rows(model,test)
        rows.to_csv(private/'test_predictions.csv',index=False)
        result={'metadata':metadata,'baseline_validation':baseline,'baseline_train_seconds':baseline_time,
                'baseline_test':evaluate(test.sentiment,dummy.predict(test.text)),
                'grid_validation':grid,'best_validation':grid[best],
                'test':evaluate(test.sentiment,rows.prediction),
                'latency':latency(model,test.text),'errors':error_summary(rows),
                'coefficients':coefficients(model)}
        write_json(output/'summary.json',result)
        return result

if __name__=='__main__':
    result=run()
    print(json.dumps({'selected':result['metadata']['selected'],'test':result['test'],'latency':result['latency']},indent=2))
