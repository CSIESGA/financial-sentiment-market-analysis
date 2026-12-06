"""Compare against a user-supplied, provenance-verified PhraseBank release."""
import argparse, json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.data.data_utils import normalize
from src.data.integrity import audit
from .model import digest
from .config import ROOT

def run(path, source):
    lines=path.read_text(encoding="cp1252").splitlines()
    texts=[]
    for line in lines:
        text,label=line.rsplit("@",1)
        if label not in ("positive","negative","neutral"): raise ValueError("Unexpected PhraseBank format")
        texts.append(text)
    _,frames=audit(local=True)
    raw=set(texts); normalized={normalize(t) for t in texts}
    vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=1)
    matrix=vectorizer.fit_transform([normalize(t) for t in texts])
    results={}
    for name,frame in frames.items():
        exact=frame.text.isin(raw)
        norm=frame.text.map(normalize).isin(normalized)
        query=vectorizer.transform(frame.text.map(normalize))
        best=np.concatenate([cosine_similarity(query[i:i+128],matrix).max(1) for i in range(0,len(frame),128)])
        results[name]={"n":len(frame),"exact":int(exact.sum()),"normalized":int(norm.sum()),"near_only_ge_0_9":int(((best>=.9)&~norm).sum()),"normalized_fraction":float(norm.mean())}
    result=dict(source=source,sha256=digest(path),reference_rows=len(texts),warning="Corpus overlap is not checkpoint training membership; near matches are heuristic.",splits=results)
    out=ROOT/"results/model_d";out.mkdir(parents=True,exist_ok=True)
    (out/"overlap.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path);p.add_argument("--source",required=True)
    a=p.parse_args();run(a.path,a.source)
