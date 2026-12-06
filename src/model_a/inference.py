"""Model A inference contract for future HTTP integration."""
from pathlib import Path
import joblib
from src.evaluation.metrics import LABELS

ROOT=Path(__file__).resolve().parents[2]


class ModelA:
    """Load a trusted locally trained pipeline once; never load untrusted joblib."""
    def __init__(self,path=ROOT/'models/model_a/pipeline.joblib'):
        self.pipeline=joblib.load(path)
        if set(self.pipeline.classes_)!=set(LABELS):
            raise ValueError('Unexpected classes')

    def predict(self,text):
        """Return label and named probabilities for one nonblank news item."""
        if not isinstance(text,str) or not text.strip():
            raise ValueError('Expected nonblank news text')
        text=' '.join(text.split())
        probs=self.pipeline.predict_proba([text])[0]
        mapping={str(k):float(v) for k,v in zip(self.pipeline.classes_,probs)}
        return {'label':max(mapping,key=mapping.get),'probabilities':mapping}
