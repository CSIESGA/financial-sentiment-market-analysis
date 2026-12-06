import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from src.model_b.features import audit, extract, validate_embeddings
from src.model_b.train import select_model, paired
from src.model_b.encoder import DIM

class FakeEncoder:
    settings=dict(revision="fake",max_length=5,normalize=True)
    calls=0
    def token_lengths(self,texts): return [len(t.split()) for t in texts]
    def encode(self,texts,normalize=False):
        self.calls+=1
        return np.ones((len(texts),DIM),dtype=np.float32)

class Tests(unittest.TestCase):
    def test_fixed_integrity(self):
        self.assertEqual(audit()["seed"],42)

    def test_cache(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root=Path(tmp)
            directory=root/"data/processed";directory.mkdir(parents=True)
            path=directory/"train.csv";path.write_text("first")
            frame=pd.DataFrame(dict(row_id=[1,2],text=["a","b"]))
            e=FakeEncoder()
            a,stats,_=extract(e,frame,"train",root)
            b,stats,_=extract(e,frame,"train",root)
            self.assertTrue(stats["cache_hit"])
            np.testing.assert_array_equal(a,b)
            self.assertEqual(e.calls,1)
            with self.assertRaises(ValueError): extract(e,frame.iloc[::-1],"train",root)
            path.write_text("changed")
            extract(e,frame,"train",root)
            self.assertEqual(e.calls,2)
            e.settings=dict(e.settings,revision="new")
            extract(e,frame,"train",root)
            self.assertEqual(e.calls,3)

    def test_invalid_embeddings(self):
        for x in (np.zeros((2,DIM)),np.ones((2,3)),np.full((2,DIM),np.nan),np.full((2,DIM),np.inf)):
            with self.assertRaises(ValueError): validate_embeddings(x,2)

    def test_selection_and_reload(self):
        x=np.eye(DIM)[:9]; y=np.repeat(["negative","neutral","positive"],3)
        model,grid,best=select_model(x,y,x,y)
        self.assertEqual(len(grid),6)
        self.assertEqual(grid[best]["macro_f1"],max(g["macro_f1"] for g in grid))
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            p=Path(tmp)/"model.joblib";joblib.dump(model,p)
            probs=joblib.load(p).predict_proba(x)
            np.testing.assert_allclose(probs,model.predict_proba(x))
            np.testing.assert_allclose(probs.sum(axis=1),1)
            self.assertEqual(list(model.classes_),["negative","neutral","positive"])

    def test_pair_alignment(self):
        a=pd.DataFrame(dict(row_id=[1,2,3,4],sentiment=["negative"]*4,text=["x"]*4,prediction=["negative","negative","positive","positive"]))
        b=a.copy();b.prediction=["negative","positive","negative","positive"]
        counts,_=paired(a,b)
        self.assertEqual([counts[k] for k in ("both_correct","a_only","b_only","both_wrong")],[1,1,1,1])
        with self.assertRaises(ValueError): paired(a,b.iloc[::-1])

    @unittest.skipUnless(__import__("importlib.util",fromlist=["find_spec"]).find_spec("sentence_transformers"), "Sentence Transformers unavailable")
    def test_real_encoder_and_inference(self):
        from src.model_b.encoder import Encoder
        from src.model_b.inference import ModelB
        from src.model_a.train import ROOT
        directory=ROOT/"models/model_b"
        if not (directory/"metadata.json").exists():
            self.skipTest("Run real training first")
        b=ModelB(directory)
        self.assertFalse(any(p.requires_grad for p in b.encoder.model.parameters()))
        self.assertFalse(b.encoder.model.training)
        x=b.encoder.encode(["Profit increased.","Loss widened."])
        validate_embeddings(x,2)
        result=b.predict("Profit increased.")
        self.assertEqual(set(result["probabilities"]),{"negative","neutral","positive"})
        self.assertAlmostEqual(sum(result["probabilities"].values()),1)
        again=ModelB(directory).predict("Profit increased.")
        self.assertEqual(again["label"],result["label"])
        np.testing.assert_allclose(list(again["probabilities"].values()),list(result["probabilities"].values()))
