import unittest
from types import SimpleNamespace
import numpy as np
from src.model_d.inference import ModelD,label_order
from src.model_d.config import DIRECTORY
from src.model_d.analysis import audit,align
import pandas as pd

class TestMapping(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(label_order(SimpleNamespace(id2label={0:"positive",1:"negative",2:"neutral"},label2id={"positive":0,"negative":1,"neutral":2})),[1,2,0])
    def test_bad_mapping(self):
        with self.assertRaises(ValueError):
            label_order(SimpleNamespace(id2label={0:"positive",1:"negative",2:"neutral"},label2id={"positive":1,"negative":0,"neutral":2}))
    def test_alignment(self):
        _,frames=audit(local=True)
        for key in "abc":
            align(pd.read_csv(DIRECTORY.parents[1]/"results"/("model_"+key)/"private/test_predictions.csv"),frames["test"])

@unittest.skipUnless((DIRECTORY/"metadata.json").exists(),"Real FinBERT snapshot pending")
class TestRealFinBERT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=ModelD()
    def test_loading_mapping(self):
        self.assertEqual(self.model.order,[1,2,0])
        self.assertEqual(self.model.model.config.hidden_size,768)
        self.assertFalse(self.model.model.training)
    def test_batch_padding_probabilities(self):
        texts=["Profit increased.","The company reported lower operating profit this quarter."]
        inputs=self.model.tokenizer(texts,padding=True,return_tensors="pt")
        self.assertEqual(inputs.input_ids.shape,inputs.attention_mask.shape)
        self.assertTrue((inputs.attention_mask==0).any())
        p=self.model.predict_proba(texts)
        self.assertEqual(p.shape,(2,3))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        np.testing.assert_allclose(p[0],self.model.predict_proba(texts[:1])[0],atol=1e-5)
    def test_reload(self):
        np.testing.assert_allclose(self.model.predict_proba(["Profit rose."]),ModelD().predict_proba(["Profit rose."]),atol=1e-6)
    def test_invalid(self):
        for value in ("",None,45,"   "):
            with self.assertRaises(ValueError): self.model.predict(value)
        with self.assertRaises(ValueError): self.model.predict_proba([])
    def test_no_update(self):
        versions=[p._version for p in self.model.model.parameters()]
        self.model.predict("Profit fell.")
        self.assertEqual(versions,[p._version for p in self.model.model.parameters()])
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in self.model.model.parameters()))
