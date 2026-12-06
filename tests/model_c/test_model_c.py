import unittest,tempfile
from pathlib import Path
import torch
import pandas as pd
from transformers import BertConfig,BertForSequenceClassification,BertTokenizerFast,DataCollatorWithPadding
from src.model_c.dataset import audit,weights,encode
from src.model_c.model import loss_fn,better
from src.model_c.config import LABEL_TO_ID
from src.model_c.analysis import align
class TestC(unittest.TestCase):
    def test_integrity(self):
        _,f=audit(local=True)
        self.assertEqual([len(x) for x in f.values()],[3385,725,726])
        self.assertEqual(len(weights(f["train"])),3)
    def test_mapping(self):
        self.assertEqual(LABEL_TO_ID,{"negative":0,"neutral":1,"positive":2})
    def test_selection(self):
        self.assertTrue(better(.8,.7));self.assertFalse(better(.8,.8))
    def test_alignment(self):
        a=pd.DataFrame({"row_id":[1,2],"sentiment":["negative","positive"]})
        align(a,a)
        with self.assertRaises(ValueError): align(a,a.iloc[::-1])
    def test_model(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d); vocab=path/"vocab.txt";vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nprofit\nrose\n")
            # Local synthetic tiny BERT only, not the pretrained experiment.
            from transformers import BertTokenizer
            tok=BertTokenizer(vocab_file=str(vocab))
            f=pd.DataFrame({"text":["profit","profit rose"],"sentiment":["negative","positive"]})
            b=DataCollatorWithPadding(tok)(encode(tok,f,128));y=b.pop("labels")
            self.assertEqual(int(b["attention_mask"][0].sum()),3)
            m=BertForSequenceClassification(BertConfig(vocab_size=32,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,num_labels=3))
            logits=m(**b).logits;self.assertEqual(tuple(logits.shape),(2,3))
            loss=loss_fn(logits,y,torch.tensor([2.,1.,1.]));self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(p.requires_grad for p in m.bert.parameters()))
            self.assertIsNotNone(m.bert.embeddings.word_embeddings.weight.grad)
            m.eval();before=m(**b).logits.detach();m.save_pretrained(path)
            after=BertForSequenceClassification.from_pretrained(path).eval()(**b).logits.detach()
            torch.testing.assert_close(before,after)
            torch.testing.assert_close(after.softmax(-1).sum(-1),torch.ones(2))

    def test_real_checkpoint(self):
        import json
        from src.model_c.inference import ModelC
        from src.model_c.config import ROOT
        from src.model_c.dataset import digest
        import numpy as np
        directory=ROOT/"models/model_c"
        if not (directory/"metadata.json").exists(): self.skipTest("Actual checkpoint unavailable")
        torch.set_num_threads(1)
        m=ModelC(directory)
        self.assertEqual(m.meta["best_epoch"],max(m.meta["history"],key=lambda h:h["validation"]["macro_f1"])["epoch"])
        self.assertEqual(m.meta["loss_mode"],"balanced")
        self.assertTrue(all(p.requires_grad for p in m.model.bert.parameters()))
        text="Operating profit increased by 10 percent."
        a=m.predict_proba([text])
        self.assertEqual(a.shape,(1,3))
        np.testing.assert_allclose(a.sum(1),1,atol=1e-6)
        b=ModelC(directory).predict_proba([text])
        np.testing.assert_allclose(a,b,atol=1e-6)
