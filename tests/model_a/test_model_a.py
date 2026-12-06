import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.model_a.features import build_pipeline
from src.model_a.inference import ModelA
from src.model_a.train import verify_split,load_split,select_model

class ModelATests(unittest.TestCase):
    def test_fixed_split(self):
        manifest=verify_split()
        self.assertEqual(manifest['seed'],42)
        self.assertEqual([len(load_split(n)) for n in ('train','validation','test')],[3385,725,726])

    def test_train_only_features(self):
        model=build_pipeline(ngram_range=(1,2))
        texts=['profit rose 2.5%', 'profit fell 3.1%', 'no change']
        model.fit(texts,['positive','negative','neutral'])
        v=model['tfidf']
        self.assertIn('2.5',v.vocabulary_)
        self.assertIn('no change',v.vocabulary_)
        self.assertIn('%',v.vocabulary_)
        before=v.idf_.copy()
        vocab=dict(v.vocabulary_)
        self.assertEqual(v.transform(['validationonlytoken']).nnz,0)
        model.predict(['testonlytoken'])
        self.assertEqual(v.vocabulary_,vocab)
        np.testing.assert_array_equal(v.idf_,before)
        self.assertEqual(v.idf_[vocab['profit']],1+np.log(4/3))

    def test_selection_validation_only(self):
        train=pd.DataFrame({'text':['profit rose','profit fell','no change']*3,
                            'sentiment':['positive','negative','neutral']*3})
        val=pd.DataFrame({'text':['rose validationonly','fell validationonly','change validationonly'],
                          'sentiment':['positive','negative','neutral']})
        model,grid,best=select_model(train,val)
        self.assertEqual(len(grid),12)
        self.assertEqual(grid[best]['macro_f1'],max(r['macro_f1'] for r in grid))
        self.assertNotIn('validationonly',model['tfidf'].vocabulary_)

    def test_roundtrip(self):
        model=build_pipeline()
        model.fit(['rose','fell','unchanged'],['positive','negative','neutral'])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.joblib'; joblib.dump(model,p)
            api=ModelA(p)
            for text in ['rose','fell','unchanged','unseen']:
                result=api.predict(text)
                self.assertEqual(result['label'],model.predict([text])[0])
                self.assertEqual(set(result['probabilities']),set(model.classes_))
                np.testing.assert_allclose(list(result['probabilities'].values()),model.predict_proba([text])[0])
                self.assertAlmostEqual(sum(result['probabilities'].values()),1)
            with self.assertRaises(ValueError): api.predict('  ')

    def test_real_artifact(self):
        api=ModelA()
        result=json.loads(Path('results/model_a/summary.json').read_text(encoding='utf-8'))
        meta=result['metadata']
        self.assertEqual(hashlib.sha256(Path('models/model_a/pipeline.joblib').read_bytes()).hexdigest(),meta['model_sha256'])
        train=load_split('train')
        model=api.pipeline
        reference=build_pipeline(meta['selected']['C'],meta['selected']['class_weight'],tuple(meta['selected']['ngram_range']))
        reference['tfidf'].fit(train.text)
        self.assertEqual(model['tfidf'].vocabulary_,reference['tfidf'].vocabulary_)
        np.testing.assert_array_equal(model['tfidf'].idf_,reference['tfidf'].idf_)
        self.assertEqual(sum(map(sum,result['test']['confusion_matrix'])),726)
        test=load_split('test')
        saved=pd.read_csv('results/model_a/private/test_predictions.csv')
        self.assertEqual(api.predict(test.text.iloc[0])['label'],saved.prediction.iloc[0])
        np.testing.assert_allclose(model.predict_proba(test.text),saved[['p_negative','p_neutral','p_positive']].values)

if __name__=='__main__': unittest.main()
