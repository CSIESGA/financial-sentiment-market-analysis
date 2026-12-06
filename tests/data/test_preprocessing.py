import hashlib, json, tempfile, unittest
from pathlib import Path
import pandas as pd
from src.data.preprocessing import clean_and_split, run, validate
from src.data.data_utils import read_raw

class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=Path('data/raw/all-data.csv')
        cls.splits,cls.audit=clean_and_split(cls.raw)
    def test_counts_and_conflicts(self):
        self.assertEqual(self.audit.status.value_counts().to_dict(),{'retained':4836,'duplicate':6,'label_conflict':4})
        self.assertEqual(set(self.audit.loc[self.audit.status=='label_conflict','row_id']),{79,80,789,790})
        self.assertEqual([len(x) for x in self.splits.values()],[3385,725,726])
    def test_preservation_and_first_duplicate(self):
        raw=read_raw(self.raw)
        clean=pd.concat(self.splits.values()).set_index('row_id')
        for _,group in raw.groupby('group_key'):
            if group.sentiment.nunique()==1:
                row=group.iloc[0]
                self.assertEqual(clean.loc[row.row_id,'text'],' '.join(row.text.split()))
            else:
                self.assertFalse(set(group.row_id)&set(clean.index))
    def test_no_leakage_and_stratification(self):
        validate(self.splits,self.audit)
        all_rows=pd.concat(self.splits.values())
        proportions=all_rows.sentiment.value_counts(normalize=True)
        for frame in self.splits.values():
            self.assertTrue((frame.sentiment.value_counts(normalize=True).sub(proportions).abs()<.002).all())
    def test_reproducibility_and_persisted_outputs(self):
        expected=json.loads(Path('results/preprocessing_summary.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            actual=run(self.raw,base/'data',base/'summary.json')
            self.assertEqual(expected,actual)
            for name,digest in actual['output_sha256'].items():
                self.assertEqual(hashlib.sha256((Path('data/processed')/name).read_bytes()).hexdigest(),digest)
        self.assertEqual(hashlib.sha256(self.raw.read_bytes()).hexdigest(),expected['raw_sha256'])
    def test_overlap_rejected(self):
        bad=dict(self.splits); bad['test']=pd.concat([bad['test'],bad['train'].iloc[:1]])
        with self.assertRaises(ValueError): validate(bad,self.audit)
