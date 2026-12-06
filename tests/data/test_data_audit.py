import unittest, hashlib, json
from pathlib import Path
from src.data.data_utils import read_raw, normalize, tokens

class DataAuditTests(unittest.TestCase):
    def test_raw_integrity(self):
        p=Path('data/raw/all-data.csv')
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'cadf7575d2cee573f77d7293337d0bc989c67ab976753f70322d0fae5e8b507d')
        df=read_raw(p)
        self.assertEqual(len(df),4846)
        self.assertTrue(df.row_id.is_unique)
        self.assertEqual(set(df.sentiment),{'positive','negative','neutral'})
        self.assertEqual(df.group_key.eq('').sum(),0)
    def test_normalization_preserves_meaning(self):
        self.assertEqual(normalize('  EUR  2.5% NOT  '),'eur 2.5% not')
        self.assertIn('2.5',tokens('EUR 2.5% not'))
        self.assertIn('not',tokens('EUR 2.5% not'))
    def test_notebook_outputs(self):
        nb=json.loads(Path('notebooks/01_eda.ipynb').read_text(encoding='utf-8'))
        cells=[c for c in nb['cells'] if c['cell_type']=='code']
        self.assertEqual([c['execution_count'] for c in cells],list(range(1,len(cells)+1)))
        self.assertTrue(all(c['outputs'] for c in cells))
        self.assertFalse(any(o['output_type']=='error' for c in cells for o in c['outputs']))
        self.assertEqual(sum(o['output_type']=='display_data' for c in cells for o in c['outputs']),7)
    def test_audit_counts(self):
        df=read_raw('data/raw/all-data.csv')
        g=df.groupby('group_key').sentiment.nunique()
        self.assertEqual(int(g.gt(1).sum()),2)
        self.assertEqual(int(df.duplicated(['text','sentiment']).sum()),6)

if __name__=='__main__': unittest.main()
