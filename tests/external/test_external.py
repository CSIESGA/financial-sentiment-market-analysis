import unittest
import pandas as pd
from src.external.annotation import parse,audit_selection,agreement
from src.external.preprocessing import timestamp,clean
from src.external.sampling import sample
from src.external.config import UNIVERSE
class ExternalTests(unittest.TestCase):
    def test_timestamp(self):
        with self.assertRaises(ValueError):timestamp("2026-12-01")
        self.assertEqual(timestamp("2026-12-01T08:00:00+08:00").hour,0)
    def test_parse(self):
        r=dict(news_id="a",label="neutral",ambiguous_flag=False,short_reason="fact")
        self.assertEqual(parse([r],["a"]).news_id.tolist(),["a"])
        for rows in ([r,r],[],[dict(r,label="bad")],[dict(r,ambiguous_flag="false")],[dict(r,news_id="b")]):
            with self.assertRaises(ValueError):parse(rows,["a"])
    def test_audit(self):
        labels=pd.DataFrame(dict(news_id=[str(i) for i in range(400)],label="neutral",ambiguous_flag=[i<10 for i in range(400)]))
        x=audit_selection(labels)
        self.assertEqual(x.random_audit.sum(),60)
        self.assertEqual(x.ambiguous_review.sum(),10)
        self.assertEqual(len(audit_selection(labels.iloc[:30],True)),30)
    def test_agreement(self):
        self.assertAlmostEqual(agreement(["positive","negative"],["positive","negative"])["kappa"],1)
        self.assertIsNone(agreement(["neutral"],["neutral"])["kappa"])
        self.assertAlmostEqual(agreement(["positive","negative"],["negative","positive"])["kappa"],-1)
    def test_sampling(self):
        f=pd.DataFrame([dict(ticker=t,news_id=f"{t}-{i}") for ts in UNIVERSE.values() for t in ts for i in range(11)])
        formal,pilot=sample(f)
        self.assertEqual(len(formal),400);self.assertEqual(len(pilot),30)
        self.assertFalse(set(formal.news_id)&set(pilot.news_id))
        self.assertTrue((formal.ticker.value_counts()==10).all())
    def test_dedup(self):
        row=dict(headline="Unique invented example for unit tests only",ticker="AAPL",company_name="Apple",sector="technology",publisher="fixture",published_at_utc="2026-12-01T00:00:00Z",collected_at_utc="2026-12-02T00:00:00Z",source_url="https://example.com/a",event_group_id="x",source_basis="fixture",llm_transfer_allowed="yes")
        f,c=clean(pd.DataFrame([row,dict(row),dict(row,headline="Different synthetic headline",source_url="https://example.com/b")]),"2026-12-06T00:00:00Z")
        self.assertEqual(len(f),1);self.assertEqual(c,{"duplicate":1,"event_duplicate":1})

    def test_annotation_round_trip(self):
        import tempfile,json
        from pathlib import Path
        from src.external.annotation import export,import_batches,prepare_review,finalize
        from src.external.integrity import digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/"pilot.csv";out=root/"annotations"
            frame=pd.DataFrame(dict(news_id=[f"fixture{i}" for i in range(30)],headline=["Synthetic fixture only"]*30))
            frame.to_csv(dataset,index=False)
            (root/"manifest.json").write_text(json.dumps({"files":{"pilot.csv":digest(dataset)}}))
            export(dataset,out)
            records=[dict(news_id=i,label="neutral",ambiguous_flag=False,short_reason="fixture") for i in frame.news_id]
            (out/"batch_01_output.json").write_text(json.dumps(records))
            (out/"annotation_metadata.json").write_text(json.dumps(dict(provider="fixture",model="fixture",annotation_date="2026-12-06",temperature="unknown",seed="unknown",retry_log=[])))
            import_batches(out);prepare_review(dataset,out,True)
            blind=pd.read_csv(out/"human_blind.csv")
            self.assertNotIn("label",blind.columns)
            blind["human_label"]="neutral";blind["adjudication_notes"]="fixture"
            blind.to_csv(out/"human_blind.csv",index=False)
            finalize(out)
            final=pd.read_csv(out/"reference.csv")
            self.assertEqual(len(final),30);self.assertTrue(final.human_reviewed.all())
            self.assertEqual(json.loads((out/"final_manifest.json").read_text())["agreement"]["observed"],1)
    def test_tamper(self):
        import tempfile
        from pathlib import Path
        from src.external.integrity import digest,verify
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"a";path.write_text("before");sha=digest(path)
            path.write_text("after")
            with self.assertRaises(ValueError):verify(path,sha)
