import unittest
import pandas as pd
from src.market.event_alignment import align, trading_sessions
from src.market.return_calculation import returns
from src.market.pipeline import merge_predictions
from src.market.statistical_analysis import analyze

class MarketTests(unittest.TestCase):
    sessions=["2026-11-25","2026-11-27","2026-11-30","2026-12-01"]
    def test_calendar(self):
        self.assertEqual(trading_sessions("2026-11-25","2026-11-30"),self.sessions[:2])
    def test_utc_conversion(self):
        self.assertEqual(align("2026-11-25T01:00:00Z",self.sessions),"2026-11-25")
    def test_pre_during_after(self):
        for hour in [12,15,22]:
            self.assertEqual(align(f"2026-11-25T{hour}:00:00Z",self.sessions),"2026-11-27")
    def test_holiday(self):
        self.assertEqual(align("2026-11-26T15:00:00Z",self.sessions),"2026-11-27")
    def test_weekend(self):
        self.assertEqual(align("2026-11-29T15:00:00Z",self.sessions),"2026-11-30")
    def test_no_lookahead(self):
        self.assertIsNone(align("2026-12-01T15:00:00Z",self.sessions))
    def test_timezone_required(self):
        with self.assertRaises(ValueError): align("2026-11-25",self.sessions)
    def test_returns(self):
        a,b=self.sessions[:2]
        r=returns({a:100,b:110},{a:100,b:105},self.sessions,a,1)
        self.assertAlmostEqual(r["stock_return"],.1)
        self.assertAlmostEqual(r["benchmark_return"],.05)
        self.assertAlmostEqual(r["adjusted_return"],.05)
    def test_missing(self):
        self.assertEqual(returns({}, {},self.sessions,self.sessions[0],1)["status"],"missing_price")
    def test_censored(self):
        self.assertIsNone(returns({}, {},self.sessions,self.sessions[-1],1)["stock_return"])
    def test_merge(self):
        news=pd.DataFrame({"news_id":["x","y"]})
        pred=pd.DataFrame({"row_id":["y","x"],"prediction":["positive","negative"],"p_positive":[.8,.1],"p_negative":[.1,.8],"p_neutral":[.1,.1]})
        self.assertEqual(merge_predictions(news,pred).prediction.tolist(),["negative","positive"])
        with self.assertRaises(ValueError): merge_predictions(news,pred.iloc[:1])
    def test_statistics(self):
        frame=pd.DataFrame([dict(model="a",horizon=1,ticker=str(i),sector="s",label=l,ordinal=z,score=z*.8,stock_return=z*.01+i*.001,adjusted_return=z*.01+i*.001) for i in range(4) for l,z in [("positive",1),("neutral",0),("negative",-1)]])
        result=analyze(frame)
        self.assertEqual(len(result),2)
        self.assertTrue(all(t["p_holm"]>=t["p"] for r in result for t in r["tests"].values()))
        self.assertAlmostEqual(result[0]["tests"]["positive_negative"]["mean_spread"],.02)

