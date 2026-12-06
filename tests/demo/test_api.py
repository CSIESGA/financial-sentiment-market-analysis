import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.main import app
from backend.services.model_service import service, ModelService

class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json()["status"],"ok")

    def test_models(self):
        self.assertEqual(len(self.client.get("/api/models").json()),4)

    def test_invalid(self):
        for body in ({"text":" "},{"text":""},{"text":"headline","model":"invalid"},{"text":"x"*10001}):
            self.assertEqual(self.client.post("/api/predict",json=body).status_code,422)

    def test_missing(self):
        with patch.object(service,"available",return_value=False), patch.object(service,"loaded",{}):
            self.assertEqual(self.client.post("/api/predict",json={"text":"News","model":"a"}).status_code,503)

    def test_real_inference(self):
        body={"text":"The company reported record profits and raised its annual revenue forecast.","model":"all"}
        response=self.client.post("/api/predict",json=body)
        self.assertEqual(response.status_code,200,response.text)
        result=response.json()
        self.assertEqual(result["errors"],{})
        self.assertEqual(len(result["results"]),4)
        for r in result["results"]:
            self.assertAlmostEqual(sum(r["probabilities"].values()),1,places=5)
            self.assertAlmostEqual(r["sentiment_score"],r["probabilities"]["positive"]-r["probabilities"]["negative"])
            single=self.client.post("/api/predict",json={**body,"model":r["model_id"]}).json()["results"][0]
            self.assertEqual(single["load_ms"],0)
            self.assertEqual(single["sentiment"],r["sentiment"])
            print("LIVE",r["model_id"],r["sentiment"],r["probabilities"],"load_ms",r["load_ms"],"inference_ms",r["latency_ms"],"repeat_ms",single["latency_ms"],flush=True)

    def test_metrics(self):
        for dataset,n in (("internal",726),("external",400)):
            r=self.client.get("/api/metrics/"+dataset)
            self.assertEqual(r.status_code,200,r.text)
            data=r.json()
            self.assertEqual(data["n"],n)
            self.assertEqual(len(data["models"]),4)
            for m in data["models"].values():
                self.assertEqual(sum(map(sum,m["confusion_matrix"])),n)
                self.assertNotIn("errors",m)

    def test_market(self):
        r=self.client.get("/api/market/summary")
        self.assertEqual(r.status_code,200,r.text)
        d=r.json()
        self.assertEqual(len(d["market_results"]),24)
        self.assertEqual(d["multiple_testing"]["holm_significant"],0)
        self.assertEqual(len({(v["model"],v["horizon"],v["outcome"]) for v in d["market_results"]}),24)

    def test_static_and_private(self):
        for p in ("/","/css/styles.css","/js/app.js","/docs","/openapi.json"):
            self.assertEqual(self.client.get(p).status_code,200,p)
        for p in ("/models/model_a/pipeline.joblib","/results/market/private/events.csv","/data/raw/all-data.csv","/api/market/private","/js/..%2f..%2fREADME.md","/css/..%2f..%2fmodels/model_a/pipeline.joblib"):
            self.assertEqual(self.client.get(p).status_code,404,p)
