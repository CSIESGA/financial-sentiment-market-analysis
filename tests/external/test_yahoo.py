import unittest
from datetime import datetime,timezone
from src.external.yahoo_collection import convert,collect
class YahooTests(unittest.TestCase):
    def test_convert(self):
        item={"content":{"title":"Synthetic test headline","pubDate":"2026-12-05T00:00:00Z","provider":{"displayName":"Fixture"},"canonicalUrl":{"url":"https://example.com/news"}}}
        rows=convert([item,{}],"AAPL","technology",datetime(2026,12,6,tzinfo=timezone.utc),"fixture")
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["ticker"],"AAPL")
        self.assertEqual(rows[0]["event_group_id"],"")
    def test_permission(self):
        with self.assertRaises(ValueError):collect("unused","",False)
