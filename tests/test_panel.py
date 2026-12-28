import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fxiii import panel, timesfm
from fxiii.ai_budget import Budget, Ledger


class PanelTests(unittest.TestCase):
    def test_announced_break_only(self):
        from datetime import datetime
        from fxiii.market_feed import gap_ok, JST
        a = int(datetime(2026,12,25,14,tzinfo=JST).timestamp()) + 7200
        b = int(datetime(2026,12,28,7,tzinfo=JST).timestamp()) + 7200
        self.assertTrue(gap_ok(a,b,3600,7200))
        self.assertFalse(gap_ok(a-3600,b,3600,7200))
        self.assertFalse(gap_ok(a,b+3600,3600,7200))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.journal = SimpleNamespace(emergency=lambda:False)

    def test_projection(self):
        data = {"private":{"facts":{"frame":"H1","return_20_bp":3,"account":"private"}}}
        self.assertEqual(panel.compact("L1",data)[0],{"returns_20_bars_bp":{"H1":3}})
        data = {"outlook":{"direction":"BUY","reason":"private"},
                "options":[{"side":"SELL","horizon_seconds":900,"option_id":"private",
                            "contextual_validation":{"lcb":-1,"signature":"private"}}]}
        inputs,labels = panel.compact("L2",data)
        self.assertNotIn("private",json.dumps(inputs))
        self.assertEqual(labels,["PASS","0"])

    @patch.dict(os.environ, {"FXII_GROQ_MODEL":"test","FXII_GROQ_FREE_VERIFIED":"1",
                              "FXII_GROQ_DAY_CALLS":"4","FXII_GROQ_MINUTE_CALLS":"2",
                              "GROQ_API_KEY":"mock"}, clear=True)
    def test_vote_and_caps(self):
        self.assertEqual(panel.report(self.root)["routes"]["groq"],"disabled")
        (self.root/"panel.local.json").write_text(json.dumps(dict(scope=panel.SCOPE,
            free_only_verified=True,approved_models={"groq":"test"})))
        obs = SimpleNamespace(origin=time.time(),id="one")
        calls = []
        def send(*args):
            calls.append(1)
            return ("BUY" if len(calls)==1 else "not a label"), 40
        for layer in ["L1","L1","L2"]:
            panel.vote(self.root,self.journal,"groq","test",layer,obs,"message",
                       ["BUY"],["BUY"],"BUY",send)
        rows = panel.report(self.root)["last_24h"]
        self.assertEqual(len(calls),2)
        self.assertEqual(rows[0]["agreements"],1)
        self.assertEqual(rows[1]["status"],"failed")
        os.environ["FXII_GROQ_PAUSED"]="1"
        self.assertEqual(panel.report(self.root)["routes"]["groq"],"disabled")

    @patch.dict(os.environ, {"FXII_OPENROUTER_MODEL":"m:free","FXII_OPENROUTER_FREE_VERIFIED":"1",
                              "FXII_OPENROUTER_ROUTE":"example","OPENROUTER_API_KEY":"mock",
                              "FXII_OPENROUTER_SYNTHETIC_ONLY":"1"}, clear=True)
    def test_synthetic_only(self):
        (self.root/"panel.local.json").write_text(json.dumps(dict(scope=panel.SCOPE,
            free_only_verified=True,approved_models={"openrouter":"m:free"},openrouter_route="example")))
        with self.assertRaises(ValueError):
            panel.route(self.root,"openrouter")
        os.environ["FXII_OPENROUTER_SYNTHETIC_ONLY"]="0"
        self.assertEqual(panel.route(self.root,"openrouter"),"m:free")

    @patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT_ID":"example-test"})
    def test_shared_limit(self):
        (self.root/"budget.local.json").write_text('{"monthly_jpy":3}')
        ledger = Ledger(self.root/"ai-budget.sqlite3")
        provider = SimpleNamespace(root=self.root,journal=self.journal,ledger=ledger,
                                   cloud_enabled=False,policy=Budget(3,12,1,1,500000,500000))
        (self.root/"timesfm.local.json").write_text(json.dumps(dict(destination=timesfm.DESTINATION,
            project="example-test",model=timesfm.MODEL,location="US",scope="anonymous-H1-128",approved=True)))
        now = time.time()
        series = [("USDJPY",now-10,[100.0]*128)]
        def query(*args):
            return [["0",str(i*3600),"100.25",""] for i in range(128,132)]
        with self.assertRaises(ValueError):
            timesfm.run(provider,series,query)
        provider.cloud_enabled=True
        import sqlite3
        with sqlite3.connect(self.root/"timesfm.sqlite3") as db:
            db.execute("CREATE TABLE forecasts(symbol,origin,issued,target,base,predicted,actual,job)")
            db.execute("INSERT INTO forecasts VALUES('USDJPY',1,2,3601,100,101,NULL,0)")
        db.close()
        self.assertEqual(timesfm.report(provider)["series"][0]["model"], "TimesFM 2.5")
        timesfm.run(provider,series,query)
        self.assertEqual({r["model"] for r in timesfm.report(provider)["series"]},
                         {"TimesFM 2.5","TimesFM 3.0"})
        self.assertEqual(timesfm.report(provider)["latest_job"]["status"],"cloud_received")
        self.assertEqual(ledger.report(now)["reserved_unknown_jpy"],2.5)
        with self.assertRaisesRegex(ValueError,"monthly_budget_gate"):
            ledger.reserve("L1","outlook","model",600,provider.policy,now,1)
        with self.assertRaises(ValueError):
            timesfm.predictions(query()[:-1],series,now)
        with self.assertRaises(ValueError):
            timesfm.predictions(query(),series,now+3600)
