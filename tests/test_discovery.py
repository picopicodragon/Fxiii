import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from fxiii import discovery as d, abstention, currency
from fxiii.runtime import Runtime


class DiscoveryTests(unittest.TestCase):
    def test_features_and_privacy(self):
        def quote(rate):
            return dict(bid=100,ask=100.01,frames={"M15":[[0,100],[900,rate]]})
        snap={"quotes":{"USDJPY":quote(101),"EURJPY":quote(102)}}
        x=d.features("USDJPY",900,quote(101),snap,
                     [dict(received=901,origin=899,facts={"frame":"H1","return_20_bp":500})])
        self.assertNotIn("lead_USDJPY",x)
        self.assertNotIn("return_H1",x)
        self.assertGreater(x["lead_EURJPY"],0)
        pick={"rule":{"group":["panel","USDJPY",900],"side":0,"tests":[["lead_EURJPY",2,1]]},
              "stats":dict(n=40,days=3,net=4,stress2=3,stress3=2,delta=1,missing=0)}
        for role in ("propose","challenge"):
            message,labels=d.prompt(pick,role)
            self.assertNotIn("JPY",message)
            self.assertIn("PASS",labels)

    def test_grammar_and_costs(self):
        rows=[(i*d.DAY,dict(move_M15=i,spread=i+1,lead_GBPUSD=i),
               (i-4,3-i,.5)) for i in range(12)]
        trials=d.screen(("panel","EURUSD",900),rows)
        self.assertEqual({r["family"] for r,s in trials},
                         {"threshold","anomaly","combination","reverse","leader","formula"})
        rule={"side":0,"tests":[["move_M15",4,1]]}
        stats=d.measures(rows+[(13*d.DAY,dict(move_M15=20),None)],rule)
        self.assertEqual((stats["n"],stats["missing"]),(7,1))
        self.assertEqual(stats["stress3"],stats["net"]-1)
        self.assertFalse(d.passes(stats,100,1))
        good=d.measures([(i*d.DAY,dict(move_M15=6),(4,-5,.5)) for i in range(25)],rule)
        self.assertTrue(d.passes(good,100,1))
        self.assertFalse(d.passes(good,10000000,1))

    def test_nonoverlap_and_cutoff(self):
        with tempfile.TemporaryDirectory() as home:
            root=Path(home)
            rt=Runtime(root)
            abstention.refresh(rt,1000)
            with closing(sqlite3.connect(root/"discovery.sqlite3")) as db:
                db.row_factory=sqlite3.Row
                db.executescript(d.SCHEMA)
                for t in (1000,1900,2800):
                    db.execute("INSERT INTO samples VALUES('panel',?,'USDJPY',?,'{}')",(t,t))
                for t,v in [(1000,50),(1010,100),(1911,101),(2810,104),(3711,103)]:
                    db.execute("INSERT INTO universe_quotes VALUES('USDJPY',?,?,?,?)",(t,t,v,v+.01))
                key=("panel","USDJPY",900)
                self.assertEqual(len(d.enrich(db,root,0,3800)[key]),1)
                rows=d.enrich(db,root,0,4000)[key]
                self.assertEqual([r[0] for r in rows],[1000,2800])
                self.assertGreater(rows[0][2][0],0)
                self.assertLess(rows[1][2][0],0)

    def test_pipeline_freeze(self):
        with tempfile.TemporaryDirectory() as home:
            root=Path(home)
            rt=Runtime(root)
            now=int(time.time()//900)*900-36000
            abstention.refresh(rt,now)
            for i in range(600):
                at=now+i*60
                price=100+i*.02
                q=dict(bid=price,ask=price+.001,quote_at=at,frames={"M15":[[0,100],[900,price]]})
                currency.record(root/"currency.sqlite3",{"USDJPY":q},{"frames":{}},at)
            with patch.object(d.panel,"vote",side_effect=AssertionError("unexpected network")):
                report=d.refresh(rt)
                self.assertGreater(report["trials"],0)
                self.assertEqual(report["run"],d.refresh(rt)["run"])
                self.assertEqual(report["reviews"],[])
                self.assertFalse(report["execution"])
