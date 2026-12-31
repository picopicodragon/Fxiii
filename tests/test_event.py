"""Synthetic event study fixtures only. No credentials, adapters or local archives."""
from collections import Counter
import gzip
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from fxiii import event_clock as c, event_policy as p, event_rules as r, event_replay as replay
from fxiii import event_study as study, event_paths as paths, linked_study as old
from fxiii import linked_market as m, swing_market as sm, mt4_bars as mt


class EventTests(unittest.TestCase):
    def test_clock_and_coalescing(self):
        self.assertEqual(c.clocks(300,False,False,False,None),["bar"])
        x = c.clocks(600,True,True,True,300,True)
        self.assertEqual(x.count("event"),1)
        self.assertNotIn("debounced",x)
        self.assertIn("signal",x)
        self.assertIn("hour",c.clocks(3600,False,False,False,3300))
        self.assertEqual(len(c.CLOCKS)*len(p.METHODS),70)
        with self.assertRaises(ValueError):
            c.clocks(120,False,False,False,None)

    def test_event_receipt_expiry(self):
        q = c.Queue()
        bars = [dict(t=0,v=4,h=3,l=1),dict(t=300,v=9,c=4)]
        f = {"M5":dict(origin=600,bars=bars)}
        self.assertFalse(q.update("USDJPY",f,1,590))
        self.assertEqual(set(q.update("USDJPY",f,-1,600)),{"M5","strength","breakout","volume"})
        self.assertTrue(q.take("USDJPY"))
        self.assertFalse(q.update("USDJPY",f,-1,605))
        self.assertIn("volume",q.update("EURJPY",f,1,700))
        self.assertFalse(q.update("EURJPY",f,1,900))

    def test_signals_are_causal(self):
        a = {}
        self.assertTrue(r.fresh(a,"H1",0,60,{"drive":1},60))
        self.assertFalse(r.fresh(a,"H1",0,120,{"drive":1},60))
        self.assertTrue(r.fresh(a,"H1",0,240,{"drive":1},60))
        self.assertTrue(r.fresh(a,"H1",1,300,{"drive":1},60))

    def test_peer_exclusion(self):
        rows = {s:[0,1.,v] for s,v in zip(("EURJPY","EURUSD","EURGBP","USDJPY","GBPJPY"),(999,1,3,4,6))}
        self.assertEqual(p.relative(rows)["EURJPY"],7.)
        rows["EURJPY"][2] = 0
        self.assertEqual(p.relative(rows)["EURJPY"],7.)

    def test_hidden_outcomes(self):
        a = [300,120.,.2,True,False,120.,[["swing",1,1.,[1,0,1],None,None]]]
        rows = {"USDJPY":a}
        first,_ = p.project(rows,{})
        a[5] = None
        a[6][0][4] = [600,200,"target",0]
        second,_ = p.project(rows,{})
        self.assertEqual(first,second)
        offered = second["USDJPY"]
        self.assertNotIn("strict",p.rankings(offered,{},.2))
        positive = dict(net=3.,net_lower=1.,contrast_lower=2.)
        self.assertIn("strict",p.rankings(offered,{"swing":positive},.2))
        positive["contrast_lower"] = -.01
        self.assertNotIn("strict",p.rankings(offered,{"swing":positive},.2))

    def test_both_training_periods_required(self):
        samples = {i:[1,-1 if i<6 else 10,3] for i in range(12)}
        self.assertLess(p.bounds(samples)["net_lower"],0)
        self.assertIsNone(p.bounds({}))
        self.assertRaises(ValueError,study.bindings,{"items":[]},[])

    def test_next_minute_only(self):
        tape = sm.Tape([(t,1.,2.,.2,1.) for t in (0,60,180,240)])
        self.assertEqual(paths.entry(tape,0),1)
        self.assertIsNone(paths.entry(tape,60))
        self.assertIsNone(paths.entry(tape,120))

    def test_closed_lower_and_weekend(self):
        ctx = object.__new__(r.Context)
        # Thursday, Friday, Monday. Synthetic broker day 0 was Thursday.
        ctx.tables={"D1":{i*86400:sm.Candle((i+1)*86400,4.,1.,2+i,10,2) for i in (0,1,4)}}
        ctx.window=ctx._window
        self.assertIsNone(ctx.get("D1",5*86400,5*86400-1))
        self.assertEqual(ctx.get("D1",5*86400,5*86400)[0].p,1)
        del ctx.tables["D1"][86400]
        self.assertIsNone(ctx.get("D1",5*86400,5*86400))

    def test_synthetic_clock_to_accounts(self):
        start = 1704844800
        cfg = dict(fee=2.,switch=.2,initial=1000000.,months={"validation":["202401"]},
                   arms=dict.fromkeys(old.proposal_names(),"double"))
        with sqlite3.connect(":memory:") as db, TemporaryDirectory() as tmp:
            db.execute("ATTACH DATABASE ':memory:' AS activity")
            for name,sec in mt.SECONDS.items():
                db.execute(f"CREATE TABLE main.{name}(t,closed,o,h,l,c,n)")
                db.execute(f"CREATE TABLE activity.{name}(t,v,matched,bad,partial,n)")
                anchor = mt.bucket(start,sec)
                for i,t in enumerate(range(anchor-4*sec,start+4*3600,sec)):
                    db.execute(f"INSERT INTO main.{name} VALUES(?,?,?,?,?,?,?)",
                               (t,mt.utc_time(t+sec),100,102,99,100+i/1000,1))
                    db.execute(f"INSERT INTO activity.{name} VALUES(?,?,1,0,0,1)",(t,10+i))
            ctx = r.Context(db,start,start+4*3600)
            bars = [(mt.utc_time(t),100.,102.,99.,100.) for t in range(start,start+4*3600,60)]
            tape = sm.Tape(bars)
            tape.holes = []
            tape.cutoff = bars[-1][0]
            stats = paths.Stats(2.)
            logs = []
            replay.observe(tape,ctx,stats,{},cfg,start,start+4*3600,lambda x:None,logs.append)
            self.assertTrue(logs)
            self.assertTrue(all(row[2] == 0. for row in logs))
            self.assertGreater(stats.values["trial/M5/drive"]["origins"],0)
            ctx.release()
            folder = Path(tmp)
            with gzip.open(folder/"USDJPY.gz","wb") as f:
                for row in logs:
                    old.write(f,row)
            with gzip.open(folder/"USDJPY.stats.gz","wb") as f:
                old.write(f,(stats.values,stats.weeks))
            self.assertIn("clock",study.aggregate(folder,["USDJPY"]))
            model = p.fit(folder,["USDJPY"])
            result = p.score(folder,["USDJPY"],cfg,"validation",model)
            strict = result["stats"]["event/strict"]
            self.assertGreater(strict["checks"],0)
            self.assertEqual(strict["checks"],strict["pass"])
            self.assertEqual(len(result["accounts"]),70)
