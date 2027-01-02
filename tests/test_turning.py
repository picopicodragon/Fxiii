"""Synthetic, offline transition evidence and prospective evaluation."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from fxiii import fundamentals as fund, turning as t, turn_watch as watch, turn_report
from fxiii.runtime import Runtime
from test_market_runtime import NOW, fixture

T = 1800000000
S = "USDJPY"


def sample(origin=T, at=None, spike=False):
    now = at or origin
    bars = [dict(t=origin+i*t.STEP,c=100.,l=99.9,h=100.1,v=10) for i in range(-65,0)]
    if spike:
        bars[-1].update(h=101.,v=30)
    return dict(observation=dict(symbol=S,id="mock",origin=now,received=now,bid=100.,ask=100.02),
                frames={"H4":dict(bars=bars,origin=origin,offset_seconds=0)})


def macro(now=T, **extra):
    x = fund.leg(direction=1,confidence=.9,published=now,received=now,pivot=.95,**extra)
    r = dict(version=fund.VERSION,origin=fund.REAL,as_of=now,at=now,valid_until=now+7200,
             id="macro:"+"1"*64,legs=dict(USD=x,JPY=fund.leg()),model_id=1,prompt=fund.PROMPT)
    return fund.pair(r,S,now)


class Transition(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rt = SimpleNamespace(root=self.root)
        self.m = t.market(sample()["frames"]["H4"],T)

    def capture(self, origin=T, at=None, ai=None, spike=False):
        d = sample(origin, at, spike)
        d["macro"] = ai
        return watch.capture(self.rt,{S:(None,d)},at or origin)

    def test_evidence_and_timing(self):
        self.assertEqual(self.m["state"],"quiet")
        m = macro(delay_min=300,duration_min=720)
        ai = t.interpretation(m,S,T)
        self.assertEqual(set(ai["legs"]),{"USD"})
        a = t.compare(S,self.m,T,ai,None,None)
        self.assertEqual(set(a),{"A","B","D"})
        self.assertEqual(a["A"]["first"][0],a["D"]["first"][0])
        self.assertGreater(a["D"]["first"][1],a["A"]["first"][1])
        self.assertEqual(a["D"]["drivers"][3]["ai"],0)
        for arm in a.values():
            self.assertAlmostEqual(sum(arm["first"])+arm["unchanged"],1)
            self.assertAlmostEqual(sum(arm["destination"].values()),1)
            self.assertEqual(arm["change"],sorted(arm["change"]))
        self.assertIsNone(t.interpretation(m,S,T+7200))
        self.assertIsNone(t.interpretation(m,S,T-1))
        self.assertIsNone(t.interpretation(macro(duration_min=1),S,T+60))
        with self.assertRaises(ValueError):
            t.interpretation(dict(m,origin=fund.ORACLE),S,T)
        m["legs"]["USD"]["received"]=T+1
        with self.assertRaises(ValueError):
            t.interpretation(m,S,T)

    def test_release_calendar_and_cache(self):
        cal = dict(source="BLS",observed=T,scheduled=T+2*t.STEP)
        item = dict(currency="USD",observed=T+10,published=T,actual=2.,consensus=1.,
                    permission_confirmed=True,indicator="test")
        snapshot = dict(calendar=[cal],releases=[item])
        data = t.economics(snapshot,S,T)
        self.assertFalse(data["releases"])
        self.assertIsNone(t.economics(snapshot,"EURJPY",T))
        self.assertTrue(t.economics(snapshot,S,T+10)["releases"][0]["surprise"])
        self.assertIsNone(watch.cached(self.root,S,T,20))
        with closing(sqlite3.connect(self.root/"timesfm.sqlite3")) as db, db:
            db.execute("CREATE TABLE forecasts(symbol,origin,issued,target,base,predicted,job,actual)")
            db.execute("INSERT INTO forecasts VALUES(?,?,?,?,?,?,?,?)",(S,T,T+1,T+t.STEP,100,101,1,50))
        self.assertIsNone(watch.cached(self.root,S,T,20))
        tf = watch.cached(self.root,S,T+1,20)
        self.assertGreater(tf["pressure"],0)
        self.assertIsNone(watch.cached(self.root,S,T+t.STEP,20))
        arms = t.compare(S,self.m,T+1,t.interpretation(macro(),S,T+1),data,tf)
        self.assertEqual(set(arms),set("ABCDE"))
        self.assertEqual(arms["C"]["first"][0],arms["A"]["first"][0])
        self.assertGreater(arms["C"]["first"][1],arms["A"]["first"][1])
        self.assertNotEqual(arms["D"]["first"],arms["E"]["first"])

    def test_immutable_anchors_separate_updates_and_mature(self):
        self.assertEqual(turn_report.report(self.root)["status"],"no_data")
        self.assertEqual(self.capture()["counts"]["technical_only"],1)
        self.assertEqual(self.capture(at=T+60)["counts"]["duplicate"],1)
        ai = macro(T+65)
        self.assertEqual(self.capture(at=T+70,ai=ai)["counts"]["paired"],1)
        self.assertEqual(self.capture(at=T+200,ai=ai)["counts"]["duplicate"],1)
        for i in range(1,7):
            self.capture(T+t.STEP*i,spike=i==2)
        r = turn_report.report(self.root)
        self.assertFalse(r["dispatch"])
        self.assertEqual(r["coverage"]["initial/complete"],1)
        self.assertEqual(r["coverage"]["update/complete"],1)
        self.assertNotIn("initial/AD/A",r["scores"])
        self.assertNotIn("update/ABCDE/A",r["scores"])
        q = r["scores"]["update/AD/difference"]
        self.assertEqual(q["n"],1)
        self.assertIn("activity_recall",q["means"])
        self.assertIn("false_alarm_1",q["means"])
        self.assertNotIn("recall_1",q["means"])
        self.assertIn("recall_3",q["means"])
        with closing(sqlite3.connect(self.root/watch.FILE)) as db:
            raw = db.execute("SELECT data FROM predictions WHERE origin=? AND kind='initial'",(T,)).fetchone()[0]
            self.assertIsNone(json.loads(raw)["ai"])

    def test_no_backfill_or_lookahead(self):
        self.capture()
        self.capture(T+2*t.STEP)
        r = turn_report.report(self.root)
        self.assertEqual(r["coverage"]["initial/gap"],1)
        self.assertFalse(r["scores"])
        frame = sample()["frames"]["H4"]
        frame["bars"][-1]["t"] += 60
        with self.assertRaises(ValueError):
            t.market(frame,T)
        self.assertEqual(self.capture(T+3*t.STEP,T+4*t.STEP-60)["counts"]["too_late"],1)

    def test_runtime_no_provider(self):
        fixture(self.root/"bridge")
        rt = Runtime(self.root)
        with rt.journal.connect() as db:
            db.execute("UPDATE control SET value='0' WHERE name='emergency'")
        status = rt.cycle(self.root/"bridge",2.5,clock=lambda:NOW)
        self.assertEqual(status["transition"]["status"],"shadow")
        self.assertIn(S,status["transition"]["latest"])
        self.assertFalse(status["execution"])
