"""Only fabricated releases, quotes and provider replies."""
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fxiii import ability_report as ar, central_bank as cb, public_macro, turn_watch, turn_report, turning
from fxiii.portfolio.ability import direction, quote, summarize, DailyAbility
from fxiii.portfolio.forecast import Quote
from test_turning import macro, sample, T, S

FED = """<h4><a>2030 FOMC Meetings</a></h4>
<div class="fomc-meeting__month"><strong>January</strong></div>
<div class="fomc-meeting__date">14-15*</div>
<div class="fomc-meeting__month">April/May</div><div class="fomc-meeting__date">30-1</div>"""
ECB = """<dl><dt>15/01/2030</dt><dd>ECB: monetary policy meeting (Day 1)</dd>
<dt>16/01/2030</dt><dd>ECB: monetary policy meeting (Day 2), followed by press conference</dd>
<dt>17/01/2030</dt><dd>ECB: non-monetary policy meeting (Day 2)</dd></dl>"""


def at(m,d,h=0,minutes=0):
    return datetime(2030,m,d,h,minutes,tzinfo=timezone.utc).timestamp()


class Abilities(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rt = SimpleNamespace(root=self.root,macro=public_macro.Archive(self.root))

    def test_calendar_zones(self):
        def dates(source,text,now):
            return [r["scheduled"] for r in cb.events(source,text,now)]
        self.assertEqual(dates("FOMC",FED,at(1,10)),[at(1,15,19)])
        self.assertEqual(dates("FOMC",FED,at(4,30)),[at(5,1,18)])
        self.assertEqual(dates("ECB_meetings",ECB,at(1,14)),[at(1,16,13,15)])
        self.assertEqual(dates("ECB_meetings",ECB.replace("/01/","/07/"),at(7,14)),[at(7,16,12,15)])
        self.assertEqual(dates("FOMC",FED,at(1,15,19)),[])
        with self.assertRaises(ValueError):
            dates("FOMC","missing",at(1,12))

    def test_calendar_same_receipt_change_and_expiry(self):
        a = self.rt.macro
        now = at(1,15,15)
        a.poll("FOMC",lambda:now,lambda _:FED)
        a.poll("ECB_meetings",lambda:now,lambda _:ECB)
        snap = a.snapshot(now)
        self.assertEqual(len(snap["calendar"]),2)
        self.assertIsNone(turning.economics(snap,"EURUSD",now-1))
        self.assertEqual(turning.economics(snap,"EURJPY",now)["scheduled"],[at(1,16,13,15)])
        self.assertEqual(turning.economics(snap,"USDJPY",now)["scheduled"],[at(1,15,19)])
        self.assertIsNone(turning.economics(snap,"AUDJPY",now))
        a.save("calendar",[],"FOMC",now+90)
        self.assertEqual(len(a.snapshot(now+90)["calendar"]),1)
        self.assertFalse(a.snapshot(now+86401)["calendar"])

    def test_opportunity_accounting(self):
        xs = [dict(direction((0,0),(v,0),1,t,0),day=i)
              for i,(v,t) in enumerate([(4,True),(-16,True),(-12,False),(10,False)])]
        result = summarize(xs)
        self.assertEqual(result["weighted_hit"],.2)
        self.assertEqual(result["hit"],.5)
        self.assertEqual(result["net_bp"],-13/4)
        self.assertEqual(result["tail_hit"],0)
        self.assertEqual(result["avoided_bp"],12.5)
        self.assertEqual(result["missed_bp"],9.5)
        self.assertLess(result["double_bp"],result["net_bp"])
        flat = summarize([dict(direction(quote(10,11),quote(10,11),0,True,1),day=0)])
        self.assertIsNone(flat["break_even"])
        self.assertIsNone(flat["loss_saved"])
        self.assertEqual(flat["no_direction"],1)

    def test_daily_matched_and_right_censored(self):
        tracker = DailyAbility()
        for i in range(6):
            tracker.observe(i,{S:Quote(100+i,100.01+i)},[
                dict(stress=k,arm="ridge",alternatives=[
                    dict(symbol=S,expected_bp=1,reason="chosen"),
                    dict(symbol="GBPUSD",expected_bp=1,reason="missing")]) for k in [1,2,3]])
        r = tracker.report()
        self.assertEqual(r["scores"]["ridge/1d"]["trades"],5)
        self.assertEqual(r["scores"]["ridge/5d"]["n"],1)
        self.assertEqual(r["missing"]["ridge/5d"],1)
        self.assertEqual(r["pending"]["ridge/5d"],10)

    def test_calibration_without_lookahead(self):
        rows = [dict(issued=i,completed=i+1,day=i,side=1,move=1,strength=.3,net=1) for i in range(21)]
        self.assertEqual(ar.calibration(rows)["n"],0)
        rows.append(dict(rows[0],issued=21,completed=23,move=-1,net=-1))
        v = ar.calibration(rows)
        self.assertEqual(v["n"],1)
        self.assertEqual(v["high_confidence_hit"],0)
        self.assertAlmostEqual(v["brier"],(21/22)**2)
        self.assertEqual(ar.calibration([dict(r,day=0) for r in rows])["n"],0)

    def capture(self,at,ai=None,spike=False):
        data = sample(at,spike=spike)
        data["macro"] = ai
        return turn_watch.capture(self.rt,{S:(None,data)},at)

    def test_common_opportunities_and_prefix(self):
        event = dict(source="FOMC",scheduled=T+600,observed=T,title="test")
        self.rt.macro.save("calendar",[event],"FOMC",T)
        with patch.object(public_macro,"approved",return_value=True):
            self.capture(T,macro())
        self.capture(T+turning.STEP,spike=True)
        report = turn_report.report(self.root)
        self.assertEqual(report["status"],"no_complete_windows")
        r = report["capabilities"]
        self.assertIn("initial/1/ST",r["paired"])
        self.assertNotIn("initial/3/ST",r["paired"])
        self.assertIn("initial/1/T/event/FOMC",r["cohorts"])
        self.assertEqual(r["cohorts"]["initial/1/B"]["metrics"]["onset_recall"],0)
        self.assertEqual(r["models"]["1/v"+str(macro()["prompt"])]["unknown"],1)
        self.capture(T+3*turning.STEP)
        later = turn_report.report(self.root)["capabilities"]
        self.assertEqual(later["paired"]["initial/1/ST"],r["paired"]["initial/1/ST"])
        self.assertNotIn("initial/3/ST",later["paired"])
        json.dumps(later,allow_nan=False)

    def test_panel_never_backdates(self):
        v = [(S,T+1,"fake","test","key","BUY","SELL",1.,4)]
        with patch.object(turn_watch,"completed_votes",return_value=v):
            self.capture(T)
            self.assertFalse(turn_report.report(self.root)["capabilities"]["panel"]["next_h4"])
            d = sample(T,T+2)
            turn_watch.capture(self.rt,{S:(None,d)},T+2)
        self.capture(T+turning.STEP)
        r = turn_report.report(self.root)["capabilities"]["panel"]
        self.assertEqual(r["next_h4"]["fake/test/vote"]["n"],1)
        self.assertEqual(r["next_h4"]["fake/test/primary"]["n"],1)

    def test_revision_history_cutoff(self):
        metrics = dict(after_1_adverse=1,after_1_exit_minus_hold=-1,after_1_reverse_minus_hold=2)
        rows = [dict(review={1:i},completed=i+1,day=i,strength=.5,metrics=metrics) for i in range(22)]
        r = ar.revisions(rows,1)
        self.assertEqual(r["actions"],dict(reverse=1))
        self.assertEqual(r["actual_gain_bp"],2)

    def test_cost_once_and_reversal(self):
        with closing(self.rt.macro.connect()) as db,db:
            db.execute("INSERT INTO forecasts VALUES(1,1,'test',?)",
                       (json.dumps(dict(id="a",estimated_jpy=2)),))
        self.assertEqual(ar.costs(self.root,{"a","b"})["known_jpy"],2)
        c = ar.correction((100,1),(90,1),(85,1),1,1)
        self.assertEqual(c["after_1_reverse_minus_hold"],7.5)
        self.assertEqual(c["after_1_exit_minus_hold"],7)
        self.assertTrue(c["after_1_adverse"])
