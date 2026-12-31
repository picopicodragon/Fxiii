"""Synthetic bars only. This suite never opens a local price archive."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fxiii import linked_market as m, linked_policy as p, linked_study as s


def bar(i, high=100., low=100., close=100.):
    return (i*60, 100., high, low, close)


def frame(direction=1, volume=1, prev=1):
    return m.Frame(direction, volume, prev, -1, True, False, 2.)


class LinkedTests(unittest.TestCase):
    def test_grid_and_separate_centers(self):
        self.assertEqual(len(set(s.proposal_names())),60)
        frames = dict.fromkeys(m.FRAMES,frame())
        names = lambda: {a for a,*_ in m.offers(frames,1)}
        self.assertIn("H1/drive",names())
        frames["M15"] = frame(-1,-1)
        self.assertNotIn("H1/drive",names())
        self.assertIn("H1/pullback",names())
        self.assertIn("D1/drive",names())
        frames["H4"] = frame(1,None)
        self.assertNotIn("H1/pullback",names())
        self.assertIn("H1/solo",names())
        self.assertNotIn("D1/drive",names())

    def test_turn_and_opposite_sign(self):
        low = frame(-1,1)
        peak = m.Frame(1,-1,1,1,False,False,2)
        self.assertEqual(m.signals(low,peak,frame(1,-1))["peak"],-1)
        self.assertEqual(m.signals(low,frame(-1,1),frame(-1,1))["bottom"],-1)

    def test_closed_only(self):
        at = 1704801600
        now = m.mt.broker_time(at)
        bars = {now-i*60:m.Bar(at-(i-1)*60,101,98,101-i,10-i) for i in (0,1,2,3)}
        sample = m.describe(bars,60,at)
        self.assertEqual((sample.p,sample.v),(1,1))
        bars[now] = m.Bar(at+60,200,10,10,1)
        self.assertEqual(sample,m.describe(bars,60,at))
        bars[now-60] = bars[now]
        self.assertIsNone(m.describe(bars,60,at))
        del bars[now-60]
        self.assertIsNone(m.describe(bars,60,at))

    def test_store_rejects_stale_tick_and_future_confirmation(self):
        at = 1704801600
        now = m.mt.broker_time(at)
        table = {now-i*60:m.Bar(at-(i-1)*60,101,98,101-i,10-i) for i in (1,2,3)}
        table[now-120] = table[now-120]._replace(ticks=None)
        self.assertIsNone(m.describe(table,60,at).v)
        self.assertFalse(m.signals(frame(),m.describe(table,60,at),frame()))

    def test_defensive_fill_priority_and_duration(self):
        tape = m.Tape([bar(0,102,98),bar(1,102,98)])
        for side in (1,-1):
            out = tape.replay(0,side,1,2)
            self.assertEqual((out.reason,out.end,out.bp),("stop",60,-102))
        self.assertIsNone(tape.replay(0,1,4,2).end)

    def test_flow_observes_only_after_activation(self):
        seen = []
        def ctx(at):
            seen.append(at)
            return frame(-1,1),frame(1,-1)
        tape = m.Tape([bar(0),bar(1,102,100,101.2),bar(2,103,98)])
        self.assertEqual(tape.replay(0,1,1,2,ctx).reason,"turn")
        self.assertEqual(seen,[120])
        self.assertEqual(tape.replay(0,1,1,2).reason,"target")

    def test_post_exit_not_including_decision_bar(self):
        tape = m.Tape([bar(0,104,98),bar(1,100,99,100),bar(2,101),bar(3),bar(4),bar(5)])
        x = tape.replay(0,1,1,2)
        h,y,best,worst,hit = next(tape.follow(0,x,1,1,2))
        self.assertEqual((h,y,best,worst,hit),(5,-2,98,-102,(1,2,None)))
        self.assertEqual(x.bp,-102)

    def test_gap_and_boundary(self):
        with patch.object(m.continuous,"gap_minutes",side_effect=ValueError("gap")):
            tape = m.Tape([bar(0),bar(8,104),bar(9)])
        self.assertEqual(tape.replay(0,1,1,2).reason,"gap")
        self.assertEqual(tape.replay(1,1,1,2).reason,"target")
        self.assertEqual(tape.replay(2,1,1,2).reason,"boundary")

    def test_short_direction_block_recovery(self):
        data = [bar(0,102,98)]+[bar(i,101,100,101) for i in range(1,181)]
        data[89] = bar(89,100,98,99)
        tape = m.Tape(data)
        path = tape.replay(0,-1,1,2)
        result = {r[0]:r[-1] for r in tape.follow(0,path,-1,1,2)}
        self.assertEqual(result[60],(1,None,None))
        self.assertEqual(result[120],(1,89,89))
        self.assertNotIn(240,result)

    def test_choices_are_blind_to_fill_and_outcome(self):
        row = dict(inputs=(100,1,1,[("H1/drive",1,2.,2.)]),fill=None,outcomes={})
        cfg = dict(fee=2.,switch=.2,initial=1000000.)
        model = {"H1/drive:base":dict(lower=-1)}
        def run():
            log = []
            out = p.evaluate([(36000,{"USDJPY":row})],model,cfg,38000,log.append)
            return out,log[0]
        out,a = run()
        self.assertEqual(a["reason"],"wait")
        self.assertEqual(out["methods"]["first"]["unfilled"],1)
        row.update(fill=[36120,100,0],outcomes={
            "H1/drive:"+arm:[36180,9.,"target",0] for arm in m.ARMS})
        out,b = run()
        self.assertEqual(a["choices"],b["choices"])
        self.assertEqual(out["pairs"]["wait/first"]["delta"],-9.)
        model["H1/drive:base"]["lower"] = .4
        out,c = run()
        self.assertEqual(c["reason"],"use")
        self.assertTrue(out["accounts"]["linked"]["comparable"])

    def test_open_slot_and_censored(self):
        account = p.Account(1000000,2,.2)
        choice = p.Option("USDJPY",1,"H1/drive:base",1,100,1)
        self.assertEqual(account.step(36000,choice,[36120,100],[40000,10]),"submitted")
        self.assertEqual(account.step(39600,choice,None,None),"occupied")
        self.assertEqual(account.equity,1000000)
        account.step(43200,choice,[43320,100],[None,None])
        self.assertGreater(account.equity,1000000)
        self.assertFalse(account.report(80000)["comparable"])

    def test_model_requires_independent_days(self):
        r = p.Results(2)
        for j in range(120):
            r.add(j//5,"USDJPY",[3600,1.,"target",0],60)
        self.assertIsNone(r.report()["estimate"])
        for j in range(24,30):
            r.add(j,"GBPJPY",[3600,1.,"target",0],60)
        self.assertEqual(r.report()["estimate"]["lower"],1.)

    def test_integrated_clock(self):
        class History:
            def frame(self, name, at):
                return frame()
        tape = m.Tape([bar(i,103,100,102) for i in range(20)])
        cfg = dict(months={"validation":["201512"]},fee=2,switch=.2,initial=1000000)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"validation"
            dest.mkdir()
            row = s.paths(tape,History(),0,(100,1,1,0,(120,100,0)),2,True,s.defaultdict(s.Counter))
            for ext,value in [("paths",row),("audit",{})]:
                with gzip.open(dest/("USDJPY."+ext+".gz"),"wb") as stream:
                    s.write(stream,value)
            report = s.score(root,"validation",["USDJPY"],cfg,{"H1/drive:base":{"lower":1}})
            self.assertEqual(report["cells"]["anchor"]["n"],2)
            self.assertEqual(report["decision"]["decisions"]["use"],1)
            self.assertEqual(report["decision"]["accounts"]["linked"]["counts"]["closed"],1)
            json.dumps(report,allow_nan=False)

    def test_day_rollover_with_pending_position(self):
        acc = p.Account(1000000,2,.2)
        first = 1704801600
        acc.step(first,None,None,None)
        acc.pending = (first+60,-100.)
        acc.step(first+86400,None,None,None)
        self.assertEqual(acc.opening,999900.)
        self.assertEqual(acc.counts["closed"],1)

    def test_split_keeps_missing_fills_without_outcome_peeking(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"archive"/"training"
            folder.mkdir(parents=True)
            source = {"atr":1,"price":100,"fx":1}
            fill = dict(at=120,arm="ATR_BRACKET",status="entry",entry_delay=0,fee=2.1,
                        price=100,symbol="USDJPY")
            with gzip.open(folder/"ledger.gz","wb") as stream:
                s.write(stream,dict(at=0,valid=True,fs={"USDJPY":source,"EURUSD":source},
                                    events=[fill,dict(fill,side=-1),dict(arm="ATR_BRACKET",bp=50)]))
                s.write(stream,dict(at=3600,valid=False,fs={"USDJPY":source},events=[]))
                s.write(stream,dict(censored=[]))
            phase,symbols = s.split(root/"archive",root,"training",2.1)
            self.assertEqual(symbols,["EURUSD","USDJPY"])
            self.assertEqual(list(s.op.records(root/phase/"USDJPY.gz")),[[0,100,1,1,0,[120,100,0]]])
            self.assertIsNone(next(s.op.records(root/phase/"EURUSD.gz"))[-1])
