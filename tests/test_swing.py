"""Generated fixtures, no feeds or broker access."""
from collections import Counter, defaultdict
from types import SimpleNamespace
import unittest

from fxiii import swing_market as sm, swing_policy as sp, swing_replay as sr, swing_study as ss
from fxiii import linked_market as m, linked_policy as lp


def bar(i, hi=100., lo=100., close=100.):
    return (i*60, 100., hi, lo, close)


def frame(p=1, v=1, prev=-1):
    return m.Frame(p, v, prev, -1, True, True, 2.)


class SwingTests(unittest.TestCase):
    def test_distinct_clock_and_width(self):
        f = dict.fromkeys(m.FRAMES, frame())
        f["H4"] = frame()._replace(atr=8.)
        self.assertEqual(sr.timing(f), [("swing",1,8.), ("day",1,2.)])
        f["W1"] = frame(-1)
        self.assertEqual(sr.timing(f), [("day",1,2.)])
        f["M5"] = None
        self.assertFalse(sr.timing(f))

    def test_decoupled_brackets(self):
        tape = sm.Tape([bar(0,102,98), bar(1,105,99)])
        run = lambda r,t: sm.bracket(tape,0,1,r,t,2)
        self.assertEqual(run(1,1).reason,"stop")
        self.assertEqual(run(3,1).bp,98.)
        self.assertEqual(run(3,4).bp,398.)
        self.assertEqual(run(3,6).reason,"boundary")
        self.assertEqual(sm.bracket(tape,0,-1,3,1,2).bp,98.)

    def test_fast_path(self):
        tape = sm.Tape([bar(i) for i in range(120)]+[bar(120,104,99)])
        for side in (-1,1):
            self.assertEqual(sm.bracket(tape,0,side,2,3,2), tape.replay(0,side,2,2))

    def test_time_zero_and_intrabar_order(self):
        for side in (-1,1):
            second = bar(1,99,98,99) if side == 1 else bar(1,102,101,101)
            tape = sm.Tape([bar(0,112,88), second, bar(2,120,80)]+
                           [bar(i,101,99,100+side) for i in range(3,18)])
            result = tape.track(0,60,side,1,2)
            self.assertEqual(result["at"],180)
            self.assertEqual(result["before"],-200)
            self.assertEqual(result["post"][15],(98,98,-102,True,False))
            self.assertNotIn(60,result["post"])

    def test_missing_and_delay(self):
        tape = sm.Tape([bar(0), bar(1), bar(15,102,98)])
        self.assertIsNone(tape.next_open(0,14*60))
        self.assertEqual(tape.track(0,120,1,1,2)["status"],"censored")
        self.assertEqual(tape.next_open(0,0),1)

    def test_retry_not_touch_and_two_fees(self):
        tape = sm.Tape([bar(i) for i in range(31)]+[bar(31,102,100)])
        ctx = SimpleNamespace(confirmations={1:[900,1800]},
                              bar=lambda _, t: SimpleNamespace(closed=t, close=101.),
                              frame=lambda *_: frame())
        z = defaultdict(Counter)
        tape.extend = False
        events = []
        sr.recovery(z,tape,ctx,0,(60,-102,"stop",0),1,1,2,"early",events.append)
        self.assertEqual(events[0][-1]["retry"][:2],(1800,1860))
        self.assertEqual(z["early"]["combined"],46)
        self.assertEqual(z["early"]["retried"],1)
        ctx.frame = lambda *_: frame(-1)
        self.assertIsNone(sm.reentry(ctx,tape,0,60,1,1,2))

    def test_priority_and_abstention(self):
        opts = [lp.Option("EURUSD",1,k,1,100,1) for k in ("swing","day")]
        model = {k:dict(net=1,advantage=2) for k in ("swing","day")}
        self.assertEqual(sp.choose(opts,model,.2)["primary"].key,"swing")
        model["swing"]["advantage"] = 0
        self.assertEqual(sp.choose(opts,model,.2)["primary"].key,"day")
        model["day"]["net"] = -1
        self.assertNotIn("primary",sp.choose(opts,model,.2))

    def test_currency_and_week_support(self):
        groups = {(w*604800,s,1):[1,2.,1.] for w in range(104) for s in ("EURUSD","AUDJPY")}
        self.assertEqual(sp.estimate(groups),dict(net=2.,advantage=1.))
        self.assertIsNone(sp.estimate({k:v for k,v in groups.items() if k[1]=="EURUSD"}))

    def test_unfilled_anchors_still_rank(self):
        row = dict(at=0, fill=None, inputs=(100,1,1,[]), frames=dict.fromkeys(m.FRAMES,frame()))
        data = sr.observation(None,None,row,{}, {},defaultdict(Counter),None,False)
        self.assertIn("swing",data[4])
        self.assertIsNone(data[4]["swing"][2].bp)

    def test_proposals_and_first_confirmation(self):
        with self.assertRaises(ValueError):
            ss.bindings([])
        seen = {}
        ctx = SimpleNamespace(bar=lambda *_: SimpleNamespace(closed=100))
        self.assertEqual(sm.confirm(ctx,120,"H4","drive",1,100,2,seen),120)
        self.assertIsNone(sm.confirm(ctx,180,"H4","drive",1,100,2,seen))
        self.assertEqual(sm.confirm(ctx,180,"H4","drive",-1,100,2,seen),180)

    def test_late_confirmation_is_not_a_pass(self):
        from unittest.mock import patch
        tape = sm.Tape([bar(0), bar(1,102,98)])
        tape.extend = False
        frames = dict.fromkeys(m.FRAMES,frame())
        frames["M5"] = None
        path = m.Outcome(120,-102,"stop",0)
        row = dict(at=0, fill=(60,100.,0), inputs=(100.,1.,1.,[("H4/bottom",1,2.,2.)]),
                   frames=frames, outcomes={"1":path, "-1":path, "H4/bottom:double":path})
        cfg = dict(fee=2., arms={"H4/bottom":"double"})
        stats = defaultdict(Counter)
        with patch.object(sm, "confirm", return_value=None):
            sr.observation(tape, SimpleNamespace(typical=lambda *a,**kw: None), row, cfg, {},
                           stats, None, False)
        self.assertEqual(stats["trial/H4/bottom"],dict(total=1,missing=1,censored=1))
