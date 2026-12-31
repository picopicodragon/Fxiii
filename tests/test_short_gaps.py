"""Synthetic dynamic-3 research checks, no MT4 or external services."""
from unittest import TestCase
from unittest.mock import patch

from fxiii import continuous as sim, mt4_bars as mt, three_layer
from test_continuous import study, position
from test_dynamic_l2 import FIRST, frame, hour

AT=hour("202202",12)
PAIR="USDJPY"


def path(at, missing=(), prices=None):
    rows=[]
    for j in range(60):
        if j in missing:
            continue
        p=(prices or {}).get(j,100.)
        rows.append(((at+60*j)*1000,p,p,p,p))
    return {PAIR:rows}


def prepare(at=AT,side=1):
    _,fs,_=frame(at)
    s=study()
    ctx,_,_=s.decide(at,fs)
    o=sim.Offer(FIRST,PAIR,side,"agree",True,"trend",1.,1,1.)
    orders=[(o,"ATR_BRACKET",funded,2.1,.01) for funded in (False,True)]
    return s,fs,ctx,orders


class ShortGapTests(TestCase):
    def test_entry_waits_for_real_open_and_updates_memory(self):
        for delay in (1,5):
            s,fs,ctx,orders=prepare()
            j=2+delay
            events=s.process(AT,fs,path(AT,range(2,j),{j:101.,j+1:102.}),ctx,orders)
            entries=[e for e in events if e.get("status")=="entry"]
            self.assertEqual(len(entries),2)
            for e in entries:
                self.assertEqual(e["at"],AT+60*j)
                self.assertEqual(e["entry_delay"],delay)
                self.assertEqual(e["price"],101.)
            self.assertFalse(s.blocked)
            self.assertEqual(s.counts["closed"],1)
            self.assertFalse(s.memory.unresolved)
            self.assertTrue(s.memory.cells)
            self.assertEqual(s.summary()["gap_audit"]["funded"]["strict_n"],0)

    def test_entry_six_missing_minutes_do_not_fill(self):
        for missing in (range(2,8),range(1,7)):
            s,fs,ctx,orders=prepare()
            events=s.process(AT,fs,path(AT,missing),ctx,orders)
            self.assertEqual([e["status"] for e in events],["missing_entry"]*2)
            self.assertTrue(s.blocked)
            self.assertTrue(s.memory.unresolved)
            self.assertFalse(s.memory.cells)

    def test_reopen_at_worse_price_for_both_sides(self):
        for side in (1,-1):
            s,fs,ctx,orders=prepare(side=side)
            events=s.process(AT,fs,path(AT,range(8,13),{13:100.-side}),ctx,orders)
            self.assertAlmostEqual(events[-1]["bp"],-102.1)
            self.assertEqual(events[-1]["gap_minutes"],5)
            self.assertEqual(s.counts["closed_stop"],1)
            self.assertFalse(s.blocked)
            self.assertFalse(s.memory.unresolved)
            self.assertAlmostEqual(s.gap_audit["funded"]["normal_jpy"],-1021.)

    @patch.object(sim.market_feed,"expected_session",return_value="open")
    def test_gap_spans_broker_month_with_no_reset(self,_session):
        self.addCleanup(sim.gap_minutes.cache_clear)
        sim.gap_minutes.cache_clear()
        end=mt.utc_time(mt.period_range("202202")[0])
        at=end-3600
        for gap in (5,6):
            s,fs,ctx,orders=prepare(at)
            s.process(at,fs,path(at,range(57,60)),ctx,orders)
            self.assertFalse(s.blocked)
            self.assertEqual(len(s.active),2)
            self.assertFalse(s.memory.cells)
            s.process(end,{},path(end,range(gap-3),{gap-3:101.}),{},[])
            if gap==6:
                self.assertTrue(s.blocked)
                self.assertTrue(s.memory.unresolved)
                self.assertFalse(s.memory.cells)
            else:
                self.assertFalse(s.blocked)
                m=s.gap_audit["funded"]
                self.assertEqual(m["missing_minutes"],5)
                self.assertGreater(m["normal_bp"],0)
                self.assertAlmostEqual(m["adverse_bp"],-6.1)
                self.assertEqual(m["strict_n"],0)
                self.assertGreater(next(iter(s.memory.cells.values()))[0],0)

    def test_repeated_gaps_and_no_gap_control(self):
        for holes in ([],[4,5,6,7,8,10,11,12,13,14]):
            s,fs,ctx,orders=prepare()
            s.process(AT,fs,path(AT,holes,{20:101.}),ctx,orders)
            a=s.gap_audit["funded"]
            self.assertEqual(a["resumed"],2 if holes else 0)
            self.assertEqual(a["strict_n"],0 if holes else 1)
            self.assertEqual(s.counts["closed"],1)

    def test_partial_is_preserved_in_adverse_estimate(self):
        p=position("V2/PARTIAL")
        p.bar(60,100.4,100.4,100.4,100.4,{"at":0})
        p.bar(420,100.2,100.2,100.2,100.2,{"at":0},gap=5)
        self.assertAlmostEqual(p.adverse_bp,19.-10.)
        self.assertEqual(p.gap_minutes,5)

    def test_weekend_is_not_a_gap_or_delayed_fill(self):
        sat=hour("202201",10)
        self.assertEqual(sim.gap_minutes(sat,sat+3600),0)
        self.assertIsNone(sim.fill_bar(path(sat,[2])[PAIR],sat,sat+120,0))
        s,fs,ctx,orders=prepare(sat)
        s.process(sat,fs,{},ctx,orders)
        self.assertFalse(s.blocked)
        self.assertFalse(s.memory.unresolved)
        self.assertEqual(s.counts["closed_session"],1)
        with self.assertRaisesRegex(ValueError,"minute_order"):
            sim.gap_minutes(AT,AT+61)

    def test_observed_window_is_bounded_without_changing_legacy(self):
        for n in (1,5,6):
            hours={AT-7200:path(AT-7200),AT-3600:path(AT-3600,range(15,15+n),{59:101.}),
                   AT:path(AT,prices={0:999.})}
            rows=mt.research_window(hours,AT,PAIR)
            self.assertFalse(three_layer.factors({PAIR:rows}))
            if n>5:
                self.assertEqual(rows,[])
            else:
                self.assertEqual(len(rows),60)
                self.assertEqual(rows[0][0],(AT-(60+n)*60)*1000)
                self.assertEqual(three_layer.factors({PAIR:rows},observed_window=True)[PAIR]["price"],101.)
