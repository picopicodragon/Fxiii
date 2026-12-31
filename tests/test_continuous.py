"""Offline continuous decisions and untimed paper exits. Synthetic data only."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import gzip
import json

from fxiii import continuous as sim, exit_book as law, dynamic_l2 as d, codex_research as book
from fxiii import meta_policy
from test_dynamic_l2 import frame, hour, FIRST, SECOND, A, B, GRID


def position(name,side=1,extra=None):
    return law.Position("USDJPY",side,100.,0,.1,.2,.3,2.,name,
                        dict(at=0,trend=side,relative=side,regime="trend",**(extra or {})))


def tick(p,at,price,ctx=None):
    return p.bar(at,price,price,price,price,ctx or {"at":at-60})


def study(names=("ATR_BRACKET",)):
    panel={FIRST:A,SECOND:B}
    s=sim.Study(panel,names,4,meta_policy.options({"minimum":5},panel),2.)
    s.boundary("training")
    return s


class ExitTests(TestCase):
    def test_legacy_aliases_and_no_timeout(self):
        for name in (*law.core.EXITS,*law.core.HOLDS,*law.native.UNTIMED_VARIANTS):
            self.assertIn(law.catalogue([name])[0],law.EXITS)
        for name in ("TIME","PROTECT","TR-20-NO-TIME","ATR_BRACKET","V2/ADAPTIVE"):
            p=position(name)
            self.assertIsNone(tick(p,3600*24*12,100.))
            self.assertEqual(tick(p,3600*24*12+60,99.)["reason"],"stop")
        with self.assertRaises(ValueError):
            law.catalogue(["arbitrary"])

    def test_every_exit_with_dated_inputs(self):
        extra=dict(activity=1.,slope=0.,ai=["BUY"],mood={"state":"flat"},
                   fundamental=dict(at=0,assessment="sufficient",confidence=.8,
                                    server_verified=True,direction="BUY"),
                   edge=dict(book="GAP/",ref=100.,target=102.,line=99.),
                   rrl=dict(weights=[1.,1.],x=[1.]),rollover=dict(exit_target=3600,exit_spread_cap=.01),
                   spread=1.,thesis=False,universe=1,volume_thesis=False)
        extra["technical"]=extra["fundamental"]
        for arm in law.EXITS:
            with self.subTest(arm=arm):
                p=position(arm,extra=extra)
                tick(p,60,100.,p.initial)
                self.assertIsNone(p.reason)

    def test_peak_giveback_long_short_floor_and_gap(self):
        for side in (1,-1):
            p=position("TR-20",side)
            self.assertIsNone(tick(p,60,100+side))
            self.assertIsNone(tick(p,120,100+side*.81))
            self.assertEqual(tick(p,180,100+side*.79)["reason"],"TRAIL")
            p=position("TR-40F",side)
            self.assertIsNone(tick(p,60,100+side*.31))
            ev=tick(p,120,100+side*.21)
            self.assertAlmostEqual(ev["bp"],19.)
            self.assertEqual(ev["reason"],"TRAIL")
        p=position("ATR_BRACKET")
        self.assertEqual(p.bar(60,100.,101.,99.,100.,{})["reason"],"stop")
        p=position("ATR_BRACKET")
        self.assertAlmostEqual(tick(p,60,99.)["bp"],-102.)

    def test_partial_and_protection(self):
        p=position("V2/PARTIAL")
        ev=tick(p,60,100.4)
        self.assertEqual(ev["remaining"],.5)
        self.assertIsNone(p.reason)
        self.assertEqual(tick(p,120,100.25)["reason"],"partial_remainder_trail")
        self.assertAlmostEqual(p.realized,(38+23)/2)
        p=position("PRE-BE")
        tick(p,60,100.08)
        self.assertEqual(tick(p,120,100.)["reason"],"PRE_TRAIL")

    def test_denies_future_and_missing_context(self):
        with self.assertRaises(ValueError):
            position("AI_REVERSE")
        with self.assertRaises(ValueError):
            law.observed({"at":61},60)
        p=position("RELATIVE_OPPOSED")
        self.assertEqual(tick(p,60,100.,dict(at=0,relative=-1))["reason"],"RELATIVE_OPPOSED")
        p=position("V2/STAGNATION")
        self.assertIsNone(tick(p,1799,100.))
        self.assertEqual(tick(p,1800,100.)["reason"],"stagnation")


class JointTests(TestCase):
    def test_l1_cannot_veto_neutral_opposing_missing_or_unaligned(self):
        at,fs,rows=frame(hour("202201"))
        f=fs["USDJPY"]
        f.update(slow=0.,relative=None,mt4=dict.fromkeys(d.mt.SECONDS,-1))
        panel={FIRST:dict(A,frames="aligned"),SECOND:dict(B,signal="relative")}
        r=sim.observe(at,fs,{})
        options=list(sim.options(at,r,panel,2,[],Counter()))
        self.assertEqual({o.relation for o in options},{"neutral","missing"})
        self.assertEqual(len(options),4)
        s=study(("TR-20","ATR_BRACKET"))
        s.panel=panel
        o=next(o for o in options if o.i==FIRST and o.side==1)
        for _ in range(5):
            s.memory.record(o,"TR-20",3.,2.)
        ctx,orders,rec=s.decide(at,fs)
        self.assertEqual(rec["reason"],"enter")
        self.assertEqual(orders[-1][:3],(o,"TR-20",True))
        self.assertFalse(o.aligned)
        f["slow"]=10.
        self.assertTrue(any(t.relation=="oppose" for t in
            sim.options(at,sim.observe(at,fs,{}),panel,2,[],Counter())))

    def test_carry_unsettled_and_no_early_learning(self):
        at,fs,_=frame(hour("202201"))
        s=study(("PROTECT",))
        ctx,orders,r=s.decide(at,fs)
        o,arm,_,fee,lots=orders[0]
        path=lambda ts,px:{"USDJPY":[((ts+j*60)*1000,px,px,px,px) for j in range(60)]}
        s.process(at,fs,path(at,100.),ctx,orders)
        self.assertTrue(s.active)
        self.assertFalse(s.memory.cells)
        self.assertTrue(s.summary()["censored"])
        s.process(at+3600,{},path(at+3600,100-o.side),{},[])
        self.assertFalse(s.active)
        self.assertEqual(len(s.memory.cells[o.cell(),arm]),1)

    def test_decisions_invariant_to_future_and_unresolved(self):
        at,fs,rows=frame(hour("202201"))
        runs=[study(),study()]
        records=[]
        for s,path in zip(runs,(rows,{})):
            ctx,orders,r=s.decide(at,fs)
            records.append(r)
            s.process(at,fs,path,ctx,orders)
        self.assertEqual(*records)
        self.assertFalse(runs[1].memory.cells)
        self.assertEqual(runs[1].results["ATR_BRACKET"]["missing"],1)

    def test_entry_linking_and_missing_labels(self):
        s=study()
        s.cohorts[1]=dict(remaining=3,other={})
        s.compare(1,"TR-20",10.)
        self.assertFalse(s.paired)
        s.compare(1,"ATR_BRACKET",3.)
        self.assertEqual(s.paired["TR-20"]["delta_bp"],7.)
        s.compare(1,"TR-30",None)
        self.assertEqual(s.paired["TR-30"]["unresolved"],1)
        self.assertFalse(s.cohorts)

    def test_portfolio_held_across_hours_and_partial_not_final(self):
        at,fs,_=frame(hour("202201"))
        s=study(("TR-20",))
        ctx,orders,r=s.decide(at,fs)
        o=orders[0][0]
        # No change to the simulated funding decision until closure.
        orders=[(o,"TR-20",True,2.1,.01)]
        def path(t,price):
            return {"USDJPY":[((t+j*60)*1000,price,price,price,price) for j in range(60)]}
        s.process(at,fs,path(at,100.),ctx,orders)
        ctx,orders,r=s.decide(at+3600,fs)
        self.assertEqual(r["reason"],"hold")
        self.assertFalse(s.summary()["complete"])
        s.process(at+3600,fs,path(at+3600,100+o.side),ctx,[])
        self.assertEqual(s.counts["closed"],0)
        s.process(at+7200,{},path(at+7200,100+.7*o.side),{},[])
        self.assertEqual(s.counts["closed"],1)
        self.assertTrue(s.summary()["complete"])
        self.assertGreater(s.account.equity,d.c.t.INITIAL)

    def test_boundary_never_marks_unclosed_as_zero(self):
        s=study(("PROTECT",))
        at,fs,_=frame(hour("202201"))
        ctx,orders,r=s.decide(at,fs)
        rows={"USDJPY":[((at+j*60)*1000,100.,100.,100.,100.) for j in range(60)]}
        s.process(at,fs,rows,ctx,orders)
        s.boundary("validation")
        self.assertEqual(len(s.phases["training"]["censored"]),1)
        self.assertFalse(s.active)
        self.assertFalse(s.memory.cells)
        self.assertTrue(s.memory.unresolved)

    def test_missing_higher_frames_are_not_a_signal_gate(self):
        at,fs,_=frame(hour("202201"))
        fs["USDJPY"]["mt4"]={}
        ev=sim.observe(at,fs,{})
        offers=list(sim.options(at,ev,{FIRST:dict(A,frames="aligned")},0,[],Counter()))
        self.assertEqual({o.side for o in offers},{1,-1})
        self.assertFalse(any(o.aligned for o in offers))

    def test_sealed_continuous_replay(self):
        def plan(label):
            return dict(kind="mt4",source=dict(dataset="example",period=label),
                axes=json.loads(d.encode(list(GRID.items()))),limits=d.c.t.cap.LIMITS,cost=2.,execution=False)
        def frames(key,label,*unused):
            return [frame(d.mt.utc_time(hour(label,24*j))) for j in range(3)]
        with TemporaryDirectory() as tmp,patch.object(d.c,"load_plan",side_effect=plan), \
                patch.object(d.mt,"guard_window"),patch.object(d.mt,"month_frames",side_effect=frames):
            home=Path(tmp)
            fields=dict.fromkeys(book.FIELDS["hypothesis"],"fixture")
            fields.update(train="2022-01-01/2022-02-01",validation="2022-02-01/2022-03-01")
            h=book.append(home/"codex","hypothesis",fields)
            other=d.c.index(GRID,dict(A,end=50))
            spec=dict(plans={k:k for k in ("202201","202202")},validation="202202",
                      ids=[FIRST,SECOND,other],fixed=FIRST,seed=8,hypothesis=h,exits=["ATR_BRACKET"])
            default={k:v for k,v in spec.items() if k!="exits"}
            full=d.seal_continuous(default,home)
            full_plan=book.read(home/"dynamic"/full/"plan.json")
            self.assertEqual(full_plan["exits"],list(law.EXITS))
            self.assertEqual(full_plan["version"],"dynamic-3")
            key=d.seal_continuous(spec,home)
            root=home/"dynamic"/key
            plan_data=book.read(root/"plan.json")
            self.assertEqual(len(plan_data["candidates"]),2)
            self.assertNotIn("end",plan_data["candidates"][0][1])
            out=d.run(key,home)
            review=book.dynamic_review(out)
            self.assertFalse(review["continuous"]["execution"])
            self.assertEqual(review["summary"]["version"],"dynamic-3")
            with gzip.open(out/"decisions.jsonl.gz","rt") as stream:
                rec=json.loads(next(stream))
            self.assertIn("USDJPY",rec["l1"])
            self.assertIn("events",rec)
