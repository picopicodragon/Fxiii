"""Synthetic numerical contracts, isolation and paired accounting."""
from collections import Counter
import unittest

from fxiii import fundamentals as f, macro_lab as lab

T=1704844800


def record(at,scores):
    usd=dict(bias="UP",confidence=.8,scores=scores,citations=[0])
    jpy=dict(bias="NEUTRAL",confidence=.6,scores=[],citations=[])
    data=dict(as_of=at,headlines=[dict(currencies=["USD"],published=at-60,observed=at,official=True)],
              releases=[dict(currency="USD",indicator="policy_rate",unit="%",published=at-30,
                             actual=3.,previous=2.,consensus=2.75)],calendar=[dict(scheduled=at+900)])
    return dict(at=at,valid_until=at+7200,inputs=data,id="macro:"+"a"*64,model="fixture",
                assessment=dict(currencies=dict(USD=usd,JPY=jpy)))


class QuantifiedMacro(unittest.TestCase):
    def test_sparse_parse_and_limits(self):
        self.assertEqual(f.parse(["policy:-80","h4:0","delay_min:10"]),dict(policy=-.8,h4=0,delay_min=10))
        for bad in (["hike:60","cut:60"],["policy:101"],["policy:1","policy:1"],
                    ["h4:0.1"],["importance:-1"],["price:1"],["duration_min:0"],["velocity:1"]):
            with self.assertRaises(ValueError):
                f.parse(bad)

    def test_temporal_projection_and_missing(self):
        first=f.project(record(T-3600,["pressure:40"]))
        snap=f.project(record(T,["pressure:70","h4:55","d1:-10"]),[first])
        m=f.pair(snap,"USDJPY",T)
        leg=m["legs"]["USD"]
        self.assertAlmostEqual(leg["velocity"],.3)
        self.assertEqual(leg["run_hours"],1)
        self.assertEqual(leg["agreement"],.5)
        self.assertEqual(leg["policy_rate_pct"],3)
        self.assertEqual(leg["surprise_raw"],.25)
        self.assertIsNone(leg["surprise_z"])
        self.assertIsNone(m["gaps"]["policy_rate_pct"])
        self.assertEqual(f.evaluate(m,"USDJPY",T)["risk"],1)
        self.assertGreater(f.evaluate(m,"USDJPY",T)["pressure"],0)
        self.assertIsNone(f.pair(snap,"USDJPY",T-1))
        self.assertIsNone(f.pair(snap,"USDJPY",T+7200))
        snap["legs"]["JPY"]=f.leg()
        self.assertIsNone(f.evaluate(f.pair(snap,"USDJPY",T),"USDJPY",T))
        leg["published"]=T+1
        with self.assertRaises(ValueError):
            f.validate(f.pair(snap,"USDJPY",T),"USDJPY",T)

    def test_decay_and_tampering(self):
        snap=f.project(record(T,["delay_min:2","duration_min:15","half_life_min:5"]))
        m=f.pair(snap,"USDJPY",T)
        self.assertIsNone(f.evaluate(m,"USDJPY",T))
        v=f.evaluate(m,"USDJPY",T+60)["pressure"]
        self.assertLess(f.evaluate(m,"USDJPY",T+360)["pressure"],v/2)
        self.assertIsNone(f.evaluate(m,"USDJPY",T+840))
        m["gaps"]["h4"]=1
        with self.assertRaises(ValueError):
            f.validate(m,"USDJPY",T)

    def test_scenario_separation_and_reproducibility(self):
        for name in (*lab.CAUSAL,*lab.FUTURE,"grid_349999"):
            m=lab.synthetic(name,"USDJPY",T,1,1)
            self.assertEqual(m,lab.synthetic(name,"USDJPY",T,1,1))
            if m:
                f.validate(m,"USDJPY",T,offline=True)
                with self.assertRaises(ValueError):
                    f.validate(m,"USDJPY",T)
            if name in lab.FUTURE:
                self.assertIsNone(lab.synthetic(name,"USDJPY",T,1))
            else:
                self.assertEqual(m,lab.synthetic(name,"USDJPY",T,1,-1))
        self.assertEqual(lab.synthetic("persistent","EURJPY",T,4)["legs"]["JPY"],
                         lab.synthetic("persistent","USDJPY",T,4)["legs"]["JPY"])
        self.assertIsNone(lab.synthetic("stale","USDJPY",T,1))
        for name,d in (("oracle",1),("inverse",-1)):
            m=lab.synthetic(name,"USDJPY",T,4,1)
            self.assertEqual(m["legs"]["USD"]["direction"],d)

    def test_design(self):
        self.assertEqual(lab.TOTAL,350000)
        a=lab.design(36,"grid",0,32,1)
        b=lab.design(36,"grid",32,32,1)
        self.assertEqual(len(set(a["names"]+b["names"])),64)
        self.assertIn("search036",a["policies"])
        self.assertEqual(set(lab.levels(lab.TOTAL-1).values()),{1})
        with self.assertRaises(ValueError):
            lab.design(1,"grid",lab.TOTAL-1,2,1)
        self.assertFalse(set(lab.CAUSAL)&set(lab.FUTURE))
        self.assertFalse(lab.design(1,"diagnostic",0,1,1)["promotable"])

    def test_outcomes_never_impute(self):
        control=dict(net=10.,fees=2.,counts={},entries=1,exits=[],exposure=0.)
        wait=dict(control,entries=0,net=0.,fees=0.)
        c=lab.compare(control,wait,[],[("wait",None,None)])
        self.assertEqual((c["worse"],c["lost_opportunity"],c["waits_without_entry"]),(1,1,1))
        self.assertEqual(lab.compare(dict(control,net=-1.),wait,[],[])["loss_avoided"],1)
        self.assertEqual(lab.compare(wait,control,[],[])["new_profit"],1)
        self.assertEqual(lab.compare(control,dict(wait,net=None),[],[])["unresolved"],1)
        self.assertIsNone(lab.report(Counter(unresolved=1))["mean_delta"])
