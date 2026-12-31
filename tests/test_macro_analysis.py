"""Known contrasts, common support and frozen tuning decisions. No external data."""
from collections import Counter,defaultdict
from itertools import combinations
import unittest

from fxiii import macro_analysis as a, macro_lab as lab


def metric(delta):
    c=Counter()
    for w in range(10):
        for _ in range(4):
            a.add({"test":c},"test",w,delta)
    return a.describe(c)


class Attribution(unittest.TestCase):
    def test_orthogonality_and_effect_sizes(self):
        for full in (False,True):
            design=a.factorial(full)
            self.assertEqual(len(design),256 if full else 64)
            cols=a.columns(design)
            self.assertEqual(len(cols),36)
            for x,y in combinations(cols.values(),2):
                self.assertEqual(sum(i*j for i,j in zip(x,y)),0)
            rows={}
            for name,r in design.items():
                self.assertEqual(len(lab.levels(int(name[5:]))),8)
                rows[name,"full"]=Counter(paired=1,delta=6+2*r[0]-3*r[2]+4*r[1]*r[4])
            out=defaultdict(Counter)
            a.effects(out,1,rows,cols,["full"])
            eff=a.summarize(out)["effects"]["full"]
            self.assertEqual(eff["direction"]["mean_delta"],4)
            self.assertEqual(eff["duration"]["mean_delta"],-6)
            self.assertEqual(eff["confidence:uncertainty"]["mean_delta"],16)
            self.assertEqual(eff["age"]["mean_delta"],0)
            rows[name,"full"]["paired"]=0
            a.effects(out,2,rows,cols,["full"])
            self.assertEqual(out["effect","age","full"]["episodes"],1)

    def test_common_episode_multiple_seeds(self):
        settings=lab.design(1,"stress",0,1,2)
        samples=[{(n,p):Counter(paired=1,known=1,delta=i) for n in settings["names"] for p in a.ARMS}
                 for i in (2,4)]
        samples[0]["random","macro_contrary"]["paired"]=0
        out=defaultdict(Counter)
        a.observe(out,1,["all"],samples,settings,{})
        result=a.summarize(out)["profiles"]
        self.assertEqual(result["random"]["all"]["full"]["n"],0)
        self.assertEqual(result["persistent"]["all"]["full"]["n"],1)
        self.assertEqual(result["persistent"]["all"]["full"]["mean_delta"],3)

    def test_threshold_and_nonmonotone_curve(self):
        curve=[metric(x) for x in (-1,1,-1,1,1,1,1,1)]
        self.assertEqual(a.threshold(curve),55)
        self.assertIsNone(a.threshold([None,*curve[1:]]))
        self.assertIsNone(a.threshold([*curve[:-1],metric(0)]))
        data=dict(profiles={n:{"all":{p:v for p in a.ARMS}} for n,v in zip(a.TIERS,curve)},effects={})
        plan=a.decide(data)
        self.assertFalse(plan["candidates"])
        data["profiles"][a.TIERS[-1]]["all"]["full"]=metric(-1)
        result=a.confirm(plan,data)
        item=next(r for r in result["diagnostic_curves"] if r["policy"]=="full")
        self.assertEqual((item["target_pct"],item["status"]),(55,"refuted"))

    def test_frozen_choice_and_refutation(self):
        arms={p:metric(1 if p=="macro_contrary" else 0) for p in a.ARMS}
        training=dict(profiles={"persistent":{"pair/USDJPY":arms}},effects={})
        plan=a.decide(training)
        arms2={p:metric(3 if p=="full" else -1) for p in a.ARMS}
        validation=dict(profiles={"persistent":{"pair/USDJPY":arms2}},effects={})
        packet=a.handoff("test",lab.design(2,"stress",0,1,1),dict(tuning=training,validation=validation),plan)
        self.assertFalse(packet["promotable"])
        task,=packet["review"]
        self.assertEqual((task["policy"],task["status"]),("macro_contrary","refuted"))
        self.assertEqual(a.choose({p:metric(0) for p in a.ARMS}),"macro_ignore")

    def test_week_dependence_and_insufficient_evidence(self):
        out=defaultdict(Counter)
        for i in range(40):
            a.add(out,"profile",i//4,100 if i==0 else -1)
        self.assertFalse(a.describe(out["profile"])["robust"])
        self.assertIsNone(a.choose({p:a.describe(Counter()) for p in a.ARMS}))
        with self.assertRaises(ValueError):
            lab.design(1,"screen",0,1,2)
