"""Synthetic offline campaign tests. Standard library, both hosted runners."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fxiii import cycle_design as design, research_cycle as cycle


def feature(kind="peak", frame="H1", threshold=None):
    return dict(kind=kind, frame=frame, threshold=threshold, lag=0)


def config(number=1):
    spec = dict(source="H",pairs=["USDJPY","EURUSD"],frame="H1",inside="H4",
                signal=[feature()],given=[],train=[1],check=[2,3],match="hour",bands=[],
                outcome="rise",horizon=1)
    h = dict(id="candidate",parent=None,claim="peak",reason="idea",reject_if="unstable",
             min_obs=40,min_effect=0.1,direction=1,design=spec)
    return dict(round=number,approach="test approach",hypotheses=[h])


def save(path,obj):
    path.write_text(json.dumps(obj),encoding="utf-8")
    return cycle.digest_file(path)


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root/"ledger"
        names = {f"H_{pair}_H1.{ext}.npy":"unused" for pair in ("USDJPY","EURUSD")
                 for ext in ("bars","events")}
        self.pin = save(self.root/"manifest.json",dict(version="joint-1",outputs=names,
                        execution=False,dispatch=False,promotable=False))
        cycle.init(self.home,self.root)

    def test_limits_roles_reset(self):
        for n in range(1,97):
            info = design.slot(n)
            self.assertEqual(info["reset"],n in (25,49,73))
            self.assertEqual(info["cycle"],(n-1)//6+1)
            self.assertEqual(info["generation"],(n-1)//24+1)
        self.assertEqual(design.slot(5)["role"],"alternative")
        self.assertEqual(design.slot(96)["role"],"synthesize")
        for n in (0,97,True):
            with self.assertRaises(ValueError):
                design.slot(n)

    def test_invalid_and_duplicate(self):
        for k,v in (("pairs",["../foo"]),("source","H/.."),("train",[2]),
                    ("frame","H5"),("horizon",0),("bands",[3]),("inside","M15"),
                    ("match","eval"),("signal",[feature("future")]),("signal",[])):
            c = config()
            c["hypotheses"][0]["design"][k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                cycle.register(self.home,self.root,c)
        c = config()
        other = copy.deepcopy(c["hypotheses"][0])
        other["id"] = "copy"
        other["design"]["pairs"].reverse()
        c["hypotheses"].append(other)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            cycle.register(self.home,self.root,c)
        self.assertEqual(cycle.status(self.home)["number"],0)

    def test_manual_reset_retains_evidence(self):
        home = self.home
        cycle.register(home,self.root,config())
        with self.assertRaises(ValueError):
            cycle.register(home,self.root,config())
        cycle.transition(home,1,"pause")
        with self.assertRaises(ValueError):
            cycle.reset(home,"erase")
        cycle.transition(home,1,"abort","interrupted")
        cycle.reset(home,"sensitive rationale")
        clean = cycle.brief(home)
        self.assertTrue(clean["blind"])
        self.assertNotIn("rationale",str(clean))
        self.assertNotIn("candidate",str(clean))
        c = config(2)
        c["hypotheses"][0]["parent"] = "1/candidate"
        with self.assertRaises(ValueError):
            cycle.register(home,self.root,c)
        cycle.register(home,self.root,config(2))
        self.assertEqual(cycle.status(home)["tests_reserved"],2)
        with cycle.transaction(home) as db:
            rows = cycle.history(db)
        self.assertEqual(rows[0]["state"],"aborted")
        self.assertTrue(rows[1]["blind"])

    def test_plan_sealed_and_manifest_checked(self):
        save(self.root/"manifest.json",{})
        with self.assertRaisesRegex(ValueError,"manifest_changed"):
            cycle.register(self.home,self.root,config())
        with cycle.transaction(self.home) as db:
            db.execute("INSERT INTO rounds VALUES(1,'ready','{}','bad',NULL,NULL,NULL)")
        with self.assertRaisesRegex(ValueError,"plan_changed"):
            cycle.status(self.home)

    def test_bootstrap_existing_first(self):
        first = self.root/"first"
        first.mkdir()
        files = {"plan.json":save(first/"plan.json",dict(id="hyp",input=dict(manifest=self.pin))),
                 "analysis.json":save(first/"analysis.json",dict(plan="hyp",primary=[{}]*8))}
        save(first/"result.json",dict(round=1,cap=96,stopped=True,files=files,
             ledger=dict(hypothesis="hyp",result="res",refutation="ref")))
        db = self.root/"continued"
        cycle.init(db,self.root,first)
        status = cycle.status(db)
        self.assertEqual((status["next"]["number"],status["tests_reserved"]),(2,8))
        c = config(2)
        c["hypotheses"][0]["parent"] = "1/baseline"
        cycle.register(db,self.root,c)
        save(first/"plan.json",{})
        with self.assertRaisesRegex(ValueError,"legacy_changed"):
            cycle.init(self.root/"other",self.root,first)

    def test_periods_and_budget(self):
        h = config()["hypotheses"][0]
        rows = [dict(period=i//12+1,quarter=i,events=30,controls=50,
                     treated_sum=900+i%2,expected_sum=450.) for i in range(36)]
        score = design.evaluate(h,[rows],3)
        self.assertAlmostEqual(score["budget"],.05/288)
        self.assertTrue(score["screen"])
        self.assertFalse(score["promotable"] or score["independent"])
        for x in rows[24:]:
            x["treated_sum"] = 100
        self.assertFalse(design.evaluate(h,[rows],1)["screen"])
        self.assertFalse(design.evaluate(h,[rows[:24]],1)["screen"])
        self.assertIsNone(design.evaluate(h,[[]],1)["check"]["delta"])

    def test_comparison_and_stall(self):
        h = config()["hypotheses"][0]
        result = design.evaluate(h,[[]],1)
        reported = dict(results=[result],advance=False,tests=1)
        past = [dict(number=n,state="done",report=reported,plan=config(n)) for n in range(1,6)]
        self.assertEqual(len(cycle.comparisons(past,h,result)),5)
        self.assertEqual(cycle.comparisons(past,h,result,{"code":"changed"}),[])
        summary = cycle.summary(past,dict(number=6,state="review",plan=config(6)),[result])
        self.assertTrue(summary["reset_suggested"])
        self.assertEqual(summary["novel"],0)
        self.assertEqual(len(summary["summary"]),6)
