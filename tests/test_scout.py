from collections import Counter
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from fxiii import scout as s, search_audit as a, fast_price as fast, coverage as c


def train(ids):
    return {i:(float(i%19),[i%5,i%3,-i%7]) for i in ids}


class ScoutTests(TestCase):
    def test_quota_and_repeatability(self):
        observations=set()
        def unique(ids):
            self.assertFalse(observations.intersection(ids))
            observations.update(ids)
            return train(ids)
        result=s.explore(fast.GRID,unique,500,3)
        trace,design,nominated=result
        self.assertEqual(result,s.explore(fast.GRID,train,500,3))
        self.assertEqual(len(observations),500)
        self.assertEqual(design["design_attempted"],150)
        actual=Counter(x["method"] for x in trace.values())
        for k,v in s.QUOTA.items():
            self.assertEqual(actual[k]+design["fallback"].get(k,0),v*5)
            self.assertTrue(nominated[k])
        self.assertEqual(design["waves"][-1],500)
        self.assertEqual(sum(s.QUOTA.values()),100)
        self.assertTrue(any(x["method"]=="hypothesis" and isinstance(x["parent"],dict)
                            for x in trace.values()))

    def test_no_evidence_retains_budget(self):
        trace,design,_=s.explore(c.mesh_grid(),lambda ids:dict.fromkeys(ids,(None,[])),200,11)
        self.assertEqual(len(trace),200)
        self.assertGreater(design["fallback"]["bayes"],0)
        self.assertTrue(all(x["score"] is None for x in trace.values()))

    def test_opposites_and_diversity(self):
        x=dict(policy="strength",signal="trend")
        self.assertEqual(s.inverse(s.inverse(x)),x)
        self.assertIsNone(s.inverse(dict(signal="relative",policy="recent")))
        self.assertAlmostEqual(s.contrast([1,2,3,None],[3,2,1,99]),2)
        self.assertEqual(s.contrast([1,None,3],[3,2,1]),0)

    def test_lock_and_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def validate(ids):
                self.assertTrue((root/"locked.json").is_file())
                return {i:a.outcome([(1,1,0,1,0)]*4) for i in ids}
            plan=dict(budget=200,seed=4,priors=[])
            grid=dict(signal=["trend","reverse"],policy=["strength","contrarian"],
                      regime=["range","trend"],end=list(range(50)))
            result=a.trial(root,plan,grid,train,validate,lambda:set(range(400)))
            self.assertEqual(result["reference"]["missed"],200)
            self.assertEqual(result["reference"]["recall"],.5)
            self.assertEqual(result["reference"]["same_budget_random_hits"],200)
            self.assertEqual(result["audit"]["hits"],10)
            self.assertEqual(result["bonferroni_diagnostic"],[])
            locked=json.loads((root/"locked.json").read_text())
            self.assertFalse(set(map(int,locked["proposals"])).intersection(locked["audit"]))
            self.assertEqual(sum(r["new_hits"] for r in result["marginal"]),200)
            with self.assertRaises(ValueError):
                a.trial(root,dict(plan,seed=6),grid,train,validate)

    def test_gaps_and_cost(self):
        self.assertFalse(a.outcome([(5,-1,0,9,0)])["hit"])
        self.assertFalse(a.outcome([(5,4,0,9,1)])["usable"])
        self.assertFalse(a.outcome([(0,0,0,0,0)])["hit"])
        self.assertIsNone(a.training([(5,4,0,9,1)])[0])
        self.assertIsNone(a.ratio(0,0))
        self.assertEqual(a.price_point((1.,.1,.01,0,0,0,3,2,1,0)),(1.,.1,10000.,3,3))

    def test_priors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"ideas.json"
            cfg=c.config(fast.GRID,1)
            p.write_text(json.dumps([cfg,cfg]))
            self.assertEqual(a.prior_ids(p,fast.GRID),[1])
            p.write_text(json.dumps([dict(cfg,stop=True)]))
            with self.assertRaises(ValueError):
                a.prior_ids(p,fast.GRID)

    def test_windows(self):
        def plan(i):
            return dict(kind="mesh",axes=[["x",[1,2]]],execution=False,
                        source=dict(start=10*i,end=10*i+8,cutoff=10*i+10))
        with patch.object(c,"load_plan",side_effect=plan):
            self.assertEqual(a.mesh_windows([1,2,3],2),dict(x=[1,2]))
            with self.assertRaises(ValueError):
                a.mesh_windows([1,2,2],2)

    def test_price_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            plans={p:p for p in a.hp.range_of("201001","201512")}
            grid=dict(signal=["trend","reverse"],policy=["strength","contrarian"],
                      regime=["range","trend"],end=list(range(50)))
            for p in plans:
                (root/p).mkdir()
                (root/p/"results.bin").write_bytes(fast.RECORD.pack(2,1,0,0,0,2,1,0,0,0)*400)
            with patch.object(fast,"verify_plan"),patch.object(fast,"verified",return_value={"sha256":"fixture"}), \
                    patch.object(fast,"TOTAL",400),patch.object(fast,"GRID",grid):
                dest=a.price(root,dict(plans=plans,ids=[0],key="fixture"),200)
            for year in (2013,2014,2015):
                plan=json.loads((dest/str(year)/"plan.json").read_text())
                self.assertLess(max(plan["train"]),min(plan["validation"]))
                self.assertEqual(len(plan["validation"]),12)
                summary=json.loads((dest/str(year)/"summary.json").read_text())
                self.assertEqual(summary["reference"]["recall"],.5)
