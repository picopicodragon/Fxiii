"""Offline synthetic bars only. Run on hosted runners with NumPy installed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from fxiii import cycle_matrix as matrix, research_cycle as cycle, joint_study as study
from fxiii.mt4_bars import period_range


def bars(year, n=720):
    t = period_range(str(year)+"01")[0]+np.arange(n)*3600
    p = 100+np.sin(np.arange(n)*.5)
    v = np.resize([10,50,20,30,40],n)
    return np.rec.fromarrays([t,np.full(n,60),p,p+.5,p-.5,p+.1,v],names="t,n,o,h,l,c,v")


def event(a):
    return np.column_stack((study.turns(a,3600),np.zeros(len(a),dtype="u1")))


def feature(kind="peak",threshold=None):
    return dict(frame="H1",lag=0,kind=kind,threshold=threshold)


def plan(n):
    spec = dict(source="H",pairs=["USDJPY","EURUSD"],frame="H1",inside="H4",signal=[feature()],
                given=[],train=[1],check=[2,3],match="hour",bands=[],outcome="rise",horizon=1)
    h = dict(id="a",parent=None,claim="peak",reason="test",reject_if="unstable",
             direction=1,min_effect=0,min_obs=40,design=spec)
    return dict(round=n,approach="synthetic",hypotheses=[h])


class CycleSmoke(unittest.TestCase):
    def test_known_only(self):
        a = bars(2020,30)
        now = np.array([a.t[8]])
        for kind,cut in (("surge",1.1),("quiet",.5),("stall",.8),("peak",None),("high",None)):
            future = a.copy()
            future.v[8:] = 2000
            future.h[8:] *= 2
            def observation(s):
                return matrix.feature({"H1":(s,event(s))},feature(kind,cut),now,"H",a.t[0])
            original = observation(a)
            self.assertTrue(original[0][0])
            np.testing.assert_array_equal(observation(future),original)
        a.n[7] = 50
        self.assertFalse(observation(a)[0][0])
        a.n[7] = 60
        a.t[6:] += 3600
        self.assertFalse(observation(a)[0][0])

    def test_matched_and_empty(self):
        result = matrix.matched(np.array([0,0,0,1,2]),np.array([True,False,False,True,False]),
                                np.array([30.,10.,20.,40.,100.]))
        self.assertEqual(result,dict(events=1,controls=2,treated_sum=30.,expected_sum=15.))
        d = plan(1)["hypotheses"][0]["design"]
        a = bars(2020)
        frames = {"H1":(a,event(a))}
        for kind in ("high","low","move","rise","fall","return"):
            d.update(outcome=kind,horizon=0 if kind in ("high","low") else 1)
            self.assertTrue(matrix.analyze(frames,d))
        d["bands"] = [1]
        self.assertEqual(matrix.analyze(frames,d),[])
        d.update(bands=[],signal=[feature("surge",1.1),feature("stall",1.1)],match="hour_range")
        self.assertTrue(matrix.analyze(frames,d))

    def test_continuation_and_recovery(self):
        from fxiii import research_followup as follow
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = np.concatenate([bars(y) for y in (2012,2018,2024)])
            outputs = {}
            for pair in ("USDJPY","EURUSD"):
                for kind,arr in (("bars",a),("events",event(a))):
                    path = root/f"H_{pair}_H1.{kind}.npy"
                    np.save(path,arr,allow_pickle=False)
                    outputs[path.name] = cycle.digest_file(path)
            (root/"manifest.json").write_text(json.dumps(dict(version="joint-1",outputs=outputs,
                execution=False,dispatch=False,promotable=False)))
            home = root/"home"
            cycle.init(home,root)
            initial = plan(1)
            initial["researcher"] = dict(model="fixture",effort="xhigh")
            cycle.register(home,root,initial)
            cycle.run(home,root,1,limit=1)
            self.assertEqual(cycle.status(home)["completed_parts"],1)
            self.assertEqual(cycle.status(home)["state"],"paused")
            def marks():
                with cycle.transaction(home) as db:
                    return [int(r[0]) for r in db.execute(
                        "SELECT detail FROM journal WHERE number=1 AND action='progress' ORDER BY rowid")]
            self.assertEqual(marks(),[10,20,30,40,50])
            # Mock.call_args would keep the read-only mappings locked on Windows.
            calls = []
            analyze = matrix.analyze
            def counted(frames, design):
                calls.append(design["frame"])
                return analyze(frames, design)
            with patch.object(matrix,"analyze",new=counted):
                cycle.run(home,root,1,resume=True)
            self.assertEqual(calls,["H1"])
            self.assertEqual(cycle.status(home)["state"],"review")
            self.assertEqual(marks(),list(range(10,100,10)))
            with self.assertRaises(ValueError):
                cycle.register(home,root,plan(2))
            first = dict(finding="weak",limitations="synthetic",counterexample="flat",next="repeat")
            with self.assertRaises(ValueError):
                cycle.review(home,1,first)
            first["assessments"] = {"a":dict(verdict="hold",explanation="tiny",tags=["gap"])}
            cycle.review(home,1,first)
            before = cycle.status(home)
            ticket = follow.execute(home,"task",data=dict(mode="blind",refs=["1/a"]))["id"]
            design = dict(claim="test",reason="idea",reject_if="flat",direction=1,
                          min_effect=0,min_obs=40)
            follow.execute(home,"freeze",key=ticket,data=dict(researcher=dict(model="fixture",effort="max"),
                                                            proposals={"T1":design}))
            replay = follow.execute(home,"replicate",key=ticket,root=root)
            self.assertGreater(replay["data"]["T1"]["check"]["events"],0)
            self.assertEqual(before,cycle.status(home))
            cfg = plan(2)
            cfg["hypotheses"][0]["parent"] = "1/a"
            cycle.register(home,root,cfg)
            cycle.run(home,root,2)
            with cycle.transaction(home) as db:
                result = cycle.latest(db)["report"]["results"][0]
                self.assertEqual(result["comparisons"][0]["difference"],0.)
                self.assertFalse(result["promotable"])
            cycle.review(home,2,dict(finding="same",limitations="used",counterexample="flat",next="stop"))
            cycle.register(home,root,plan(3))
            with path.open("ab") as f:
                f.write(b"corruption")
            with self.assertRaisesRegex(ValueError,"changed_series"):
                cycle.run(home,root,3)
            self.assertEqual(cycle.status(home)["state"],"paused")


if __name__ == "__main__":
    unittest.main()
