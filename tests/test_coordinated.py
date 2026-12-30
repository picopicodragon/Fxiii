"""Synthetic sequential search and anti-leakage checks."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from fxiii import search_audit as a, scout as s, coverage as c
from fxiii.scout_memory import Memory, evidence


GRID=dict(signal=["trend","reverse"],policy=["strength","contrarian"],
          regime=["range","trend"],end=list(range(53)))
SIZE=c.size(GRID)


def train(ids):
    return {i:evidence([(1,i%5-2,0,1,0),(1,i%7,0,1,i%13==0)]) for i in ids}


class CoordinatedTests(TestCase):
    def test_reliability_and_dynamic_budget(self):
        win=(2,1,0,1,0)
        loss=(-1,-2,0,1,0)
        gap=(2,1,0,1,1)
        for row in (win,loss):
            self.assertLess(evidence([row,gap])[0],evidence([row])[0])
        self.assertIsNone(evidence([gap])[0])
        self.assertGreater(evidence([loss,win])[2]["recent"],0)
        memory=Memory()
        memory.tried.add(1)
        memory.counts.update(dict.fromkeys(s.QUOTA,100))
        memory.reward["regime"]=90
        for n in (1,23,200,13000):
            counts=memory.allocation(s.QUOTA,n)
            self.assertEqual(sum(counts.values()),n)
            if n>=200:
                self.assertTrue(min(counts.values())>0)
                self.assertGreater(counts["regime"],counts["cover"])
                self.assertGreaterEqual(counts["random"],.35*n)

    def test_validation_cannot_change_future_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(label,sign):
                state=Memory()
                locks=[]
                for j in range(3):
                    root=Path(tmp)/label/str(j)
                    def validate(ids):
                        return {i:a.outcome([(sign,sign,0,1,0)]) for i in ids}
                    result=a.trial(root,dict(budget=200,seed=j,priors=[]),GRID,
                                   train,validate,memory=state)
                    lock=json.loads((root/"locked.json").read_text())
                    self.assertFalse(state.tried.intersection(lock["audit"]))
                    self.assertEqual(result["unique"],[200,200,24][j])
                    if j==1:
                        self.assertTrue(lock["design"]["sparse"])
                        self.assertTrue(any(r["method"]=="genetic" and isinstance(r["parent"],int)
                                            for r in lock["proposals"].values()))
                    locks.append(result["lock"])
                self.assertEqual(state.control,set(range(SIZE)))
                self.assertEqual(state.tried,state.control)
                return locks
            positive=run("pos",1)
            self.assertEqual(positive,run("neg",-1))
            with patch.object(s,"explore",side_effect=AssertionError):
                self.assertEqual(positive,run("pos",1))

    def test_one_remaining_and_full_budget(self):
        state=Memory()
        state.tried.update(range(SIZE-1))
        self.assertEqual(set(s.explore(GRID,train,200,33,memory=state)[0]),{SIZE-1})
        self.assertEqual(len(s.explore(GRID,train,500,3)[0]),SIZE)

    def test_mesh_exhaustion_and_supplementary_hits(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(c,"HOME",Path(tmp)), \
             patch.object(a,"mesh_windows",return_value=GRID), \
             patch.object(a,"mesh_points",side_effect=lambda name,ids:dict.fromkeys(ids,(2,1,0,1,0))), \
             patch("sys.argv",["search_audit","--runs","5","--budget","200","--train-count","2","a","b","c"]):
            a.main()
            root=next(Path(tmp).glob("series-*"))
            rows=json.loads((root/"cumulative.json").read_text())["metrics"]
            self.assertEqual(len(rows),3)
            self.assertGreater(rows[0]["additional_hits"],0)
            self.assertEqual(rows[-1]["additional_hits"],0)
            self.assertEqual(rows[-1]["remaining_configs"],0)
            self.assertEqual(rows[-1]["cumulative_hits"],SIZE)
            self.assertEqual(rows[-1]["advantage"],0)
            self.assertEqual(json.loads((root/"observed.json").read_text())["main"],list(range(SIZE)))
