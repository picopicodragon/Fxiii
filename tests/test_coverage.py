import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
from fxiii import coverage as c


class CoverageTests(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(c.size(c.M1),233280)
        for grid in (c.M1,c.mesh_grid()):
            for i in (0,1,383,c.size(grid)-1):
                self.assertEqual(c.index(grid,c.config(grid,i)),i)
            with self.assertRaises(ValueError):
                c.config(grid,c.size(grid))
        self.assertTrue(set(c.t.L1)<=set(c.SIGNALS))
        self.assertTrue(set(c.t.L2)<=set(c.POLICIES))

    def test_prior_and_mask(self):
        def bars(h):
            return [((h*60+i)*60000,150.,150.02,149.99,150.01) for i in range(60)]
        fs=c.t.factors({"USDJPY":bars(0)})
        c.lab.signals(bars(0),fs["USDJPY"])
        frames=c.prepared([(3600,fs,{"USDJPY":bars(1)})])
        cfg=dict(zip(c.lab.GRID,c.lab.BASE))
        r=c.evaluate_m1(frames,cfg,{})
        self.assertEqual(r["modeled_jpy"],c.lab.evaluate(frames,c.lab.BASE)["modeled_jpy"])
        self.assertEqual(c.evaluate_m1(frames,dict(cfg,signal="online"),{})["status"],"no_matching_evidence")
        mesh=dict(c.core.DEFAULT,signal="trend",policy="strength")
        self.assertEqual(c.recorded(mesh,frames,[],{})["status"],"no_matching_evidence")
        row=dict(at=3610,symbol="USDJPY",side="BUY",horizon=1800,sources={},received_at=3611,
                 selectors={},features={},policy_evidence={},outcome=None,long_outcome=None)
        self.assertEqual(c.recorded(mesh,frames,[row],{})["status"],"missing")
        self.assertEqual(c.recorded(dict(mesh,veto="SKIP"),frames,[row],{})["status"],"pass")

    def test_resume(self):
        with TemporaryDirectory() as root,patch.object(c,"HOME",Path(root)):
            name=c.freeze("m1",{},c.M1)
            with closing(c.ledger(c.HOME/(name+".sqlite3"))) as db,db:
                db.executemany("INSERT INTO results VALUES(?,?,?)",[(0,"filled","{}"),(2,"missing","{}")])
            state=c.execute(name,0,1,0)
            self.assertEqual(state["first_unattempted"],1)
            self.assertEqual(state["evaluated"],1)
            self.assertEqual(state["unattempted"],state["total"]-2)
            with self.assertRaises(ValueError):
                c.execute(name,10001,1,0)
