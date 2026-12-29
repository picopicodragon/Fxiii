import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fxiii.mesh import search as s, core as m
from fxiii.research import ResearchLedger

SOURCE="source/forecast/momentum"


def event(t):
    q=[dict(at=t+i,bid=101+i*.0001,ask=101.001+i*.0001) for i in range(1,3720,30)]
    return dict(symbol="EURJPY",side="BUY",at=t,horizon=3600,features=dict(condition="trend",atr_bp=50),
        selectors=dict(spread_bp=1),sources={SOURCE:dict(decision="accepted")},policy_evidence={},
        outcome=m.factors(q,[],t,3600,"BUY",.1,"paper"),long_outcome=None)


class SearchTests(unittest.TestCase):
    def test_screening_reproducible(self):
        rows=[event(100*m.DAY+i*3600) for i in range(10)]
        grid=s.axes([SOURCE])
        self.assertEqual(len({m.encode(s.unpack(i,grid)) for i in range(1000)}),1000)
        a,b=[s.search({SOURCE:rows},88,lambda *args:None,2500,80,20) for _ in range(2)]
        self.assertEqual(a,b)
        chosen,audit=a
        self.assertGreater(len(chosen),0)
        self.assertLessEqual(len(chosen),20)
        self.assertEqual(audit["screened"],2500)
        self.assertGreater(audit["usable"],0)
        c=dict(m.DEFAULT,direction=SOURCE)
        self.assertEqual(s.daily(rows,c)["counts"]["filled"],10)
        c.update(regime="HIGH_VOL")
        self.assertEqual(s.daily(rows,c)["input_missing"],10)
        c.update(regime="RANGE")
        self.assertEqual(s.daily(rows,c)["counts"]["skipped"],10)

    def test_no_lookahead_and_power(self):
        with TemporaryDirectory() as d:
            ledger=ResearchLedger(Path(d)/"mesh.sqlite3")
            t=m.DAY*100
            with ledger.db() as db:
                for delta in (0,60):
                    r=event(t+delta)
                    db.execute("INSERT INTO mesh_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (*ledger.key,r["symbol"],"BUY",t+delta,3600,m.encode(r["sources"]),m.encode(r["features"]),
                         m.encode(r["selectors"]),"{}",.1,t+delta,m.encode(r["outcome"]),t+5000,None,None))
                (_,rows),=s.read_paths(db,t,t+3600,t+4000,96,1)
                self.assertEqual(len(rows),1)
                self.assertIsNone(rows[0]["outcome"])
                (_,rows),=s.read_paths(db,t,t+3600,t+6000,96,1)
                self.assertIsNotNone(rows[0]["outcome"])
                with closing(sqlite3.connect(":memory:")) as out:
                    out.executescript(s.SCHEMA)
                    out.execute("INSERT INTO finalists VALUES(1,'x',?,1)",(m.encode(dict(m.DEFAULT,direction=SOURCE)),))
                    with patch.object(s,"WINDOW",2):
                        for _ in range(2):
                            s.advance(out,db,1,100,106*m.DAY)
                    self.assertEqual(out.execute("SELECT count(*) FROM daily").fetchone()[0],4)
                    self.assertEqual(out.execute("SELECT count(*) FROM reviews WHERE verdict='insufficient_power'").fetchone()[0],2)
        sample=s.daily([event(t)],dict(m.DEFAULT,direction=SOURCE))
        verdict,details=s.assess([(i,sample) for i in range(10)],1000,1)
        self.assertEqual(verdict,"insufficient_power")
        self.assertEqual(details["required"],17)
