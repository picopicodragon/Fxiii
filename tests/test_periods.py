from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import tempfile
from unittest import TestCase
from unittest.mock import patch

from fxiii import history as h, history_periods as p, three_layer as t
from fxiii import coverage, mt4_bars as mt, tick_backfill as ticks


class HistoryPeriods(TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.db=sqlite3.connect(self.root/"history.sqlite3")
        self.addCleanup(self.db.close)
        self.db.executescript(h.SCHEMA)

    def add(self,s,period,state="checked"):
        with self.db:
            self.db.execute("INSERT INTO archive(symbol,kind,period,state,digest) VALUES(?,'M1',?,?,?)",
                            (s,period,state,s+period))

    def test_fallback(self):
        self.add("A","202402")
        self.add("B","202402","partial")
        self.add("A","2024")
        with self.assertRaises(ValueError):
            t.resolve(self.db,"202402",("A","B"))
        self.add("B","2024")
        self.assertEqual(t.resolve(self.db,"202402",("A","B")),("2024",{"A":"A2024","B":"B2024"}))
        self.assertEqual(t.resolve(self.db,"202402",("A",))[0],"202402")
        with self.assertRaises(ValueError):
            t.resolve(self.db,"2009",("A",))

    def test_clip(self):
        def stamp(s):
            return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()*1000)
        data=[(stamp(d),) for d in ("2024-02-01T04:59","2024-02-01T05:00","2024-03-01T04:59","2024-03-01T05:00")]
        self.assertEqual(list(t.clip(data,"202402")),data[1:3])
        self.assertEqual(list(t.clip(data,"202403")),data[3:])
        self.assertEqual(p.range_of("202012","202102"),["202012","202101","202102"])
        with self.assertRaises(ValueError):
            p.range_of("200912","201001")

    def test_server(self):
        rows=[("2009","x",1),("2010","y",1),("2012","z",1)]
        for label,expected in (("201001",True),("201012",True),("201101",False),
                               ("201201",False),("201204",False),("201207",True)):
            self.assertEqual(p.coverage(rows,label,mt.period_range(label)),expected)
        self.assertEqual(p.source_period(rows,"201012"),"2010")

    def test_subset(self):
        self.add("A","2010")
        sources={"A":[("2009","x",1),("2010","A2010",1)],"B":[("2010","y",1)]}
        with patch.object(t,"ROOT",self.root),patch.object(t,"PAIRS",("A","B")), \
             patch.object(mt,"manifest",return_value={"archives":sources}):
            with self.assertRaises(ValueError):
                coverage.reserve_month("201001",dataset="test")
            got=coverage.reserve_month("201001",dataset="test",available=True)
            self.assertEqual(got["symbols"],["A"])
            self.assertEqual(got["archive_period"],"2010")

    def test_protection(self):
        p.reserve(self.root,"202401","old")
        with closing(sqlite3.connect(self.root/"strategy-lab"/"registry.sqlite3")) as db:
            with db:
                db.execute("INSERT INTO seen VALUES('202409','final','reserved')")
            for label in ("2024","202409","202501"):
                with self.assertRaises(ValueError):
                    p.reserve(self.root,label,"new",warmup=len(label)==6)
            self.assertEqual(db.execute("SELECT count(*) FROM seen").fetchone()[0],2)

    def test_stage(self):
        db=self.db
        db.execute("ATTACH DATABASE ':memory:' AS stage")
        for name in ("archive","quality"):
            db.execute(f"CREATE TABLE stage.{name} AS SELECT * FROM main.{name}")
        db.execute("INSERT INTO stage.archive VALUES('A','T','202012','checked','x',2,1,2,0,0,0)")
        db.commit()
        ticks.publish(db)
        ticks.publish(db)
        self.assertEqual(db.execute("SELECT digest FROM archive").fetchall(),[("x",)])
        jobs=list(ticks.jobs("202012","202101"))
        self.assertEqual((jobs[0][1],jobs[-1][1]),("202101","202012"))
