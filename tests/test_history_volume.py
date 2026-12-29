import sqlite3
from unittest import TestCase
from fxiii import history_volume as hv


class HistoricalVolume(TestCase):
    def test_tick_count(self):
        rows=[b"20260501 090000123,1,2,0"]*2+[b"20260501 090030999,2,1,0"]
        result=hv.extract(rows,"202605",True)
        self.assertEqual(result[0][1:],(2,1))
        self.assertEqual(hv.extract(rows[:2],"202605",False)[0][1:],(2,0))
        with self.assertRaises(ValueError):
            hv.extract(rows,"202604",True)

    def test_roll(self):
        bars=[(0,2,1,1,0,1),(60,4,1,0,1,0),(360,7,1,0,0,1)]
        self.assertEqual(list(hv.roll(bars,300)),[(0,6,2,1,1,1),(300,7,1,0,0,1)])

    def test_match(self):
        db=sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""ATTACH DATABASE ':memory:' AS activity;
            CREATE TABLE main.H1(t,n);
            CREATE TABLE activity.H1(t,v,n,bad,partial,matched);
            INSERT INTO main.H1 VALUES(0,60),(1,60),(2,59),(3,60),(4,60);
            INSERT INTO activity.H1 VALUES(0,55,60,0,0,60),(1,12,60,1,0,60),
                (2,10,60,0,0,59),(3,90,60,0,1,60),(4,33,59,0,0,59);""")
        self.assertEqual(hv.values(db,"H1",0,4),{0:55})
        self.assertEqual(hv.values(db,"H1",0,4,"interval"),{0:55,2:10})
        self.assertEqual(hv.values(db,"H1",0,1,"interval"),{0:55})

    def test_relative(self):
        samples=[{"v":2} for _ in range(20)]+[{"v":10}]
        frames={"M1":{"bars":samples}}
        self.assertEqual(hv.ratios(frames),{"M1":5})
        samples[5]["v"]=None
        self.assertEqual(hv.ratios(frames),{})
