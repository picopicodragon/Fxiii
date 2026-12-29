import lzma
import sqlite3
import unittest
from contextlib import closing
from fxiii import dukascopy as d

T=1735689600


def raw():
    return lzma.compress(b"".join(d.TICK.pack(ms,151002,151000,4.,3.)
                        for ms in (0,1000,1000,61000,121000,181000)),format=lzma.FORMAT_ALONE)


class DukascopyTests(unittest.TestCase):
    def test_archive(self):
        self.assertEqual(d.location("USDJPY",T),"/datafeed/USDJPY/2025/00/01/00h_ticks.bi5")
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(d.SCHEMA)
            self.assertEqual(d.step(db,"USDJPY",T,lambda *_:(200,None,raw())),"ok")
            ticks=list(d.read(db,"USDJPY",T,T+3600))
            self.assertEqual(ticks[0],(T*1000,151,151.002))
            self.assertEqual(next(d.bars(ticks))["v"],3)
            result=d.replay(ticks,T,180,"BUY",.1)
            self.assertFalse(result["execution"])
            self.assertIsNone(result["total_net"])
            self.assertEqual(result["outcome"]["immediate"]["at"],T+1)
            with self.assertRaises(ValueError):
                list(d.read(db,"USDJPY",T,T+7200))
            db.execute("UPDATE hours SET digest='wrong'")
            with self.assertRaises(ValueError):
                list(d.read(db,"USDJPY",T,T+3600))

    def test_fail_closed(self):
        for ms,ask,bid in [(3600000,4,3),(1,1,2),(1,2,0)]:
            with self.assertRaises(ValueError):
                d.decode("EURUSD",T,lzma.compress(d.TICK.pack(ms,ask,bid,1.,1.)))
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(d.SCHEMA)
            self.assertEqual(d.step(db,"EURUSD",T,lambda *_:(429,"7200",b""),lambda:T),"rate_limited")
            self.assertEqual(d.step(db,"USDJPY",T,lambda *_:self.fail(),lambda:T+7199),"paused")
            self.assertEqual(d.step(db,"EURUSD",T,lambda *_:(404,None,b""),lambda:T+7201),"absent")
            self.assertEqual(db.execute("SELECT n FROM hours").fetchone()[0],0)
        self.assertEqual(next(d.plan(T,["USDJPY"],["EURUSD","USDJPY"]))[0],"USDJPY")
