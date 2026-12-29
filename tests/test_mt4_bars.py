from datetime import datetime,timezone
import sqlite3
from unittest import TestCase
from fxiii import mt4_bars as m


def epoch(date):
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp())


class ServerBars(TestCase):
    def test_two_clocks(self):
        for day,off,correction in (("2026-02-02",2,0),("2026-03-16",3,0),
                                   ("2026-05-04",3,1),("2026-10-26",3,0),("2026-11-09",2,0)):
            t=epoch(day)
            self.assertEqual(m.broker_time(t),t+3600*off)
            self.assertEqual(m.utc_time(m.broker_time(t)),t)
            self.assertEqual(m.source_utc(t),t-correction*3600)
            self.assertEqual(next(m.tick_clock([(1000*t+56,1,2)]))[0],1000*m.source_utc(t)+56)

    def test_week_and_gap(self):
        self.assertEqual(m.bucket(epoch("2026-05-04"),604800),epoch("2026-05-03"))
        a=epoch("2026-05-04T03:59")
        rows=[(a,0,1,2,1,1,1),(a+60,0,2,4,2,3,1),(a+180,0,3,5,1,4,1)]
        bars=list(m.aggregate(rows,14400))
        self.assertEqual(len(bars),2)
        self.assertEqual(bars[-1][2:],(2,5,1,4,2))
        week=epoch("2026-03-08")
        self.assertEqual(m.utc_time(week+604800)-m.utc_time(week),604800-3600)

    def test_asof(self):
        db=sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        now=epoch("2026-05-04T12:00")
        for name,sec in m.SECONDS.items():
            db.execute(f"CREATE TABLE {name}(t,closed,o,h,l,c,n)")
            slot=m.bucket(now,sec)
            for t in (slot,slot-sec):
                db.execute(f"INSERT INTO {name} VALUES(?,?,?,?,?,?,?)",
                           (t,m.utc_time(t+sec),1,2,1,2,1))
        frames=m.asof(db,m.utc_time(now),epoch("2026-01-01"),epoch("2026-06-01"),1)
        self.assertEqual(len(frames),7)
        for frame in frames.values():
            self.assertLessEqual(frame["origin"],m.utc_time(now))
            self.assertIsNone(frame["bars"][-1]["v"])
        view=dict.fromkeys(m.SECONDS,1)
        self.assertTrue(m.aligned(view,1,"aligned"))
        self.assertFalse(m.aligned(dict(view,M5=-1),1,"aligned"))
        self.assertFalse(m.aligned({},1,"control"))
