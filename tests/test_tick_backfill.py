import sqlite3
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from fxiii import tick_backfill as t


class TickSchedule(TestCase):
    def setUp(self):
        # Cleanups run in reverse: close attached SQLite files before the directory.
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.db=sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(t.h.SCHEMA)
        self.now=1000
        self.enterContext(patch.object(t,"time",Mock(time=lambda:self.now,sleep=Mock(side_effect=self.advance))))
        self.enterContext(patch.object(t.h,"ROOT",self.root))
        self.enterContext(patch.object(t.shutil,"disk_usage",return_value=Mock(free=200*1024**3)))

    def advance(self,n):
        self.now+=n

    def test_isolation_expiry_restart_and_order(self):
        items=[("A","1"),("A","2"),("B","1"),("C","1")]
        q=t.Schedule(self.db,items)
        for state in ("invalid","unlisted","invalid"):
            q.finish("A",state,0)
            q.finish("B","checked",0)
        self.assertEqual(q.take({"B"}),("C","1"))
        q=t.Schedule(self.db,q.queue)
        self.assertEqual(q.take(set()),("B","1"))
        self.advance(179)
        self.assertIsNone(q.take(set()))
        self.advance(1)
        self.assertEqual(q.take(set()),("A","1"))
        self.assertIsNone(q.take({"A"}))
        self.assertEqual(q.take(set()),("A","2"))

    def test_success_clears_only_own_streak(self):
        q=t.Schedule(self.db,[("A","1"),("B","1")])
        for s in "AABB":
            q.finish(s,"invalid",0)
        q.finish("A","partial",0)
        q.finish("A","invalid",0)
        q.finish("B","invalid",0)
        self.assertEqual(q.take(set()),("A","1"))
        self.assertIsNone(q.take(set()))

    def test_server_deadlines_and_refusal(self):
        q=t.Schedule(self.db,[("A","1")])
        q.finish("B","network_or_io",60)
        self.assertEqual(t.retry_at(self.db,"histdata"),1300)
        for code,header,expected in [(429,"10",1800),(429,"4200",4200),(401,"0",86400),(403,"0",86400)]:
            with patch.object(t.h,"fetch",side_effect=HTTPError("test",code,"",{"Retry-After":header},None)):
                state,wait=t.one(("B","1"))
            self.assertEqual(wait,expected)
            q.finish("B",state,wait)
            q.finish("C","network_or_io",60)
            self.assertEqual(t.retry_at(self.db,"histdata"),1000+expected)
            self.assertIsNone(q.take(set()))
        self.advance(86401)
        self.assertIsNone(q.take(set()))

    def test_collect_skips_cooling_pair_and_drains(self):
        log=[]
        def submit(fn,job):
            log.append((job,self.now))
            f=Future()
            f.set_result(("invalid" if job[0]=="A" else "checked",0))
            return f
        items=[("A",str(i)) for i in range(4)]+[("B","1")]
        t.collect(self.db,Mock(submit=submit),items)
        self.assertEqual([job for job,_ in log],items[:3]+[items[4],items[3]])
        self.assertEqual([at for _,at in log],[1000,1005,1010,1015,1195])

    def test_stop_while_waiting(self):
        t.remember_wait(self.db,"histdata","http_429",2800)
        t.time.sleep.side_effect=lambda n:(self.root/"tick-stop").touch()
        pool=Mock()
        t.collect(self.db,pool,[("A","1")])
        pool.submit.assert_not_called()
        t.time.sleep.assert_called_once_with(5)

    def test_retry_deadline_refresh_and_checked_protection(self):
        stage=self.root/"tick-stage.sqlite3"
        with sqlite3.connect(stage) as d:
            d.executescript(t.h.SCHEMA)
        d.close()
        self.db.execute("ATTACH DATABASE ? AS stage",(str(stage),))
        job=("A","201001")
        with patch.object(t.h,"fetch",side_effect=LookupError("unlisted")):
            for now in (1000,90000):
                self.now=now
                self.assertEqual(t.one(job),("unlisted",0))
                t.publish(self.db)
                self.assertEqual(self.db.execute("SELECT retry FROM main.archive").fetchone()[0],now+86400)
            with self.db:
                self.db.execute("UPDATE main.archive SET state='checked',retry=0")
            t.publish(self.db)
            self.assertEqual(self.db.execute("SELECT state,retry FROM main.archive").fetchone(),("checked",0))

    def test_denial_stops_before_next_job(self):
        denied=Future()
        denied.set_result(("http_403",86400))
        pool=Mock()
        pool.submit.return_value=denied
        t.collect(self.db,pool,[("A","1"),("B","1")])
        pool.submit.assert_called_once_with(t.one,("A","1"))
        self.assertEqual(t.retry_at(self.db,"histdata"),self.now+86400)

