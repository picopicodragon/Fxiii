"""Synthetic-only, run on both hosted OSes after the portfolio dependencies are installed."""
from contextlib import closing
from datetime import date
from io import BytesIO
import json
import lzma
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

import numpy as np
import pandas as pd

from fxiii import history as h, dukascopy as du
from fxiii.portfolio.history import bars, storage
from fxiii.portfolio.history.pipeline import connect, run, seconds, summary

CFG = dict(source="histdata",start="2007-07-03",last="2007-07-03",symbols=["AUDCAD"],gaps=False)


def archive(name, content):
    stream = BytesIO()
    with ZipFile(stream,"w") as z:
        z.writestr(name, content)
    return stream.getvalue()


class HistoryJobs(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.home = self.root/"free-history"

    def hist(self,kind,p,text):
        raw = archive(f"DAT_ASCII_AUDCAD_{kind}_{p}.csv",text)
        with closing(sqlite3.connect(self.root/"history.sqlite3")) as db,db:
            db.executescript(h.SCHEMA)
            key = h.keep(self.root,raw,".zip")
            db.execute("insert into archive(symbol,kind,period,digest,state) values(?,?,?,?,?)",
                       ("AUDCAD",kind,p,key,"partial"))
        return self.root/(key+".zip")

    def product(self, key):
        with closing(connect(self.home)) as db:
            file = db.execute("select path from products where run=?",(key,)).fetchone()[0]
        return np.load(self.home/file, allow_pickle=False)

    def test_annual_monthly_repair_and_resume(self):
        self.hist("M1","2007","20070703 100000;1;1;1;1;0\n20070703 100300;2;2;2;2;0\n")
        original = self.hist("T","200707","20070703 100000000,1,1.1,1\n"
                             "20070703 100101000,2,2.1,0\n20070703 100100000,1,1.1,1\n"
                             "20070703 100200000,1,0.9,1\n20070703 100300000,1,1.2,1\n")
        with patch.object(storage,"download",side_effect=AssertionError):
            r = run(self.root,CFG)
            self.assertEqual(r["restored"],1)
            with self.product(r["key"]) as z:
                self.assertEqual(set(z.files),set(bars.mt.SECONDS)|{"meta"})
                a = z["M1"]
                self.assertEqual(a["verified"].tolist(),[True,True,False,False])
                self.assertEqual(a["conflict"].tolist(),[False,False,False,True])
                self.assertEqual((a["o"][1],a["c"][1],a["ticks"][1]),(1,2,2))
                self.assertTrue(np.isnan(a["ticks"][2]))
                self.assertFalse(z["W1"]["complete_grid"].any())
                self.assertFalse(json.loads(str(z["meta"]))["execution"])
            (self.home/"histdata.pause").touch()
            self.assertEqual(run(self.root,CFG)["state"],"paused")
            self.assertEqual(run(self.root,CFG,resume=True)["restored"],1)
            original.write_bytes(b"corrupt")
            self.assertIn("digest",run(self.root,CFG)["state"])

    def test_whole_days_out_of_order_do_not_poison_the_month(self):
        self.hist("M1","2007","20070704 110000;3;3;3;3;0\n20070703 110000;1;1;1;1;0\n")
        self.hist("T","200707","20070704 110000000,3,3.1,1\n"
                  "20070703 110000000,1,1.1,0\n20070703 120000000,2,2.1,1\n")
        r = run(self.root,dict(CFG,last="2007-07-04"))
        self.assertEqual(r["pending_quality"],0)
        self.assertEqual(r["restored"],1)
        with self.product(r["key"]) as z:
            self.assertEqual(z["M1"]["c"].tolist(),[1,2,3])
            self.assertTrue(z["M1"]["verified"].all())

    def test_absence_and_ambiguity(self):
        self.assertEqual(run(self.root,CFG)["counts"],{"no_observations":1})
        self.hist("T","200707","20070703 105959000,2,2.1,0\n20070703 100000000,1,1.1,0\n")
        self.assertEqual(run(self.root,CFG)["restored"],0)

    def test_utc_boundary_and_ticks_only(self):
        self.hist("T","200706","20070630 215900000,1,1.1,1\n")
        r = run(self.root,dict(CFG,start="2007-07-01"))
        self.assertEqual(r["restored"],1)
        with self.product(r["key"]) as z:
            for frame in bars.mt.SECONDS:
                self.assertEqual(z[frame]["ticks"].sum(),1)

    def test_daily_prices_are_not_volume(self):
        raw = archive("030707.txt","T,D,T,O,H,L,C\nAUDCAD,20070703,120100,1,2,1,1.5\n")
        path = self.root/"day.zip"
        path.write_bytes(raw)
        px = bars.forexite(path,date(2007,7,3))
        self.assertEqual(px.utc.iloc[0],seconds(date(2007,7,3))+36000)
        m = bars.frames(px.drop(columns="symbol").set_index("utc"))
        self.assertTrue(np.isnan(m["H1"]["ticks"]).all())
        with self.assertRaises(ValueError):
            bars.forexite(path,date(2007,7,4))

    def test_overlap_and_skew(self):
        t = 60*np.arange(2500)
        y = pd.DataFrame({"c":np.exp(np.random.default_rng(0).normal(0,.001,len(t)).cumsum())},index=t)
        x = y.drop(6000)
        self.assertEqual(bars.compare(x,y)["candidates"],1)
        y.index += 3600
        self.assertFalse(bars.compare(x,y)["aligned"])

    def test_early_dukascopy_is_opt_in(self):
        raw = lzma.compress(du.TICK.pack(0,120010,120000,1.,2.),format=lzma.FORMAT_ALONE)
        t = seconds(date(2007,7,3))
        self.assertEqual(bars.hourly(raw,"AUDCAD",t).c.iloc[0],1.2)
        with self.assertRaises(ValueError):
            du.decode("AUDCAD",t,raw)

    def test_throttle_is_persistent(self):
        self.assertEqual([storage.backoff("http_429",n) for n in (1,2,3)],[1800,3600,7200])
        for header in ("9000","Thu, 01 Jan 1970 02:46:40 GMT"):
            with closing(connect(self.home)) as db, patch.object(storage.time,"time",return_value=1000):
                db.execute("delete from gate")
                db.commit()
                limit = HTTPError("https://example.invalid",429,"limit",{"Retry-After":header},None)
                with patch.object(storage,"download",side_effect=limit) as get:
                    with self.assertRaises(storage.Hold):
                        storage.Store(self.root,db,"dukascopy",True).get("AUDCAD/1")
                    again = storage.Store(self.root,db,"dukascopy",True)
                    self.assertEqual(again.gate()[0],10000)
                    with self.assertRaises(storage.Hold):
                        again.get("USDJPY/2")
                    self.assertEqual(get.call_count,1)

    def test_forexite_cache_no_implicit_online_resume(self):
        cfg = dict(CFG,source="forexite")
        def reply(source, item, wait):
            self.assertEqual(source,"forexite")
            day = item.replace("-","")
            return archive("day.txt",f"T,D,T,O,H,L,C\nAUDCAD,{day},120100,1,2,1,1.5\n")
        with patch.object(storage,"download",side_effect=reply) as get, patch.dict(storage.GAP,forexite=0):
            result = run(self.root,cfg,online=True)
            self.assertEqual(get.call_count,2)
        with patch.object(storage,"download",side_effect=AssertionError):
            again = run(self.root,cfg,resume=True)
            self.assertEqual(again["key"],result["key"])
            self.assertEqual(again["percent"],100)
            report = json.loads((self.home/f"coverage-{again['key']}.local.json").read_text())
            self.assertEqual(report["products"][0]["minutes"],1)
            self.assertTrue((self.home/report["products"][0]["file"]).is_file())
        with storage.lock(self.home/"forexite.lock"):
            with self.assertRaises(storage.Hold):
                run(self.root,cfg,online=True)

    def test_quarantine_does_not_block_other_symbols(self):
        self.hist("M1","2007","20070703 250000;1;1;1;1;0\n")
        job = run(self.root,dict(CFG,symbols=["AUDCAD","EURUSD"]))
        self.assertEqual(job["counts"],{"quarantined":1,"no_observations":1})
        self.assertEqual(job["state"],"review")

    def test_skip_verified_hour(self):
        from fxiii.portfolio.history.pipeline import hours
        from unittest.mock import Mock
        day = date(2007,7,3)
        base = pd.DataFrame({"verified":True},index=seconds(day)+60*np.arange(60))
        store = Mock()
        store.get.return_value = None
        list(hours(store,"AUDCAD",day,day,base))
        self.assertEqual(store.get.call_count,23)
        base.iloc[1,0] = False
        store.reset_mock()
        list(hours(store,"AUDCAD",day,day,base))
        self.assertEqual(store.get.call_count,24)

    def test_redirect_only_same_resource_and_https(self):
        path = "/datafeed/AUDCAD/2007/06/03/00h_ticks.bi5"
        item = "AUDCAD/"+str(seconds(date(2007,7,3)))
        redirect = HTTPError("https://www.dukascopy.com"+path,302,"",
                             {"Location":"http://datafeed.dukascopy.com"+path},None)
        response = BytesIO(b"ok")
        response.status = 200
        waits = []
        with patch.object(storage.request,"build_opener") as factory:
            op = factory.return_value
            op.open.side_effect = [redirect,response]
            self.assertEqual(storage.download("dukascopy",item,waits.append),b"ok")
            self.assertEqual(waits,[6])
            self.assertEqual(op.open.call_args.args[0],"https://datafeed.dukascopy.com"+path)
            op.open.side_effect = HTTPError("",302,"",{"Location":"https://example.invalid/"},None)
            with self.assertRaises(storage.Hold):
                storage.download("dukascopy",item,waits.append)


class PreparedHistory(unittest.TestCase):
    def test_local_repair_no_synthetic_quotes_and_digest(self):
        from fxiii.portfolio import prepared as p
        from fxiii.portfolio.forecast import centered
        from fxiii.portfolio.market import server_day, NOON
        from fxiii.mt4_bars import utc_time
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"repair"
            (folder/"reconstructed").mkdir(parents=True)
            day = date(2012,1,3)
            t = server_day(day)+NOON-60
            a = np.zeros(4,dtype=[("t","i8"),("utc","i8"),("src","i8"),("n","i4"),
                ("bad","i4"),("match","?"),("ambiguous","?"),("valid","?"),
                ("price","f8",4),("bid","f8",4),("ask","f8",4)])
            a["t"] = t+np.arange(4)*60
            a["utc"] = [utc_time(int(v)) for v in a["t"]]
            a["src"] = 201201030000+np.arange(4)
            a["n"] = 1
            a["valid"] = True
            a["bid"] = a["price"] = 95
            a["ask"] = 96
            a["ask"][0] = 94
            a["bad"][0] = 1
            a["ambiguous"][2] = True
            a["price"][3] = 98
            path = folder/"reconstructed"/"USDJPY-201201.npz"
            np.savez(path,M1=a,meta=json.dumps(dict(symbol="USDJPY",month="201201",execution=False)),
                     from_ticks=np.array([False,True,False,False]),quotes_verified=a["valid"])
            with closing(sqlite3.connect(folder/"repair.sqlite3")) as db,db:
                db.execute("create table files(s,p,state)")
                db.execute("insert into files values('USDJPY','201201','formed')")
            info = p.build(root,"repair",None,day,True)
            self.assertEqual((info["prices"],info["quotes"],info["restored"]),(2,1,1))
            rows,coverage = p.selected(root,day,day,day)
            session = next(p.sessions(root,rows,day,day))
            self.assertEqual(session.training_prices,{"USDJPY":95})
            self.assertIsNone(session.at("USDJPY",t))
            self.assertEqual(session.at("USDJPY",t+60).ask,96)
            self.assertIsNone(session.at("USDJPY",t+120))
            self.assertIsNone(session.at("USDJPY",t+180))
            self.assertIsNotNone(centered({},dict.fromkeys(p.ANCHORS,95)))
            self.assertIsNone(centered({}))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                next(p.sessions(root,rows,day,day))

    def test_history_product_to_plan(self):
        from fxiii.portfolio import prepared as p
        from fxiii.portfolio.study import make_plan,verify
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/"free-history"
            data.mkdir()
            (root/"policy.local.json").write_text(json.dumps(dict(annual_goal_percent=50,
                monthly_service_jpy=0,monthly_limit_jpy=500)))
            m = pd.DataFrame(dict(o=[1.],h=[1.],l=[1.],c=[1.],ask_o=[2.],ask_h=[2.],
                             ask_l=[2.],ask_c=[2.],ticks=[1.],verified=[True],blocked=[False],
                             conflict=[False],restored=[True]),index=[seconds(date(2012,1,3))])
            path = data/"test.npz"
            np.savez(path,meta=json.dumps(dict(symbol="EURUSD",feed="histdata",
                     first="2012-01-03",execution=False)),**bars.frames(m))
            key = "0"*20
            job = dict(key=key,source="histdata",state="complete",products=[dict(file="test.npz",
                       symbol="EURUSD",month="201201",sha256=storage.digest(path))])
            (data/f"coverage-{key}.local.json").write_text(json.dumps(job))
            info = p.build(root,None,key,date(2012,1,3),True)
            plan = make_plan(root,root,date(2009,1,5),date(2012,1,3),date(2012,1,4),100000,2)
            self.assertEqual(verify(root,plan)[1]["coverage"]["catalog"],info["key"])
            self.assertEqual(verify(root,plan)[1]["sources"][0][0],"EURUSD")


if __name__ == "__main__":
    unittest.main()
