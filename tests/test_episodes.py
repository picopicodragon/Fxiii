"""Offline synthetic research. No local data on runners."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from collections import Counter
from dataclasses import asdict, astuple, replace
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fxiii import episode_market as m, episode_replay as r, episode_policy as p, episode_study as study

AT = 1704844800
CFG = dict(initial=1_000_000,fee=2.1,switch=.2)
V = m.View(100.,1.,1,1,1,1,1.,False,.5,.1,0.,1.,3,7,[])
RULE = p.Rule("full")


def evidence(v=V,s="USDJPY",side=1):
    return p.outlook(p.Route(s,side,1.,.6,v),2.1)


def tape(at=AT,price=100.):
    return [(t,price,price+.05,price-.05,price,0) for t in range(at,at+900,60)]


def entry():
    b = r.Book(CFG)
    a = p.review(AT,[evidence()],b,RULE,{})
    b.execute(AT,a,{"USDJPY":tape()},RULE)
    return b


class Episodes(unittest.TestCase):
    def test_design_prefix(self):
        a,b = p.designs(36),p.designs(72)
        self.assertEqual(a,b[:len(a)])
        self.assertEqual(len(set(b)),len(b))
        self.assertEqual({x.omit for x in b},set(range(11)))
        self.assertRaises(ValueError,p.designs,0)

    def test_physical_paths_and_recovery(self):
        bars = [(AT,100,100.1,99.6,99.8),(AT+60,99.9,100.2,99.8,100.15)]
        x = m.probe(bars,1,1,2.)
        self.assertEqual(x[3],2)
        self.assertLess(m.probe(bars,-1,1,2.)[0],0)
        self.assertTrue(m.probe(bars,1,.3,2.)[-1])
        self.assertGreater(m.ordered([1,4,6,7,8],9),m.ordered([4,1,6,7,8],9))
        self.assertEqual(m.ordered([1,1,2,3,4],9),0)

    def test_peer_currency_and_thesis(self):
        views = dict(USDJPY=V,EURJPY=V,GBPJPY=V)
        anchor = p.theme(views,None)
        self.assertEqual(anchor,("JPY",-1))
        self.assertEqual(p.theme(views,anchor),anchor)
        a = p.routes(views,anchor)[0]
        views["USDJPY"] = replace(V,breadth=-1.)
        self.assertEqual(p.routes(views,anchor)[0].peer,a.peer)
        self.assertIsNone(p.theme({},anchor))

    def test_outcomes_hidden_and_execution_lag(self):
        rows = [("USDJPY",1,1.,.6,astuple(V))]
        results = []
        for bars in ([],tape(),[tape()[0],*tape()[2:]]):
            decoded = r.decode([(AT,False,rows,{"USDJPY":bars})],CFG)
            results.append(r.play(decoded,RULE,{},CFG,True))
        self.assertEqual([x["entries"] for x in results],[0,1,0])
        self.assertEqual(results[0]["actions"],results[1]["actions"])
        self.assertEqual(results[1]["actions"],results[2]["actions"])
        self.assertIsNone(results[1]["net"])
        self.assertEqual(results[1]["censor"],"unresolved")

    def test_stop_and_reentry_do_not_reset_budget(self):
        b = entry()
        b.touch((AT+900,100,103,98,100,0))
        self.assertIsNone(b.position)
        self.assertEqual(b.counts["stopped_loss"],1)
        self.assertEqual(p.review(AT+1800,[evidence()],b,RULE,{}).reason,"recover")
        v = replace(V,mark=101.)
        a = p.review(AT+1800,[evidence(v)],b,RULE,{})
        self.assertEqual(a.reason,"reentry")
        self.assertEqual(p.review(AT+1800,[evidence(v)],b,p.Rule("off5",5),{}).reason,"stop_lock")
        spent = b.loss
        b.execute(AT+1800,a,{"USDJPY":tape(AT+1800,101.)},RULE)
        self.assertGreater(b.loss,spent)
        self.assertLessEqual(b.reserve()+b.loss,b.limit)

    def test_execution_gap_and_stop_precedence(self):
        b = entry()
        b.position.style = "bracket"
        b.touch((AT+900,98.,103.,97.,101.,3))
        self.assertEqual(b.exits[0][2],"stop")
        self.assertLess(b.net,-2000)
        self.assertEqual(b.counts["short_gap"],3)
        b = entry()
        b.touch((AT+900,98.,103.,97.,101.,-1))
        self.assertEqual(b.censor,"gap")
        self.assertFalse(b.exits)

    def test_portfolio_interventions(self):
        b = entry()
        old = evidence(replace(V,h4=-1,hour=-1,day=-1,fast=-1.,flow=-.9))
        menu = [old,evidence(V,"EURJPY")]
        a = p.review(AT+900,menu,b,RULE,{})
        self.assertEqual(a.kind,"rotate")
        self.assertNotEqual(p.review(AT+900,menu,b,p.Rule("off3",3),{}).kind,"rotate")
        b.execute(AT+900,a,{s:tape(AT+900) for s in ("USDJPY","EURJPY")},RULE)
        self.assertEqual(b.position.symbol,"EURJPY")
        self.assertEqual(b.entries,2)
        self.assertLessEqual(b.loss+b.reserve(),b.limit)

    def test_rule_switch_and_swing(self):
        b = entry()
        x = evidence(replace(V,mark=100.8))
        a = p.review(AT+900,[x],b,RULE,{})
        self.assertEqual(a.style,"swing")
        self.assertEqual(a.kind,"add")
        self.assertEqual(p.review(AT+900,[x],b,p.Rule("off7",7),{}).style,"trend")
        self.assertEqual(p.review(AT+900,[x],b,p.Rule("off6",6),{}).kind,"hold")
        self.assertAlmostEqual(sum(x.probabilities),1)
        self.assertEqual(p.method(RULE,x,{"continue":"observe"}),"observe")
        self.assertEqual(p.method(p.Rule("off10",10),x,{"continue":"observe"}),"trend")

    def test_wait_requires_confirmation(self):
        b = r.Book(CFG)
        self.assertEqual(p.review(AT,[evidence()],b,p.Rule("delayed"),{}).kind,"wait")
        self.assertEqual(p.review(AT+900,[evidence()],b,p.Rule("delayed"),{}).kind,"open")
        self.assertEqual(p.review(AT,[evidence()],b,p.Rule("cash"),{}).kind,"pass")

    def test_train_common_support_only(self):
        books = {k:dict(net=i) for i,k in enumerate(p.METHODS)}
        rows = [({"regime":"range"},books)]*20
        self.assertEqual(r.fit(rows),{"range":"observe"})
        books["trend"]["net"] = None
        self.assertFalse(r.fit(rows))

    def test_prefix_selection_has_no_evaluation_access(self):
        meta = {"week":1,"anchor":["JPY",-1]}
        def archive(x,y):
            return [(meta,{k:dict(entries=1,net=t) for k,t in
                    zip(("search001","search002","full","cash"),(x,y,0,0))})]
        out = study.research.compare(archive(3,1),archive(-3,8),["search001","search002"])
        self.assertEqual(out["prefixes"]["2"]["chosen"],"search001")
        self.assertEqual(out["prefixes"]["2"]["vs_cash"]["delta"],-3)
        self.assertEqual(out["distinct_returns"],2)

    def test_roundtrip(self):
        cfg = dict(CFG,version=study.VERSION,dataset="test",volume="mock",embargo=1,
                   rules=[asdict(x) for x in p.designs(2)],**study.lab.SAFE)
        cfg["months"] = dict.fromkeys(study.prev.PHASES,["202401"])
        cfg["symbols"] = dict.fromkeys(study.prev.PHASES,["USDJPY","GBPJPY","EURJPY"])
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            dbpath = home/"synthetic.sqlite"
            volume = home/"synthetic-vol.sqlite"
            with closing(sqlite3.connect(dbpath)) as db,db:
                db.execute("ATTACH DATABASE ? AS activity",(str(volume),))
                for tf,sec in m.mt.SECONDS.items():
                    db.execute(f"CREATE TABLE main.{tf}(t,closed,o,h,l,c,n)")
                    db.execute(f"CREATE TABLE activity.{tf}(t,v,matched,bad,partial,n)")
                    for i,t in enumerate(range(m.mt.bucket(AT,sec)-5*sec,AT+9*3600,sec)):
                        db.execute(f"INSERT INTO main.{tf} VALUES(?,?,?,?,?,?,?)",
                                   (t,m.mt.utc_time(t+sec),100,101,99,100+i/1000,1))
                        db.execute(f"INSERT INTO activity.{tf} VALUES(?,?,1,0,0,1)",(t,10+i))
            with (patch.object(study,"plan",return_value=cfg),
                  patch.object(study,"ProcessPoolExecutor",ThreadPoolExecutor),
                  patch.object(m.mt,"reader",lambda *_:closing(sqlite3.connect(dbpath))),
                  patch.object(m.hv,"manifest",return_value={}),
                  patch.object(m.hv,"attach",lambda db,*_:db.execute("ATTACH DATABASE ? AS activity",(str(volume),)))):
                key = study.run(home,"p","q",2,2)
                data = study.review(home,key)
                self.assertTrue(data["phases"]["validation"]["counts"]["episodes"])
                self.assertRaises(FileExistsError,study.run,home,"p","q",2,2)
                path = home/"episodes"/key/"result"/"validation"/"1.books.gz"
                path.write_bytes(b"changed")
                self.assertRaises(ValueError,study.review,home,key)
