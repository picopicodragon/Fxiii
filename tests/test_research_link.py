import json
import sqlite3
import unittest
from types import SimpleNamespace
from fxiii import research_link as link


class ResearchLinkTests(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(link.SCHEMA)
        self.x=link.PROBES[0]
        self.key=link.register(self.db,self.x,1,"probe")
        self.base=link.register(self.db,link.lab.BASE,1,"probe")

    def test_dedupe_and_schema(self):
        self.assertEqual(link.register(self.db,self.x,2,"probe"),self.key)
        self.assertEqual(self.db.execute("select count(*) from strategies").fetchone()[0],2)
        with self.assertRaises(ValueError):
            link.identity(["unknown",*self.x[1:]])

    def test_quotes(self):
        p=dict(direction=1,atr=1,gross=100,reference=100)
        rows=[(10,100,101),(18,101,102),(20,102,103)]
        self.assertEqual(link.price(rows,p,self.x,10,20),(1,-1))
        self.assertIsNone(link.price(rows,p,self.x,10,30))
        self.assertIsNone(link.price([(10,100,101),(28,103,104)],p,self.x,10,28))
        self.assertEqual(link.price(rows,dict(p,direction=-1),self.x,10,20),(-2,-4))

    def test_separation(self):
        for i in range(1,32):
            for key,n in ((self.base,1),(self.key,3)):
                self.db.execute("INSERT INTO paths VALUES(?,?,?,'filled',?,?,?)",
                                (i*86400,key,"[]",n,n,i*86400+3200))
        now=32*86400
        items=link.summary(self.db,now)
        self.assertTrue(any(r["ready"] for r in items))
        self.assertFalse(link.advice(items))
        link.register(self.db,self.x,now,"lab-run")
        self.assertFalse(link.advice(link.summary(self.db,now)))
        self.db.execute("UPDATE sources SET registered=2 WHERE run='lab-run'")
        self.assertEqual(len(link.advice(link.summary(self.db,now))),1)
        self.db.execute("UPDATE paths SET status='missing' WHERE hour=86400")
        self.assertFalse(link.advice(link.summary(self.db,now)))

    def test_maturity_and_receipts(self):
        self.db.execute("CREATE TABLE observed_quotes(symbol,at,origin,bid,ask)")
        leg=dict(symbol="USDJPY",direction=1,atr=1,gross=100,reference=100)
        self.db.execute("INSERT INTO paths VALUES(0,?,?,'pending',NULL,NULL,NULL)",
                        (self.key,json.dumps([leg])))
        self.db.executemany("INSERT INTO observed_quotes VALUES('USDJPY',?,?,?,?)",
                            [(361,359,10,11),(362,361,100,101),(370,369,105,106)])
        link.settle(self.db,self.db,3000)
        self.assertEqual(self.db.execute("SELECT status FROM paths").fetchone()[0],"pending")
        link.settle(self.db,self.db,3200)
        raw,status,net=self.db.execute("SELECT legs,status,net FROM paths").fetchone()
        self.assertEqual((json.loads(raw)[0]["entry_at"],status,net),(362,"filled",4))

    def test_staleness(self):
        rt=SimpleNamespace(link_report=dict(at=50,context=[{}]))
        self.assertTrue(link.context(rt,51))
        self.assertIsNone(link.context(rt,49))
        self.assertIsNone(link.context(rt,171))
