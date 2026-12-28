from contextlib import closing
import json,sqlite3,tempfile,unittest, threading, urllib.request, urllib.error
from pathlib import Path
from fxiii.mesh import core,forecast,rrl,validation
from fxiii.registry import native_mapping,validate_config
from fxiii.contracts import *
from fxiii.journal import Journal
from fxiii.pipeline import decide
from fxiii.safety import AccountRisk,Limits,evaluate
from fxiii.research import ResearchLedger
from fxiii.migrate import run
from fxiii.web import make_server

class CoreTests(unittest.TestCase):
    def test_axes(self):
        self.assertEqual(tuple(core.LAYERS),("direction","symbol","regime","veto","entry","hold","exit","risk","portfolio","lifecycle"))
        self.assertEqual([r["old"] for r in native_mapping()],list(core.NATIVE_BOOKS))
        self.assertEqual(len(core.FORECAST_SOURCES),7);self.assertEqual(len(core.RRL_SOURCES),7)
        self.assertEqual(validate_config(core.DEFAULT),core.DEFAULT)
        with self.assertRaises(ValueError):validate_config({"direction":"ANY"})
    def test_quote_cost_and_skip(self):
        at=1800000000
        q=[{"at":at+i,"bid":100+i/10000,"ask":100.01+i/10000} for i in range(60,3601,60)]
        f=core.factors(q,[],at,3600,"BUY",.1,"seed")
        row=dict(symbol="USDJPY",side="BUY",at=at,horizon=3600,sources={"recorded/A_TREND":{"decision":"accepted"}},features={},selectors={},policy_evidence={},outcome=f,long_outcome=None)
        x=core.compose(row,core.DEFAULT)
        self.assertEqual(x["status"],"filled");self.assertLess(x["stress3"],x["stress2"]);self.assertLess(x["stress2"],x["ev"]);self.assertIsNone(x["nominal_carry_bp"])
        self.assertEqual(core.compose(row,dict(core.DEFAULT,veto="SKIP"))["status"],"skipped")
        self.assertEqual(core.compose(row,dict(core.DEFAULT,veto="NORMAL_SPREAD"))["status"],"missing")
        self.assertEqual(core.compose(row,dict(core.DEFAULT,direction="recorded/B_LEAD"))["status"],"not_applicable")
        self.assertEqual(core.compose(row,dict(core.DEFAULT,exit="TRAIL20_NO_TIME"))["status"],"pending")
    def test_directional_and_rrl(self):
        f=forecast.feature_set({"USDJPY":dict(r5=2,r15=5,r60=9,spread=1)},"USDJPY")
        p=forecast.prediction(f,[])
        self.assertNotIn("ridge",p);self.assertEqual(p["zero"]["action"],"HOLD")
        a,b,c=[dict(bid=x,ask=x+.01) for x in (100,100.1,100.2)]
        flat=rrl.reward(a,b,c,0,0);trade=rrl.reward(a,b,c,1,1)
        self.assertEqual(flat["net"],0);self.assertLess(trade["stress3"],trade["net"])
        self.assertEqual(rrl.phase_for(0,24*7),"embargo")
    def test_account_wide_and_unknown(self):
        lim=Limits(1000,1,.5,2,1000)
        a=AccountRisk(100,True,True,"JPY",1,1,.8,-200,100,None)
        self.assertIn("invalid_or_missing_risk",evaluate(lim,a,.2,100,100,emergency=False,ai_ok=True,strategy_approved=True))
        b=AccountRisk(100,True,True,"JPY",1,1,.8,-200,100,200)
        res=evaluate(lim,b,.3,100,100,emergency=False,ai_ok=True,strategy_approved=True)
        self.assertIn("account_position_limit",res);self.assertIn("account_lot_limit",res);self.assertIn("release_no_dispatch",res)
    def test_pipeline_fail_closed_and_usage(self):
        class A:
            def outlook(self,o,s):return Outlook(o.id,"trend","BUY",.7,1010,("q",),"test"),Usage("L1","outlook",s.model,5,2,0,"ok")
        class B:
            def select(self,o,a,c,s):return Selection(o.id,"unknown","test"),Usage("L2","selection",s.model,5,2,None,"ok")
        o=Observation("obs","USDJPY",990,995,100,100.01,("q",))
        with tempfile.TemporaryDirectory() as d:
            j=Journal(Path(d)/"j.db")
            m=ModelSettings("test",60,True)
            self.assertIsNone(decide(o,[],A(),B(),m,m,j,1000).strategy_id)
            self.assertIsNone(decide(o,[ResearchCandidate("x",core.DEFAULT,"research_candidate",True,True)],A(),B(),m,m,j,1000).strategy_id)
            self.assertIsNone(decide(o,[],A(),B(),m,m,j,2000).strategy_id)
            self.assertTrue(j.view()["emergency"]);self.assertEqual(len(j.view()["usage"]),2)
    def test_migrate_active_wal(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/"old";a.mkdir();p=a/"fxii.sqlite3"
            with closing(sqlite3.connect(p)) as db:
                db.execute("pragma journal_mode=wal");db.execute("create table x(y)");db.executemany("insert into x values(?)",[(1,),(2,)]);db.commit()
                r=run(a,Path(d)/"new")
                self.assertEqual(r["status"],"snapshot_verified");self.assertEqual(r["databases"][0]["tables"],{"x":2})
                self.assertEqual(db.execute("select count(*) from x").fetchone()[0],2)
    def test_research_capture_settle(self):
        with tempfile.TemporaryDirectory() as d:
            l=ResearchLedger(Path(d)/"r.db");at=1800000000
            l.tick(at-1)
            row=dict(symbol="USDJPY",side="BUY",at=at,received_at=at+1,horizon=3600,atr=.1,sources={"recorded/A_TREND":{"decision":"accepted"}},features={},selectors={},policy_evidence={})
            l.capture(row,at+1)
            q=[dict(at=at+i,bid=100+i/10000,ask=100.01+i/10000) for i in range(60,3601,60)]
            with self.assertRaises(ValueError):l.settle("USDJPY","BUY",at,3600,q,[],at+3599)
            l.settle("USDJPY","BUY",at,3600,q,[],at+3720)
            with self.assertRaises(ValueError):l.settle("USDJPY","BUY",at,3600,q,[],at+3720)
            l.tick(at+3720);r=l.report();self.assertEqual(r["events"],1);self.assertEqual(r["dirty_days"],0);self.assertFalse(r["execution"])
    def test_no_2000_cap(self):
        with tempfile.TemporaryDirectory() as d:
            l=ResearchLedger(Path(d)/"r.db");at=1800000000
            with l.db() as db:
                cfg=core.DEFAULT
                ident=validation.register(db,l.key,cfg,at-1,"forward",1)
                # Distinct pair/time slots, >2,000 rows inside one decision day.
                start=at//86400*86400
                data=dict(entries={"IMMEDIATE":{"status":"filled","at":start+1,"reason":"immediate"}},paths={str(start+1):{"risk_bp":10,"exit":{"TIME":{"status":"filled","at":start+3600,"reason":"time","ev":4,"stress2":2,"stress3":0}},"hold":{"KEEP":{"status":"no_trigger","at":start+3600}}}},immediate={"status":"filled","ev":4,"stress2":2,"stress3":0})
                # registration before first observation; don't overwrite archive.
                db.execute("UPDATE mv_candidates SET registered=? WHERE id=?",(start-1,ident))
                for i in range(2101):
                    s=f"A{i:05d}" # internal synthetic identifier for DB aggregation, not broker pairs
                    db.execute("INSERT INTO mesh_events(account,server,symbol,side,at,horizon,sources,features,selectors,policy_evidence,atr,received_at,outcome,known_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",(*l.key,s,"BUY",start,3600,"{}","{}","{}","{}",.1,start,core.encode(data),start+3600))
                validation.block(db,l.key,start//86400)
                rows,_=validation.read(db,l.key);self.assertEqual(next(x for x in rows if x["id"]==ident)["closed"],2101)
    def test_local_web_and_csrf(self):
        with tempfile.TemporaryDirectory() as d:
            server=make_server(Path(d),0);t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
            url="http://127.0.0.1:"+str(server.server_port)
            try:
                data=json.load(urllib.request.urlopen(url+"/api/overview"))
                self.assertEqual(data["selection_evaluation"]["decisions"], [])
                self.assertFalse(data["dispatch"]);self.assertIsNone(data["account"]);self.assertEqual(len(data["catalog"]),10)
                with self.assertRaises(urllib.error.HTTPError) as e:urllib.request.urlopen(urllib.request.Request(url+"/api/emergency-stop",data=b"{}",method="POST"))
                self.assertEqual(e.exception.code,403)
                import re
                html=urllib.request.urlopen(url).read().decode();token=re.search('name="csrf-token" content="([^"]+)',html).group(1)
                req=urllib.request.Request(url+"/api/emergency-stop",data=b"{}",headers={"Origin":url,"X-Fxiii-CSRF":token},method="POST")
                self.assertTrue(json.load(urllib.request.urlopen(req))["emergency"])
            finally:server.shutdown();server.server_close();t.join()
if __name__=="__main__":unittest.main()
