import copy,tempfile,unittest
from datetime import datetime,timezone
from pathlib import Path
from fxiii.contracts import Observation
from fxiii.native import BOOKS,SOURCES,Settings,evaluate,adaptive,mesh_source
from fxiii.native.sizing import Contract,Limits
from fxiii.native import rollover,shadow,pullback
from fxiii.native.exits import advance_native,partial_path
from fxiii.research import ResearchLedger
from fxiii.registry import catalog,validate_config
from fxiii.mesh import core

NOW=datetime(2026,12,22,21,tzinfo=timezone.utc).timestamp() # Wed 06 JST; one hour pre-cutoff
def fixture():
    ids=("frame","prev","fund","tech","model","swap","prior","anchor")
    obs=Observation("fixture","USDJPY",NOW-1,NOW,100.,100.01,ids)
    def fr(seconds):
        return dict(t=NOW-seconds,closed_at=NOW-10,received_at=NOW-8,evidence_id="frame",
                    atr=.10,atr_ratio=1.,adx=20.,ema20=100.1,ema50=100.,close=100.,
                    rsi=40.,bb_lower=99.99,bb_upper=100.3,bb_middle=100.15,
                    macd=.05,macd_signal=.04,change_pct=.02)
    p={"market":"open","frames":{k:fr(s) for k,s in (("M15",900),("H1",3600),("H4",14400),("D1",86400))}}
    def ai(kind,side="BUY",t=NOW-60):
        return dict(at=t,server_verified=True,assessment="sufficient",direction=side,confidence=.9,
                    evidence_id=kind,risk_flags=[],quality_phase=shadow.AI_POLICY,
                    horizon_forecasts={str(h):{"direction":side,"confidence":.9} for h in (15,60,240,1440,10080)})
    ctx={"fundamental":ai("fund"),"technical":ai("tech")}
    c=Contract("USDJPY",100.,100.01,10000,.001,10.,.01,10.,.01,1.,1.,1.,50000.,0.)
    l=Limits(100000.,100000.,100000.,100000.,100000.)
    ref=dict(basis="assume_daily",registered_at=NOW-100,evidence_id="swap",pairs={"USDJPY":{"buy":"1000","sell":"-1000"}})
    model=dict(usable=True,close_utc=NOW-60,predicted_bp=50.,evidence_id="model")
    settings=Settings(.65,2.5,7)
    return obs,p,ctx,c,l,ref,{},settings,model


class NativeTests(unittest.TestCase):
    def check(self,book,mut=None,**kwargs):
        obs,p,ctx,c,l,ref,conv,s,model=fixture()
        if mut:mut(p,ctx,model)
        return evaluate(book,"BUY",obs,p,ctx,c,l,ref,conv,s,NOW,model=model,**kwargs)

    def test_native_a_b_d_e_g_h_k(self):
        for book in ("A_TREND","B_LEAD","D_CARRY","E_ROLLOVER","G_FUND","H_TECH","K_PROPAGATION"):
            with self.subTest(book=book):
                result=self.check(book)
                self.assertTrue(result["eligible"],result)
                self.assertFalse(result["execution_enabled"])
                self.assertEqual(list(mesh_source(result)),["source/native/"+book])
                self.assertGreater(result["deadline"],NOW)
        self.assertEqual(rollover.next_rollover(NOW),NOW+3600)

    def test_reversal_pullback_horizon_divergence(self):
        def reversal(p,c,m):
            h=p["frames"]["H1"];h.update(rsi=30.,bb_lower=100.,bb_middle=100.15)
        self.assertTrue(self.check("C_REVERSAL",reversal)["eligible"])
        def pull(p,c,m):
            fs=p["frames"];prior=copy.deepcopy(fs)
            for f in prior.values():f.update(closed_at=NOW-90000,received_at=NOW-90000,evidence_id="prev",ema20=99.99)
            prior["H1"].update(rsi=35.,close=99.99)
            fs["M15"].update(macd=.01,macd_signal=.02)
            prior["M15"].update(macd=.0,macd_signal=.03)
            p["pullback_prior"]=prior
        result=self.check("F_PULLBACK",pull)
        self.assertTrue(result["eligible"],result)
        def opp(p,c,m):c["technical"]["horizon_forecasts"]["60"]={"direction":"SELL","confidence":.9}
        self.assertTrue(self.check("I_HORIZON",opp)["eligible"])
        _,_,ctx,*_=fixture()
        prior=copy.deepcopy(ctx);prior["observed_at"]=NOW-120;prior["evidence_id"]="prior"
        for v in (prior["fundamental"],prior["technical"]):v["at"]=NOW-180
        prior["technical"]["horizon_forecasts"]["60"]={"direction":"SELL","confidence":.9}
        self.assertTrue(self.check("J_DIVERGENCE",prior=prior)["eligible"])

    def test_adaptive_gate_and_provenance(self):
        rows=[]
        for book in shadow.FIXED:
            for i in range(51):
                rows.append(dict(regime="range_or_transition",strategy=book,opened=NOW-10000+i*100,closed=NOW-9990+i*100,
                              net_r=1. if book=="G_FUND" else -1.,evidence_class="prospective_native"))
        self.assertEqual(adaptive(rows,NOW)["range_or_transition"],"G_FUND")
        self.assertTrue(self.check("L_ADAPTIVE",adaptive_samples=rows)["eligible"])
        self.assertEqual(self.check("L_ADAPTIVE")["decision"],"missing")
        self.assertEqual(self.check("B_LEAD",lambda p,c,m:m.update(close_utc=NOW+1))["decision"],"missing")
        self.assertFalse(mesh_source(self.check("A_TREND",lambda p,c,m:c["technical"].update(server_verified=False))))

    def test_native_ledger_and_registry_no_backfill(self):
        obs,p,ctx,c,l,ref,conv,s,model=fixture()
        self.assertTrue(set(SOURCES)<=set(catalog()["direction"]["options"]))
        self.assertFalse(set(SOURCES)&set(catalog(archived=True)["direction"]["options"]))
        with tempfile.TemporaryDirectory() as d:
            ledger=ResearchLedger(Path(d)/"mesh.sqlite3")
            output=ledger.capture_native(obs,p,ctx,c,{b:l for b in BOOKS},ref,conv,s,NOW,model=model)
            self.assertEqual(len(output["evaluations"]),24)
            self.assertGreater(output["mesh_paths"],0)
            self.assertEqual(ledger.report()["native_evaluations"],24)
            with ledger.db() as db:
                self.assertEqual(db.execute("SELECT MIN(at) FROM mesh_events").fetchone()[0],NOW)
            with self.assertRaises(Exception):
                ledger.capture_native(obs,p,ctx,c,{b:l for b in BOOKS},ref,conv,s,NOW,model=model)
            self.assertEqual(ledger.report()["native_evaluations"],24)

    def test_untimed_and_partial(self):
        pos=dict(strategy="G_FUND",symbol="USDJPY",side="BUY",variant="TR-20-NO-TIME",entry=100.01,sl=99.8,tp=100.3,atr=.1,
                 opened=NOW,deadline=NOW+60,size=10000,lots=.1,quote_to_jpy=1.,daily_swap=2.,execution_enabled=False)
        r=advance_native(pos,{"at":NOW+60,"bid":100.02,"ask":100.03},NOW+60)
        self.assertIsNone(r.get("closed"))
        r=advance_native(r,{"at":NOW+120,"bid":100.32,"ask":100.33},NOW+120)
        self.assertTrue(r["armed"])
        r=advance_native(r,{"at":NOW+180,"bid":100.2,"ask":100.21},NOW+180)
        self.assertEqual(r["reason"],"TRAIL")
        q=[dict(at=NOW+i*60,bid=b,ask=b+.01) for i,b in enumerate((100.,100.2,100.4,100.1))]
        r=partial_path("USDJPY","BUY",10.,NOW+600,q)
        self.assertEqual(r["status"],"closed")
        self.assertIsNotNone(r["partial"]);self.assertIsNone(r["nominal_carry_bp"])
        self.assertLess(r["stress3_bp"],r["net_price_bp"])
        self.assertEqual(partial_path("USDJPY","BUY",10.,NOW+600,[q[0],q[-1]])["status"],"missing")

if __name__=="__main__":unittest.main()
