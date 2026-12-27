import tempfile
import unittest
from pathlib import Path
from fxiii import selection, backtest
from fxiii.contracts import Observation,Outlook,ModelSettings,Usage
from fxiii.journal import Journal
from fxiii.research import ResearchLedger
from fxiii.mesh import core
from fxiii.migrate import run as migrate
from fxiii.derived.registry import placement
from test_derived import sample,PULL,NOW

class Choice:
    def __init__(self,mode="select"):self.mode=mode;self.calls=0
    def select_contextual(self,payload,settings):
        self.calls+=1
        o=payload["options"][0]
        result={"observation_id":payload["observation"]["id"],"option_id":None if self.mode=="hold" else o["option_id"],
          "reason":"synthetic comparison","evidence_ids":[payload["outlook"]["evidence_ids"][0],o["signal_evidence_id"],o["validation_evidence_id"]],
          "comparisons":[{"option_id":x["option_id"],"reason":"synthetic evidence review"} for x in payload["options"]]}
        if self.mode=="invent":result["option_id"]="unregistered"
        if self.mode=="missing_comparison":result["comparisons"]=[]
        if self.mode=="nan":result["reason"]=float("nan")
        return result,Usage("L2","contextual_selection",settings.model,1,1,0,"ok")

class SelectionTests(unittest.TestCase):
    def setup(self,d):
        ledger=ResearchLedger(Path(d)/"mesh.sqlite3");journal=Journal(Path(d)/"journal.sqlite3")
        cfg={**core.DEFAULT,"direction":"source/derived/"+placement(PULL,{})["research_key"]}
        ledger.register_derived(PULL,cfg,NOW-100)
        e={**sample(),"condition":"range"}
        ledger.capture_derived(e,[PULL],NOW,.1)
        obs=Observation("synthetic","USDJPY",NOW-1,NOW,150.,150.001,("quote:e",))
        out=Outlook(obs.id,"range","NEUTRAL",.6,NOW+60,("quote:e",),"synthetic outlook")
        return ledger,journal,obs,out
    def test_strict_no_trade_and_explicit_experiment(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,j,obs,out=self.setup(d)
            options,exclusions,dirty=selection.candidates_from_ledger(ledger,obs,NOW)
            self.assertEqual(len(options),1);self.assertEqual(options[0].status,"exploratory")
            model=Choice();settings=ModelSettings("fake",60,True)
            a=selection.run(obs,out,ledger,model,settings,j,lambda:NOW)
            self.assertEqual(a["reason"],"no_contextually_qualified_candidate");self.assertEqual(model.calls,0)
            a=selection.run(obs,out,ledger,model,settings,j,lambda:NOW,exploratory=True)
            self.assertEqual(a["status"],"hypothetical_selection",a);self.assertFalse(a["dispatch"])
            self.assertEqual(a["qualification"],"exploratory")
            self.assertEqual(j.view()["latest_l2_review"]["payload"]["options"][0]["option_id"],a["option_id"])
            for mode in ("invent","missing_comparison","nan","hold"):
                a=selection.run(obs,out,ledger,Choice(mode),settings,j,lambda:NOW,exploratory=True)
                self.assertEqual(a["status"],"no_trade",a);self.assertIsNone(a["strategy_id"])
            different=Observation("wrong","USDJPY",NOW-1,NOW,150.,150.001,("quote:e",))
            self.assertEqual(selection.candidates_from_ledger(ledger,different,NOW)[0],[])
    def test_stale_after_response(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,j,obs,out=self.setup(d)
            times=iter([NOW,NOW+1,NOW+121,NOW+121])
            a=selection.run(obs,out,ledger,Choice(),ModelSettings("fake",60,True),j,lambda:next(times),exploratory=True)
            self.assertEqual(a["status"],"no_trade")
    def test_data_gate_and_known_time(self):
        g={"closed":100,"nonoverlap_proxy":30,"days":20,"random_matched":100,"lcb":1,"policy_stress3":1,
           "policy_stress2":1,"matched_delta":1,"random_delta":1,"coverage":.95,"counts":{"filled":100}}
        self.assertTrue(selection.global_qualified(g))
        self.assertTrue(selection.contextual_qualified(g))
        self.assertFalse(selection.global_qualified({**g,"counts":{"filled":100,"pending":20}}))
        self.assertFalse(selection.contextual_qualified({**g,"days":None}))
        row={"at":100,"known_at":301,"long_known_at":None}
        for k in ("sources","features","selectors","policy_evidence","outcome","long_outcome"):row[k]='{}'
        self.assertIsNone(selection.decode_row(row,300)["outcome"])
        self.assertEqual(selection.decode_row(row,301)["outcome"],{})
    def test_snapshot_control_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=root/"old";old.mkdir()
            ledger=ResearchLedger(old/"mesh-research.sqlite3")
            cfg={**core.DEFAULT,"direction":"source/derived/"+placement(PULL,{})["research_key"]}
            ledger.register_derived(PULL,cfg,NOW-100)
            ledger.capture_derived({**sample(),"condition":"range"},[PULL],NOW,.1)
            snap=root/"snapshot";migrate(old,snap)
            summary=backtest.run(snap,root/"control")
            self.assertEqual(summary["status"],"ARCHIVED_SELECTION_CONTROL_COMPLETE")
            self.assertEqual(summary["partitions"][0]["events"],1)
            self.assertEqual(summary["partitions"][0]["decisions"],{"no_trade_insufficient_or_unsuitable":1})
            self.assertFalse(summary["execution"])
    def test_backtest_past_only(self):
        # 36 matured synthetic opportunities over six days, then a comparison.
        groups={};c={"id":"a"};d={"id":"b"}
        for i in range(37):
            at=1000000+(i//6)*86400+(i%6)*3600
            r={"symbol":"USDJPY","side":"BUY","horizon":900,"at":at,"features":{"condition":"range"}}
            a={"status":"filled","ev":5,"stress2":4,"stress3":3}
            b={**a,"ev":-5,"stress2":-6,"stress3":-7}
            groups[(at,"USDJPY")]=[(r,c,a,at+900,True),(r,d,b,at+900,True)]
        summary,logs=backtest.simulate(groups)
        self.assertGreater(len(logs),0);self.assertTrue(all(x["candidate_id"]=="a" for x in logs))
        final=next(reversed(groups));r,c,x,known,e=groups[final][0]
        groups[final][0]=(r,c,{**x,"ev":-999,"stress2":-999,"stress3":-999},known,e)
        _,new=backtest.simulate(groups)
        self.assertEqual([x["candidate_id"] for x in logs],[x["candidate_id"] for x in new])
        # No known results before decisions => no trades.
        delayed={k:[(r,c,x,1e10,e) for r,c,x,known,e in v] for k,v in groups.items()}
        self.assertEqual(backtest.simulate(delayed)[1],[])
