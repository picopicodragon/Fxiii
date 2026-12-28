import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from fxiii.ai_budget import Budget,Ledger
from fxiii.ai_openai import Provider,Analyst,Selector
from fxiii.contracts import Observation,ModelSettings,ResearchCandidate
from fxiii.mesh import core

class AiProviderTests(unittest.TestCase):
    def test_budget_is_reserved_by_operation_across_models(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = Ledger(Path(d)/"budget.db")
            policy = Budget(100, 20, 1000, 1000, 3000, 1000, 8, 5)
            now = 1800000000
            ledger.reserve("L2", "contextual_selection", "primary", 60, policy, now, 100)
            with self.assertRaisesRegex(ValueError, "operation_budget_gate"):
                ledger.reserve("L2", "contextual_selection", "other", 60, policy, now+60, 100)
            ledger.reserve("L2", "independent_selection", "other", 60, policy, now+60, 100)
            ledger.reserve("L2", "contextual_selection", "primary", 60, policy, now+86400, 100)
            with self.assertRaisesRegex(ValueError, "operation_budget_gate"):
                ledger.reserve("L2", "contextual_selection", "primary", 60, policy, now+172800, 100)
    def test_local_monthly_ceiling_across_layers(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = Ledger(Path(d) / "budget.db")
            config = Path(d) / "budget.local.json"
            config.write_text('{"monthly_jpy":5}', encoding="utf-8")
            policy = Budget(100, 5, 1000, 1000, 3000, 1000)
            now = 1800000000
            ledger.reserve("L1", "outlook", "mock", 60, policy, now, 1000)
            self.assertEqual(ledger.report(now)["monthly_jpy"], 5)
            with self.assertRaisesRegex(ValueError, "monthly_budget_gate"):
                ledger.reserve("L2", "selection", "mock", 60, policy, now, 1000)
            config.write_text('{"monthly_jpy":false}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid_local_budget"):
                ledger.reserve("L2", "selection", "mock", 60, policy, now, 1000)
    def test_budget_unknown_retained_and_interval_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(Path(d)/"b.db");now=1800000000
            p=Budget(10,3,1000,1000,3000,1000) # 4 JPY reserved
            ident=l.reserve("L1","outlook","test",60,p,now,1000)
            with self.assertRaises(ValueError):l.reserve("L1","outlook","test",60,p,now+10,1000)
            l.finish(ident,p,None,None,"failed_or_unknown")
            ident=l.reserve("L2","selection","test",60,p,now,1000)
            l.finish(ident,p,None,None,"failed_or_unknown")
            with self.assertRaises(ValueError):l.reserve("L3","research","test",60,p,now+60,1000)
            self.assertEqual(l.report(now)["reserved_unknown_jpy"],8.)
    def test_provider_schema_refusal_cost_and_disabled(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{"OPENAI_API_KEY":"mock-not-a-real-key"}):
            l=Ledger(Path(d)/"budget.db");p=Budget(100,5,100,200,10000,1000);now=1800000000
            obs=Observation("o","USDJPY",now-1,now,100.,100.01,("e",))
            settings=ModelSettings("mock",60,True)
            bodies=[]
            def transport(body,key):
                bodies.append(body)
                payload=json.loads(body["input"][1]["content"])
                if body["text"]["format"]["name"]=="selection":
                    result=dict(observation_id="o",strategy_id="c",reason="simulated")
                else:
                    result=dict(observation_id="o",regime="range",direction="BUY",confidence=.7,valid_until=now+60,evidence_ids=["e"],reason="simulated")
                return dict(status="completed",output=[dict(type="message",content=[dict(type="output_text",text=json.dumps(result))])],usage=dict(input_tokens=100,output_tokens=10))
            analyst=Analyst(Provider(l,p,lambda:now,transport=transport),{"e":{"origin":now-1,"received":now,"facts":{"quote":"synthetic"}}})
            with self.assertRaises(ValueError):analyst.outlook(obs,settings)
            self.assertEqual(len(bodies),0)
            provider=Provider(l,p,lambda:now,network_enabled=True,transport=transport)
            out,usage=Analyst(provider,analyst.evidence).outlook(obs,settings)
            out.validate(obs,now);self.assertAlmostEqual(usage.estimated_jpy,.012)
            c=ResearchCandidate("c",core.DEFAULT,"research_candidate",True,True)
            result,u=Selector(provider).select(obs,out,(c,),settings)
            result.validate(obs,{"c"});self.assertEqual(result.strategy_id,"c")
            self.assertTrue(all(b["store"] is False for b in bodies))
            self.assertNotIn("mock-not-a-real-key",json.dumps(bodies))
            def refusal(body,key):
                return dict(status="completed",output=[dict(type="message",content=[dict(type="refusal")])],usage=dict(input_tokens=20,output_tokens=1))
            bad=Provider(l,p,lambda:now+61,network_enabled=True,transport=refusal)
            with self.assertRaises(ValueError):Analyst(bad,analyst.evidence).outlook(obs,settings)
            self.assertEqual(sum(x["calls"] for x in l.report(now)["usage"]),3)
            self.assertEqual(l.report(now)["reserved_unknown_jpy"],0)
if __name__=="__main__":unittest.main()
