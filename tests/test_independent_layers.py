"""Layer isolation, evidence expiry and point-in-time replay. Synthetic inputs only."""
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
import tempfile
import unittest

from fxiii import layer_two as l2, layer_three as l3, macro_replay, selection
from fxiii import activity_policy as policy, activity_replay as replay
from fxiii.contracts import ModelSettings
from fxiii.market_feed import collect
from test_market_runtime import NOW, fixture, integrated
import test_activity as activity
import test_selection as choices


class IndependentLayers(unittest.TestCase):
    def test_paired_priority_respects_waiting_and_activity(self):
        from fxiii import event_clock, fundamentals as f
        from fxiii.runtime import review_priority
        from types import SimpleNamespace
        m=f.pair(dict(version=1,origin=0,at=NOW-30,as_of=NOW-32,valid_until=NOW+50,
                      id="macro:"+"1"*64,model_id=1,prompt=2,
                      legs={"USD":f.leg(direction=1,confidence=.7),"JPY":f.leg(direction=-1,confidence=.6)}),
                 "USDJPY",NOW)
        obs=SimpleNamespace(received=NOW)
        claimed={"AUDJPY":(obs,{"macro":None}),"USDJPY":(obs,{"macro":m})}
        queue=event_clock.Queue()
        def pick(active,last):
            return min(claimed,key=lambda s:review_priority(queue,s,active,last,claimed))
        self.assertEqual(pick(set(),{}),"USDJPY")
        self.assertEqual(pick({"AUDJPY"},{}),"AUDJPY")
        self.assertEqual(pick(set(),{"USDJPY":NOW-600}),"AUDJPY")

    def test_forecast_receipt_not_outcome(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with closing(sqlite3.connect(root/"timesfm.sqlite3")) as db,db:
                db.execute("CREATE TABLE forecasts(symbol,origin,issued,target,base,predicted,actual,model)")
                db.execute("INSERT INTO forecasts VALUES('USDJPY',100,110,3700,100,101,500,'test')")
            self.assertFalse(l3.predictions(root,"USDJPY",109))
            row, = l3.predictions(root,"USDJPY",110)
            self.assertNotIn("actual",row)
            self.assertEqual(row["change_bp"],100)
            self.assertFalse(l3.predictions(root,"USDJPY",3700))

    def test_independence_and_missing_macro(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            data = collect(root,clock=lambda:NOW)["observations"]["USDJPY"]
            from fxiii.contracts import Observation
            obs = Observation(**data["observation"])
            q = l3.market(obs,data["frames"],{},None,None,None,[])
            inputs = l2.join(obs,None,q)
            inputs.validate(obs,NOW)
            payload = inputs.payload(obs,[],"exploratory_shadow",NOW,[])
            answer = integrated(payload)
            l2.validate(answer,inputs)
            answer["assessment"]["confidence"] = .6
            with self.assertRaisesRegex(ValueError,"invalid_view"):
                l2.validate(answer,inputs)
            answer = integrated(payload)
            answer["assessment"]["macro_weight"] = .1
            with self.assertRaises(ValueError):
                l2.validate(answer,inputs)
            answer = integrated(payload)
            answer["evidence_ids"] = []
            with self.assertRaises(ValueError):
                l2.validate(answer,inputs)
            from fxiii import fundamentals as f
            macro = f.pair(dict(version=1,origin=0,at=NOW-30,as_of=NOW-32,valid_until=NOW+5,
                                id="macro:"+"1"*64,model_id=1,prompt=2,
                                legs={"USD":f.leg(direction=1),"JPY":f.leg(direction=-1)}),"USDJPY",NOW)
            both = l2.join(obs,macro,q)
            both.validate(obs,NOW)
            self.assertEqual(inputs.quantitative,both.quantitative)
            with self.assertRaises(ValueError):
                both.validate(obs,NOW+5)
            with self.assertRaises(ValueError):
                l2.join(obs,dict(macro,at=NOW+1),q).validate(obs,NOW)
            q["facts"]["frames"]["H4"]["return_bp"] = -123
            with self.assertRaises(ValueError):
                inputs.validate(obs,NOW)

    def test_no_macro_veto_and_references(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,j,obs,_ = choices.SelectionTests().setup(d)
            bars = [dict(t=i,c=100+i,v=5) for i in range(21)]
            q = l3.market(obs,{tf:dict(origin=obs.received,bars=bars) for tf in ("H4","M15")},
                          {},None,None,None,[])
            inputs = l2.join(obs,None,q)
            class Model:
                def select_contextual(self,payload,settings):
                    from fxiii.contracts import Usage
                    raw = integrated(payload)
                    s = payload["signals"][0]
                    r = payload["research"][0]
                    raw["option_id"] = s["option_id"]
                    raw["evidence_ids"].extend([s["signal_evidence_id"],r["validation_evidence_id"]])
                    raw["reason"]="synthetic"
                    return raw,Usage("L2","contextual_selection",settings.model,1,1,0,"ok")
            result = selection.run(obs,inputs,ledger,Model(),ModelSettings("mock",60,True),
                                   j,lambda:choices.NOW,exploratory=True)
            self.assertEqual(result["status"],"hypothetical_selection",result)
            self.assertFalse(result["dispatch"])
            self.assertEqual(result["allocation"]["lots"],0)

    def test_as_of_and_control(self):
        at = activity.AT
        sample = dict(at=at,until=at+100,id="macro:fixture",legs={"USD":["DOWN",1],"JPY":["UP",1]})
        history = macro_replay.Timeline([sample])
        self.assertIsNone(history.at(at-1))
        self.assertIsNone(history.at(at+100))
        self.assertEqual(macro_replay.contrast(history.at(at),"USDJPY",at),-1)
        self.assertEqual(macro_replay.contrast(history.at(at),"JPYUSD",at+50),.5)
        menu = policy.candidates([activity.E],{"USDJPY":activity.C},{},"full")
        x = menu[0]
        baseline = replace(activity.RULE,macro_weight=0)
        self.assertEqual(policy.rank(x,baseline)[:2],policy.rank(x._replace(macro=-1),baseline)[:2])
        self.assertEqual(policy.rank(x._replace(macro=-1),replace(activity.RULE,macro_weight=1))[1].route.side,-1)
        steps = [(at,False,dict(full=menu,macro=sample),{"USDJPY":activity.bars(at)})]
        result = replay.play(steps,activity.RULE,activity.CFG,{},True)
        self.assertEqual(result["counts"]["paired_macro"],1)
        self.assertEqual(result["macro_sources"][0][1],sample["id"])
