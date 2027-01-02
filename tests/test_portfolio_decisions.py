"""No numerical imports. Synthetic decisions, maturation and audit contracts."""
from dataclasses import replace
from datetime import date
import json
import unittest

from fxiii.portfolio.decision import prepare, fill_terms, capacity, DRAWDOWN
from fxiii.portfolio.forecast import Forecast, Quote, next_day
from fxiii.portfolio.opportunity import Estimate, Payoff, measures
from fxiii.portfolio.risk import Risk
from fxiii.portfolio.sensitivity import decision_template, template, expand, configuration, batch_plan
from fxiii.portfolio.virtual import View

DAY = date(2024, 5, 10)
CASH = 1_000_000
PAIR = ("EURJPY", "USDJPY")
QUOTES = dict.fromkeys(PAIR, Quote(100.,100.01))
SIGNAL = View(1,.8,False,False,30.,"")
FC = Forecast(DAY,52,DAY,{},dict.fromkeys(PAIR,40.),(),"ready",
              {"EURJPY":{"USDJPY":.8}})


def decide(views, **kwargs):
    return prepare("virtual",FC,QUOTES,CASH,CASH,CASH,None,1,views=views,
                   risk=Risk("fixed"), **kwargs)


class Decisions(unittest.TestCase):
    def test_opt_in_design_pairs_and_strict_policy(self):
        d = decision_template()
        cells = expand(d)
        self.assertEqual(len(expand(template())),140)
        self.assertEqual(cells, expand(json.loads(json.dumps(d, sort_keys=True))))
        self.assertTrue(any(c["changes"] == {"alert":"dual","loss_recall":.95,"winner_veto":0.}
                            for c in cells.values()))
        cfg = configuration(d, 96)
        part = batch_plan({"virtual_ai":cfg},{"S0000":cells["S0000"]})
        self.assertEqual(part["_cells"]["S0000"]["gap_policy"],"evidence")
        self.assertNotIn("ranking",part["virtual_ai"]["profiles"][0])
        for axis in ("sizing","ranking","alert","gap_policy"):
            with self.assertRaises(ValueError):
                expand({**d,"base":{**d["base"],axis:"disabled"}})
            with self.assertRaises(ValueError):
                expand({**d,"levels":{axis:["off"]},"crosses":[]})
        del d["base"]["alert"]
        with self.assertRaises(ValueError):
            expand(d)

    def test_joint_warning_diagnostics_and_maturity(self):
        model = Payoff(1)
        symbols = ("USDJPY","CHFJPY","EURJPY","GBPJPY")
        signals = dict.fromkeys(symbols, replace(SIGNAL,warning=True,abstain="loss_warning"))
        entry = dict.fromkeys(symbols,Quote(100.,100.01))
        end = {s:Quote(99.,99.01) if i else Quote(102.,102.01) for i,s in enumerate(symbols)}
        day = DAY
        for i in range(8):
            pred = model.predict(signals)
            self.assertIsNone(pred["USDJPY"])
            model.remember(day,signals,entry,pred)
            self.assertIsNone(model.predict(signals)["USDJPY"])
            if not i:
                with self.assertRaises(ValueError):
                    model.mature(day,end)
                with self.assertRaises(ValueError):
                    model.remember(day,signals,entry,pred)
            day = next_day(day)
            model.mature(day,end)
        pred = model.predict(signals)
        self.assertEqual(pred["USDJPY"].days,8)
        self.assertLess(pred["USDJPY"].loss_probability,pred["EURJPY"].loss_probability)
        self.assertGreater(pred["USDJPY"].gain_bp,pred["EURJPY"].gain_bp)
        self.assertIsNone(model.predict({"USDJPY":SIGNAL})["USDJPY"])
        model.remember(day,signals,entry,pred)
        model.mature(next_day(day),{"EURJPY":end["EURJPY"]})
        result = measures(model.diagnostics)
        self.assertEqual(result["counts"]["unpriced"],3)
        self.assertEqual(result["counts"]["predictions"],1)
        self.assertEqual(result["winner_rejection"],1.)
        self.assertEqual(result["warning_recall"],1.)
        self.assertGreater(result["loss_brier"],0.)

    def test_warning_wins_and_dual_retains_cash(self):
        bad = Estimate(42,10,.9,1.,30.)
        good = Estimate(42,10,.1,60.,1.)
        views = {"USDJPY":replace(SIGNAL,warning=True,abstain="loss_warning"),"EURJPY":SIGNAL}
        estimates = {"USDJPY":good,"EURJPY":bad}
        self.assertEqual(decide(views,estimates=estimates)[0].symbol,"EURJPY")
        action,audit = decide(views,alert="dual",estimates=estimates)
        self.assertEqual(action.action,"flat")
        reasons = {r["symbol"]:r["reason"] for r in audit}
        self.assertEqual(reasons["USDJPY"],"loss_warning")
        self.assertEqual(reasons["EURJPY"],"expected_loss")

    def test_same_candidates_alternate_rankings(self):
        views = {"USDJPY":SIGNAL,"EURJPY":replace(SIGNAL,expected_bp=20.)}
        estimates = {"USDJPY":Estimate(40,10,.6,3.,8.),"EURJPY":Estimate(42,10,.1,60.,1.)}
        self.assertEqual(decide(views)[0].symbol,"USDJPY")
        for opts in (dict(ranking="second"),dict(ranking="payoff",estimates=estimates),
                     dict(ranking="random",draw=.75)):
            intent, audit = decide(views,**opts)
            self.assertEqual(intent.symbol,"EURJPY")
            self.assertEqual(sorted(r["rank"] for r in audit if "rank" in r),[1,2])
        self.assertEqual(decide(views,ranking="efficiency")[0].symbol,"USDJPY")
        for rank in ("payoff","second","random"):
            self.assertEqual(decide({"USDJPY":replace(SIGNAL,expected_bp=1.)},
                                    ranking=rank,estimates=estimates)[0].action,"flat")

    def test_drawdown_recovery_never_increases_the_cap(self):
        r = Risk("adaptive")
        def multiplier(side=1):
            return r.allocation(FC,"USDJPY",SIGNAL,side,CASH*.97,CASH,DRAWDOWN)[0]
        orig = multiplier()
        trade = dict(net_jpy=-50,basis=100000,symbol="EURJPY",side=1)
        r.settled(trade)
        self.assertLess(multiplier(),multiplier(-1))
        self.assertLess(multiplier(-1),orig)
        for _ in range(10):
            r.end(CASH*.97,CASH,False,False,True)
        self.assertEqual(multiplier(),orig)
        r.end(CASH,CASH,False,False,True)
        self.assertEqual(r.report()["counts"]["recoveries"],1)
        self.assertEqual(r.report()["longest_underwater_priced_days"],10)
        self.assertLess(multiplier(),1.)
        self.assertLess(r.allocation(FC,"USDJPY",replace(SIGNAL,alarm=True),1,
                                     CASH*.97,CASH,DRAWDOWN)[0], orig)

    def test_scaled_capacity_is_rechecked_at_fill_and_hard_limit_remains(self):
        intent,_ = decide({"USDJPY":SIGNAL})
        args = ("USDJPY",QUOTES["USDJPY"],QUOTES,CASH,CASH,CASH,intent.stop_bp,1,1)
        self.assertEqual(capacity(*args,scale=1.1),0)
        self.assertEqual(capacity(*args,scale=-.1),0)
        terms,_ = fill_terms(replace(intent,risk_scale=.5),QUOTES,CASH,CASH,CASH,1,days=1)
        self.assertEqual(terms["units"],capacity(*args,scale=.5))
        self.assertLess(terms["units"],intent.units)
        self.assertEqual(fill_terms(intent,QUOTES,920000,CASH,CASH,1,days=1)[1],"below_minimum")
        self.assertEqual(prepare("virtual",FC,QUOTES,920000,CASH,CASH,None,1,
                                 views={"USDJPY":SIGNAL},risk=Risk("adaptive"))[0].reason,"loss_limit")
