"""Synthetic only. Test the direction/timing boundary through both research paths."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from fxiii import timeframes as tf, layer_two, layer_three, macro_lab
from fxiii import activity_policy as pol, activity_replay as sim
from test_activity import AT, CFG, E, C, RULE, bars, entry
from test_market_runtime import integrated


def candidate(timing=tf.Timing(1,1,1), **changes):
    route = replace(E.route,view=replace(E.route.view,**changes))
    return pol.candidates([replace(E,route=route)],{"USDJPY":C},{},"full",{"USDJPY":timing})[0]


class Timeframes(unittest.TestCase):
    def test_close_only_and_missing(self):
        tape = dict(t=list(range(0,1860,60)),bc=[1.]*15+[3.]*14+[2.,99.],n=[2]*15+[3]*16)
        self.assertEqual(tf.closed_timing(tape,30,1800),tf.Timing(1,-1,-1,1))
        self.assertIsNone(tf.closed_timing(tape,31,1800).execution)
        for values in tape.values():
            del values[20]
        self.assertEqual(tf.closed_timing(tape,29,1800),tf.Timing(None,-1,-1,None))

    def test_short_macro_outlook_cannot_move_structural_pressure(self):
        from fxiii import fundamentals as f
        from test_fundamentals import record
        def project(short):
            snapshot = f.project(record(AT,["pressure:50","m15:"+str(short)]))
            return f.evaluate(f.pair(snapshot,"USDJPY",AT),"USDJPY",AT)
        self.assertEqual(project(100),project(-100))
        self.assertIsNotNone(project(100))

    def test_auto_and_controls(self):
        x = candidate()
        self.assertEqual(pol.center(x,RULE),"H4")
        y = candidate(h4=-1)._replace(macro=.8)
        self.assertEqual(pol.center(y,RULE),"D1")
        self.assertEqual(pol.center(y,replace(RULE,name="macro_contrary")),"H4")
        self.assertEqual(pol.center(y,replace(RULE,macro_weight=0)),"H4")
        self.assertEqual(pol.center(candidate(h4=0),RULE),"H1")
        settings = macro_lab.design(1,"stress",0,1,1)
        self.assertTrue({"fixed_H4","fixed_H1","fixed_D1","no_timing"} <= set(settings["policies"]))
        self.assertEqual(pol.center(y,replace(RULE,center="H1")),"H1")
        self.assertEqual(tf.center({"M15":1,"M5":1,"M1":1}),"UNKNOWN")

    def test_lower_changes_never_reverse_rank(self):
        rule = replace(RULE,delay=0)
        baseline = pol.rank(candidate(),rule)
        for t,reason in [(tf.Timing(-1,1,1),"pullback"),(tf.Timing(1,-1,1),"wait_setup"),
                         (tf.Timing(1,1,-1),"wait_execution")]:
            x = candidate(t,fast=-1,flow=-1,reversal=-1)
            score,e,_ = pol.rank(x,rule)
            self.assertEqual((score,e.route.side),(baseline[0],baseline[1].route.side))
            b = sim.Book(CFG)
            a = pol.review(AT,[x],b,rule,False)
            self.assertEqual((a.kind,a.reason),("wait",reason))
            self.assertEqual(pol.review(AT,[x],b,replace(rule,timing=False),False).kind,"open")

    def test_scale_relationship_is_symmetric(self):
        for side in (1,-1):
            slow = (side,side,side,-side)
            early = tf.Timing(-side,side,side)
            self.assertEqual(early.phase(*slow),"early_recovery")
            self.assertEqual(early._replace(short=side).phase(*slow),"resuming")
            self.assertEqual(early.phase(side,-side,-side,-side),"aligned")
            self.assertEqual(early.phase(side,side,0,-side),"unclear")

    def test_exit_priority(self):
        b = entry(1)
        x = candidate(tf.Timing(-1,-1,-1),mark=101.)
        a = pol.review(AT+900,[x],b,RULE,False)
        self.assertEqual((a.kind,a.style),("hold","protect"))
        self.assertEqual(pol.review(AT+900,[x],b,RULE,True).kind,"exit")
        z = candidate(tf.Timing(-1,-1,-1),h4=-1,day=-1)
        self.assertEqual(pol.review(AT+900,[z],b,RULE,False).kind,"exit")

    def test_review_and_counterfactual_counts(self):
        x = candidate(tf.Timing(-1,1,1))
        steps = [(AT,False,dict(full=[x]),{"USDJPY":bars(AT)})]
        result = sim.play(steps,RULE,CFG,{},detail=True)
        self.assertEqual(result["counts"]["timing_pullback"],1)
        self.assertEqual(result["counts"]["center_H4"],1)
        self.assertEqual(result["entries"],0)
        self.assertEqual(result["actions"][0][-1][0][-2:],("pullback","short_adjustment"))
        self.assertEqual(result["counts"]["phase_short_adjustment"],1)
        rows = macro_lab.experiment(steps,CFG,["persistent"],[replace(RULE,macro_weight=0)],0,{})
        self.assertEqual(rows["persistent","full"]["timing_pullback"],1)

    def test_forward_role_schema(self):
        obs = SimpleNamespace(symbol="USDJPY",id="o",origin=AT,received=AT,bid=100.,ask=100.01)
        def payload(keys):
            frames = {k:dict(origin=AT,bars=[dict(c=100+i,v=10+i) for i in range(21)]) for k in keys}
            q = layer_three.market(obs,frames,{},None,None,None,[])
            inputs = layer_two.join(obs,None,q)
            return inputs,inputs.payload(obs,[],"research",AT,[])
        inputs,data = payload(tf.ROLES)
        roles = data["layer_three"]["facts"]["timeframes"]
        self.assertEqual(set(roles["structure"]),{"W1","D1","H4","H1"})
        self.assertEqual(roles["timing"],dict(short=1,setup=1,execution=1,ticks=1))
        raw = integrated(data)
        layer_two.validate(raw,inputs)
        for k in ("M15","M5","M1","W1"):
            raw["assessment"]["center"] = k
            with self.assertRaisesRegex(ValueError,"invalid_center"):
                layer_two.validate(raw,inputs)
        raw = integrated(data)
        raw["option_id"] = "x"
        raw["assessment"]["timing"] = "WAIT"
        with self.assertRaisesRegex(ValueError,"timing_not_ready"):
            layer_two.validate(raw,inputs)
        inputs,data = payload(["H4"])
        raw = integrated(data)
        raw["assessment"]["timing"] = "READY"
        with self.assertRaisesRegex(ValueError,"invalid_timing"):
            layer_two.validate(raw,inputs)
