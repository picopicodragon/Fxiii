"""Offline swing actions on synthetic observations only."""
from collections import Counter
from dataclasses import replace
from unittest import TestCase

from fxiii import action_options as opts, action_paths as paths, action_policy as policy
from fxiii import action_report as report, action_study as study, timeframes
from fxiii import activity_inputs as data, activity_policy as pol
from fxiii import episode_policy as old, episode_market as market

AT = 1704844800
CFG = dict(initial=10000000.,fee=2.1,friction=.2,switch=.2,seed=711)
S = "USDJPY"
V = market.View(100.,1.,1,1,1,1,1.,False,.5,.1,0.,1.,3,7,[])
C = data.Context(.1,.2,1,.25,0,.1,1,False,20.,1.,8,True,0,3,19.,21.)


def point(v=V,timing=timeframes.Timing(1,1,1,1),pivot=None):
    e = old.outlook(old.Route(S,1,1.,.6,v),2.1)
    x, = pol.candidates([e],{S:C},{},"full",{S:timing})
    pulse = opts.Pulse(1,1,1.1,pivot,AT)
    return opts.Point(x,pulse,opts.state(x,pulse),None,.3,1)


def fixture():
    p = point()
    menus = dict(full=[p.candidate],legacy=[p.candidate.ev])
    steps = []
    for t in range(AT,AT+2700,900):
        bars = [(k,100.,100.05,99.95,100.,0,100.02,100.07,99.97,100.02)
                for k in range(t,t+900,60)]
        steps.append((t,t==AT+1800,menus,{S:bars}))
    return steps,[{S:p} for _ in steps],{a.arm:a for a in opts.offers(p,AT)}


class Actions(TestCase):
    def test_wait_latency_and_crossed_prices(self):
        steps,panels,arms = fixture()
        for arm,wait in zip(opts.ARMS[:4],opts.WAITS,strict=True):
            r = paths.settle(steps,panels,0,arms[arm],CFG)
            self.assertEqual(r["fills"][0][0],AT+60*(wait+1))
            self.assertEqual(r["fills"][0][3],100.02)
            self.assertEqual(r["fills"][-1][3],100.)
            self.assertAlmostEqual(-r["net"],r["cost"])
        short = paths.settle(steps,panels,0,arms["opposite"],CFG)
        self.assertEqual([x[3] for x in short["fills"]],[100.,100.02])
        self.assertLess(short["net"],0)
        self.assertEqual(paths.settle(steps,panels,0,arms["bounce"],CFG)["reason"],"unconfirmed")
        self.assertEqual(paths.settle(steps,panels,1,arms["after15"],CFG)["reason"],"expired")

    def test_size_and_event_risk(self):
        steps,panels,arms = fixture()
        cfg = dict(CFG,initial=1000000.)
        p = panels[0][S]
        event = replace(p,candidate=p.candidate._replace(macro_risk=1.))
        adjusted = opts.offers(event,AT)[0]
        self.assertEqual(paths.settle(steps,panels,0,arms["now"],cfg)["entries"],1)
        self.assertLess(adjusted.size,arms["now"].size)
        self.assertEqual(paths.settle(steps,panels,0,adjusted,cfg)["reason"],"budget")
        self.assertEqual(paths.settle(steps,panels,0,adjusted,CFG)["entries"],1)
        self.assertFalse(policy.eligible(opts.features(event,adjusted,AT)))

    def test_missing_and_unresolved_are_not_cash(self):
        steps,panels,arms = fixture()
        self.assertIsNone(paths.settle(steps[:1],panels,0,arms["now"],CFG)["net"])
        bars = steps[0][3][S]
        bars[1] = (*bars[1][:6],None,None,None,None)
        for arm in ("now","bounce"):
            self.assertIsNone(paths.settle(steps,panels,0,arms[arm],CFG)["net"])

    def test_confirmation_order(self):
        early = [1,3,2,1,0]
        late = [0,1,2,3,1]
        self.assertEqual(opts.order(late,early),"volume_first/1/1")
        self.assertEqual(opts.order(early,late),"price_first/1/1")
        self.assertEqual(opts.order(late,late),"simultaneous/1/1")
        self.assertEqual(opts.order([-x for x in late],late),"simultaneous/-1/1")
        self.assertEqual(opts.order([1]*5,late),"volume_only")

    def test_early_recovery_and_peak(self):
        early = point(replace(V,hour=-1),timeframes.Timing(-1,1,1,1))
        self.assertEqual(early.phase,"early_recovery")
        self.assertIn("early",{x.arm for x in opts.offers(early,AT+900)})
        steps,panels,arms = fixture()
        self.assertIn("retest",arms)
        self.assertNotIn("retest",{a.arm for a in opts.offers(point(),AT+900)})
        panels[1][S] = point(replace(V,mark=100.3),pivot=1)
        r = paths.settle(steps,panels,0,arms["harvest"],CFG)
        self.assertEqual([x[5] for x in r["fills"]],["entry","reductions","thesis_end"])
        self.assertEqual(sum(x[4] for x in r["fills"][1:]),r["fills"][0][4])

    def test_stop_recovery_limited_and_gap(self):
        steps,panels,arms = fixture()
        bars = steps[0][3][S]
        bars[2] = (*bars[2][:3],98.,*bars[2][4:])
        panels[1][S] = point(replace(V,mark=100.3))
        normal = paths.settle(steps,panels,0,arms["now"],CFG)
        retry = paths.settle(steps,panels,0,arms["retry"],CFG)
        self.assertEqual(normal["entries"],1)
        self.assertEqual(retry["entries"],2)
        self.assertEqual(retry["trades"][0]["reason"],"stop")
        self.assertEqual(retry["trades"][0]["net"],normal["net"])
        bars.pop(6)
        self.assertEqual(paths.settle(steps,panels,0,arms["retry"],CFG)["reason"],"missing_recovery")

    def test_scale_preserves_core(self):
        steps,panels,arms = fixture()
        book = paths.Book(CFG)
        p = panels[0][S]
        q = steps[0][3][S][1]
        for kind in ("open","add"):
            book.buy_or_sell(AT,old.Action(kind,p.evidence(1),fraction=.16,style="trend"),q)
        self.assertGreater(book.position.units,book.core)
        core = book.core
        book.close(AT+60,100.2,"reductions",True)
        self.assertEqual(book.position.units,core)

    def test_learning_only_on_completed_episodes(self):
        steps,panels,arms = fixture()
        row = opts.features(panels[0][S],arms["now"],AT)
        trial = dict(report.CASH,net=3000.,entries=1)
        m = policy.Memory()
        d = policy.designs(1,7)
        self.assertEqual(d,policy.designs(3,7)[:1])
        def observe():
            return [dict(at=AT,menu=[row,row],outcomes=[trial,trial])]
        for _ in range(policy.MINIMUM):
            self.assertFalse(policy.select_episode(observe(),m,d,2500,7))
            m.learn(observe())
        self.assertEqual(m.predict(row)["n"],policy.MINIMUM)
        self.assertIsNone(m.predict(dict(row,macro="neutral")))
        before = policy.select_episode(observe(),m,d,2500,7)
        self.assertTrue(before)
        trial["net"] = -3000.
        self.assertEqual(before,policy.select_episode(observe(),m,d,2500,7))
        for _ in range(9):
            m.learn(observe())
        self.assertEqual(m.predict(row)["state"],"sleeping")
        trial["net"] = 3000.
        for _ in range(4):
            m.learn(observe())
        self.assertTrue(any(k.endswith("->reviving") for k in m.transitions))
        self.assertFalse(policy.eligible(dict(row,risk=.9)))

    def test_costs_and_refutation(self):
        steps,panels,arms = fixture()
        cfg = dict(CFG,designs=policy.designs(2,711))
        r = report.Report(cfg,policy.Memory())
        obs = paths.experiment(steps,panels,cfg)
        r.record(dict(year=2024),obs,study.baseline(steps,CFG))
        totals = r.summary()
        self.assertEqual(totals["policies"]["cash"]["net"],0)
        self.assertEqual(totals["shadow"]["arm/now"]["observations"],2)
        self.assertEqual(totals["hindsight"]["cash/pass"]["avoided_loss"],1)
        self.assertEqual(report.nominate(totals),"cash")
        c = Counter()
        report.compare(c,dict(net=33.,entries=1),report.CASH)
        self.assertEqual(c["missed_cash"],33.)
        self.assertRaises(ValueError,study.plan,None,None,None,None,1,1,None,"oracle")
        self.assertRaises(ValueError,policy.designs,True,1)
