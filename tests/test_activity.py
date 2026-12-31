"""Synthetic checks for the offline activity study."""
from dataclasses import replace
from unittest import TestCase

from fxiii import activity_inputs as data, activity_policy as pol, activity_replay as sim
from fxiii import episode_policy as old, episode_market as market

AT = 1704844800
CFG = dict(initial=1000000.,fee=2.1,friction=.2,switch=.2)
V = market.View(100.,1.,1,1,1,1,1.,False,.5,.1,0.,1.,3,7,[])
E = old.outlook(old.Route("USDJPY",1,1.,.6,V),2.1)
C = data.Context(.1,.2,1,.25,0,.1,1,False,20.,1.,8,True,0,3,19.,21.)
RULE = pol.Rule("full")


def bars(at,ask=100.02):
    return [(t,100.,100.05,99.95,100.,0,ask,ask+.05,ask-.05,ask) for t in range(at,at+900,60)]


def entry(side):
    b = sim.Book(CFG)
    e = replace(E,route=replace(E.route,side=side))
    b.execute(AT,old.Action("open",e,fraction=.5,style="trend",reason="entry"),
              {"USDJPY":bars(AT)},RULE)
    return b


class Activity(TestCase):
    def test_prefix_and_controls(self):
        first = pol.designs(36)
        self.assertEqual(first,pol.designs(72)[:len(first)])
        self.assertRaises(ValueError,pol.designs,True)
        self.assertEqual(len(first),len({r.name for r in first}))
        self.assertTrue(set(data.MASKS)<={r.name for r in first})

    def test_use_only_closed(self):
        t = data.WEEK*8
        self.assertEqual(data.normalize({j*data.WEEK:j for j in range(12)},t,10),6.5)
        self.assertIsNone(data.normalize({t:2},t,1))
        self.assertEqual(data.last({"H4":{t:"new",t-data.H4:"closed"}},"H4",t+60),"closed")

    def test_two_sides(self):
        for side in (-1,1):
            b = entry(side)
            self.assertAlmostEqual(b.position.price,100.02 if side==1 else 100.)
            units = b.position.units
            b.execute(AT+900,old.Action("exit",reason="end"),{"USDJPY":bars(AT+900)},RULE)
            self.assertIsNone(b.position)
            self.assertAlmostEqual(b.net+b.fees,-.02*units)
            self.assertAlmostEqual(b.spread,.02*units)
            self.assertEqual(b.exits[0][6],15)
            self.assertLessEqual(b.loss,b.limit)

    def test_short_stop_on_ask(self):
        b = entry(-1)
        b.execute(AT+900,old.Action("exit",reason="thesis_end"),{"USDJPY":bars(AT+900,101.3)},RULE)
        self.assertEqual(b.exits[0][2],"stop")
        self.assertAlmostEqual(b.fills[-1][3],101.3)

    def test_fork_and_missing(self):
        b = entry(1)
        clone = b.fork()
        clone.touch((AT+900,100.,100.,100.,100.,0,None,None,None,None))
        self.assertEqual(clone.censor,"no_quote")
        self.assertFalse(b.censor)
        self.assertIsNot(clone.position,b.position)
        clone.position.units = 0
        self.assertGreater(b.position.units,0)

    def test_volume_is_ablated(self):
        def x(c,mode):
            return pol.candidates([E],{"USDJPY":c},{},mode)[0]
        changed = C._replace(v=2.,multi=-1,late=-2.,turn=-1,peers=-.8)
        self.assertEqual(x(C,"price").pressure,x(changed,"price").pressure)
        self.assertNotEqual(x(C,"full").pressure,x(changed,"full").pressure)
        self.assertEqual(data.group_key(C,*data.MASKS["price"]),
                         data.group_key(changed,*data.MASKS["price"]))

    def test_both_directions_and_wait(self):
        menu = pol.candidates([E],{"USDJPY":C},{},"full")
        b = sim.Book(CFG)
        a = pol.review(AT,menu,b,RULE,False)
        self.assertEqual(a.kind,"wait")
        a = pol.review(AT+900,menu,b,RULE,False)
        self.assertEqual(a.kind,"open")
        self.assertEqual(a.evidence.route.side,1)
        sel = pol.rank(menu[0],replace(RULE,name="reverse"))
        self.assertEqual(sel[1].route.side,-1)
        self.assertEqual(pol.review(AT,[],b,RULE,False).reason,"missing")

    def test_conditional_shrinkage(self):
        z = data.Bar(0,1.,.8,-1.,2.,-3.,5.,240,30.)
        model = data.estimate([(C,z)]*50)
        p = data.forecasts(C,model,data.MASKS["full"])
        self.assertGreater(p[0],.5)
        self.assertLess(p[1],.5)
        self.assertGreater(p[2],.5)
        self.assertEqual(p[-1],50)
