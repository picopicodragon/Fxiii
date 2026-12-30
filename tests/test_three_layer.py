import unittest
from types import SimpleNamespace
from fxiii import allocation as a, three_layer as t


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.inputs=dict(price=150.,conversion=1.,stop_bp=20.,cost_bp=2.,equity=1e6,
                         peak=1e6,opening=1e6,positions=[],contract=a.PAPER,complete=True)

    def size(self,**kwargs):
        return a.allocate("USDJPY",**(self.inputs|kwargs))

    def test_caps(self):
        p=self.size()
        self.assertAlmostEqual(p["lots"],.05)
        self.assertFalse(p["dispatch"])
        self.assertLessEqual(p["risk"],2500)
        self.assertEqual(self.size(quality=.5)["lots"],.02)
        self.assertEqual(self.size(mode="fixed")["lots"],.01)
        self.assertEqual(self.size(stop_bp=100)["lots"],.01)
        for symbol in ("EURJPY","USDCHF","USDJPY"):
            self.assertFalse(self.size(positions=[dict(p,symbol=symbol)])["lots"])
        self.assertEqual(self.size(positions=[dict(p,symbol="EURGBP")])["leverage"],1.5)
        self.assertFalse(self.size(positions=[dict(p,symbol="EURGBP",risk=4999)])["lots"])

    def test_invalid_or_loss(self):
        for case in (dict(complete=False),dict(positions=[{}]),dict(conversion=None),
                     dict(stop_bp=0),dict(quality=float("nan")),dict(equity=980000),
                     dict(equity=920000,opening=920000),dict(contract=None)):
            self.assertEqual(self.size(**case)["lots"],0)
        o=SimpleNamespace(symbol="USDJPY",config={"exit":"BRACKET"})
        self.assertEqual(a.recommendation(o,.5)["lots"],0)
        self.assertEqual(a.recommendation(o,.5,self.inputs)["lots"],.02)
        o.config["exit"]="TIME"
        self.assertEqual(a.recommendation(o,.5,self.inputs)["lots"],0)


class ReplayTests(unittest.TestCase):
    def bars(self,hour):
        return [((hour*60+i)*60000,150.,150.02,149.99,150.01) for i in range(60)]

    def test_order(self):
        f=t.factors({"USDJPY":self.bars(0)})["USDJPY"]
        self.assertIsNone(f["relative"])
        rows=self.bars(1)
        rows[1]=(3660000,150.,151.,149.,150.)
        self.assertLess(t.trade(rows,3600,f,1,False),0)
        self.assertGreater(t.trade(rows,3600,f,1,True),0)
        # Missing pre-entry minute is irrelevant. A missing entry still blocks.
        self.assertEqual(t.trade(rows[1:],3600,f,1,False),t.trade(rows,3600,f,1,False))
        self.assertIsNone(t.trade(rows[2:],3600,f,1,False))
        self.assertEqual(t.path(rows[:2],3600,f,1,False)[1],None)
        self.assertEqual(t.path(rows[6:10]+rows[11:],3600,f,1,True)[1],"exit")
        self.assertEqual(t.path(rows[7:],3600,f,1,True)[1],"entry")
        self.assertEqual(t.path([],3600,f,1,True)[1],"empty")
        self.assertEqual(t.trade(rows[6:],3600,f,1,True),t.trade(rows,3600,f,1,True))
        self.assertFalse(t.factors({"USDJPY":rows[:-1]}))

    def test_grid(self):
        def run(after):
            return t.simulate([(0,{"USDJPY":self.bars(0)}),(3600,after)],3600)["results"]
        result=run({"USDJPY":self.bars(1)})
        self.assertEqual(len(result),147)
        key="trend/fixed/risk"
        row=result[key]
        self.assertEqual(row["counts"]["filled"],1)
        self.assertLess(row["stress3_jpy"],row["modeled_jpy"])
        self.assertEqual(result["trend/pass/risk"]["modeled_jpy"],0)
        missing=run({})[key]
        self.assertEqual(missing["counts"]["missing"],1)
        self.assertEqual(row["peak_leverage"],missing["peak_leverage"])
        self.assertLess(missing["modeled_jpy"],0)
        self.assertIsNone(row["total_net"])
