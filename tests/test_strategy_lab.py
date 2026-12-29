import random
import unittest
from fxiii import strategy_lab as lab


class SearchParts(unittest.TestCase):
    def test_space(self):
        self.assertEqual(len(set(lab.initial())),63)
        self.assertIn(lab.BASE,lab.initial())
        for i in (0,1,lab.SPACE-1):
            self.assertIn(lab.check(lab.unpack(i,lab.GRID))[0],lab.GRID["signal"])
        for item in ({"code":"run"},dict(zip(lab.GRID,lab.BASE),delay=True),
                     dict(zip(lab.GRID,lab.BASE),end=60)):
            with self.assertRaises(ValueError):
                lab.check(item)

    def test_proposals(self):
        parents=list(lab.initial())
        child=lab.children(random.Random(1),parents)
        self.assertEqual(lab.check(dict(zip(lab.GRID,child))),child)
        score=lab.posterior({parents[0]:0.,parents[-1]:1.})
        self.assertGreater(score(parents[-1]),score(parents[0]))
        for x in lab.neighbors(lab.BASE):
            self.assertEqual(sum(a!=b for a,b in zip(x,lab.BASE)),1)

    def test_dates(self):
        seq="202601 202602 202603 202604 202605".split()
        self.assertEqual(lab.months(seq),seq)
        for bad in (seq[::-1],seq[:-1],seq[:-1]+["202604"],seq[:-1]+["202613"]):
            with self.assertRaises(ValueError):
                lab.months(bad)

    def test_filters(self):
        def row(value):
            return dict(eligible=True,counts={},stress3_jpy=value,daily=dict.fromkeys(range(15),value))
        a,b=row(2),row(1)
        self.assertEqual(lab.screen([a]*3,[b]*3,100),"research_only")
        self.assertNotEqual(lab.screen([a]*3,[a]*3,100),"research_only")
        b["counts"]["missing"]=1
        self.assertNotEqual(lab.screen([a]*3,[b]*3,100),"research_only")

    def test_session_and_breakout(self):
        f=dict(atr=1,fast=1,slow=2)
        lab.signals([(0,1,2,1,2)]*20+[(1,2,4,2,4)],f)
        self.assertEqual(f["breakout"],1)
        self.assertEqual(lab.decisions(0,{"USDJPY":f},(*lab.BASE[:2],1,*lab.BASE[3:])),[])
