import io
from pathlib import Path
import random
import subprocess
import tempfile
from unittest import TestCase

from fxiii import fast_price as fast, coverage as c, price_report as report
from collections import Counter


class FastPrice(TestCase):
    def test_native_equivalence(self):
        # Offline fixture only. Compare to the existing engine, never open a local plan.
        frames=[]
        for h in range(32):
            at=1704067200+3600*h
            fs={}
            rows={}
            for j,s in enumerate(("USDJPY","EURJPY","GBPJPY","EURUSD")):
                direction=1 if (h+j)%3 else -1
                fs[s]=dict(price=100.,fx=1.,slow=direction*5.,fast=3.,relative=(-1)**j,
                           atr=.03,stop=6.,regime="range" if j%2 else "trend",
                           breakout=1,wick=-1,acceleration=0,mt4=dict.fromkeys(fast.mt.SECONDS,direction))
                count={0:0,1:4,2:19}.get(h,60)
                rows[s]=[((at+60*i)*1000,100.,100.+.002*i,99.99,100.+.001*i) for i in range(count)]
                if h==3:rows[s]=rows[s][1:]
                if h==4:rows[s]=rows[s][6:]
                if h==5:del rows[s][9]
                if h==6:rows[s]=rows[s][53:]
            frames.append((at,fs,rows))
        c.prepared(frames)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            exe=folder/"price.exe"
            source=Path(fast.__file__).with_name("fast_price.cpp")
            subprocess.run(["g++","-std=c++17","-O3","-ffp-contract=off",str(source),"-o",str(exe)],check=True)
            raw,count=fast.replay(frames,exe,folder)
            self.assertLess(count,1440)
            rng=random.Random(29)
            ids=set(rng.sample(range(fast.TOTAL),800))
            ids.update(range(243))
            ids.add(fast.TOTAL-1)
            for i in ids:
                expected=c.evaluate_m1(frames,c.config(fast.GRID,i),{})
                fast.reconcile(raw,i,expected)
            self.assertGreater(fast.decode(raw,0)["empty_hour"],0)
            with self.assertRaises(ValueError):
                fast.reconcile(raw,0,dict(expected,status="invalid"))
            with self.assertRaises(ValueError):
                fast.decode(raw[:-1],0)

    def test_report(self):
        monthly={"201001":Counter(),"201501":Counter()}
        summary=report.metrics([("201001",(-5,-10,.1,0,0,2,1,1,2,3)),
                                ("201501",(8,2,.2,0,0,8,2,0,0,0))],monthly)
        self.assertEqual((summary["missing"],summary["clean_months"]),(6,1))
        self.assertEqual((summary["net_sensitivity"],summary["observed_contribution"]),(3,10))
        self.assertEqual(monthly["201001"]["gap_configs"],1)
        with self.assertRaises(ValueError):
            fast.pack([],io.BytesIO())
