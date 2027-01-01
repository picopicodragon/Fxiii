"""Extra synthetic checks in the hosted NumPy job. No web or live archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fxiii import joint_catalog as cat, joint_study as js, joint_panel as panel
from fxiii import linked_market as lm, mt4_bars as mt


def smoke():
    # Both price extremes on the same candle and a strictly later confirmation.
    t = np.arange(5)*900
    bars = np.rec.fromarrays([t,[1,2,1,1,1],[1,.5,1,1,1],[1,3,1,2,1]],names="t,h,l,v")
    assert js.turns(bars,900).tolist()[:3]==[[255,255],[255,255],[3,1]]
    bars.t[3:] += 900
    assert (js.turns(bars,900)[3:]==255).all()
    days = js.prior({1:.5,4:None,8:1.},np.array([1,2,5,9,16]))
    assert np.isnan(days[[0,2,4]]).all() and days[1]==.5 and days[3]==1.
    rng = np.random.default_rng(173)
    def frame():
        return lm.Frame(*[rng.integers(-1,2,2000) for i in range(4)],
                        rng.random(2000)>.5,rng.random(2000)>.5,None)
    frames = [frame() for i in range(3)]
    for i,mask in enumerate(panel.flags(*frames)):
        items = [lm.Frame(*(a[i] for a in f[:-1]),None) for f in frames]
        assert panel.decode(mask)==lm.signals(*items)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        dest = root/"out"
        first = mt.period_range("202401")[0]
        times = first+np.arange(90)*900
        price = np.arange(len(times))*.01+1
        a = np.rec.fromarrays([times,np.full(len(times),15),price,price+.1,price-.1,
                               price,np.full(len(times),30)],names="t,n,o,h,l,c,v")
        path = root/"data.npy"
        js.save(path,a)
        def mock(inputs,folder,meta):
            cat.write(folder/"actual.json",[])
            cat.write(folder/"policy.json",{"USD":{19722:1.},"JPY":{19722:0.}})
            ids = np.arange(cat.macro_lab.TOTAL)
            columns = []
            for n in cat.macro_lab.AXES.values():
                ids,level = np.divmod(ids,n)
                columns.append(level)
            js.save(folder/"simulated.npy",np.array(columns,dtype="u1").T)
        cat.write(root/"input.json",dict(files={"H_USDJPY_M15":[str(path),cat.digest_file(path)]},meta={}))
        from concurrent.futures import ThreadPoolExecutor
        with patch.object(cat,"catalog_files",mock),patch.object(js,"ProcessPoolExecutor",ThreadPoolExecutor):
            js.generate(root,dest,1)
        panel.build(dest)
        js.seal(dest)
        assert cat.verify(dest)["observations"]==90
        obs = panel.observation(dest,"H","USDJPY",3,0,0)
        assert obs["price"]["M15"]==1 and obs["price"]["H4"] is None
        assert obs["observed"] is None and "future" not in obs
        y = js.load(dest/"H_USDJPY.future.npy")
        assert np.isnan(y[-1]).all() and np.isnan(y[0,0]) and y[0,2]>0
        with path.open("ab") as f:
            f.write(b"changed")
        with (dest/"coverage.csv").open("ab") as f:
            f.write(b"changed")
        try:
            cat.verify(dest)
        except ValueError:
            pass
        else:
            raise AssertionError("changed output accepted")
