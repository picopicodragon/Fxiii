from contextlib import closing
from itertools import combinations,product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fxiii import batches as b, coverage as c


class BatchTests(TestCase):
    grid=dict(signal=["a","b","c"],stop=[1,2,3],frames=["aligned","control"],extra=[0,1])

    def test_cover(self):
        g=self.grid
        prior=[]
        for order in (1,2,3,0):
            info=b.schedule(g,order,5)
            ids=sum((b.page(g,order,i,5) for i in range(1,info["batches"]+1)),[])
            self.assertEqual(len(set(ids)),info["configurations"])
            if order:
                self.assertEqual(ids[:len(prior)],prior)
                prior=ids
                for axes in combinations(g,order):
                    observed={tuple(c.config(g,i)[k] for k in axes) for i in ids}
                    self.assertEqual(observed,set(product(*(g[k] for k in axes))))
            else:
                self.assertEqual(ids,list(range(c.size(g))))
        for number in (0,99):
            with self.assertRaises(ValueError):
                b.page(g,3,number)
        with self.assertRaises(ValueError):
            b.schedule(g,3,10001)
        with self.assertRaises(ValueError):
            b.schedule(g,4,5,["signal"]*4)

    def test_focus(self):
        grid=dict(self.grid,other=[1,2,3])
        ids=b.page(grid,4,1,100,list(self.grid))
        self.assertEqual(len(set(ids)),c.size(self.grid))
        self.assertTrue(all(c.config(grid,i)["other"]==1 for i in ids))

    def test_ledger(self):
        with TemporaryDirectory() as folder,patch.object(c,"HOME",Path(folder)):
            name=c.freeze("m1",{},self.grid)
            ids=b.page(self.grid,3,1,3)
            with closing(c.ledger(c.HOME/(name+".sqlite3"))) as db:
                with db:
                    db.executemany("INSERT INTO results VALUES(?,?,?)",
                        zip(ids,["filled","missing","pass"],["{}"]*3))
                result=b.audit(db,self.grid,3,3)
                self.assertEqual(result["next_batch"],2)
                self.assertEqual(result["projections"]["signal"],dict(total=3,attempted=3,evaluated=2,filled=1,first_untried=None))
                self.assertEqual(b.audit(db,self.grid,0,3)["next_batch"],1)
            self.assertEqual(b.execute(name,ids,1)["reused"],3)

    def test_offline_batch(self):
        with TemporaryDirectory() as folder,patch.object(c,"HOME",Path(folder)):
            bars=[[i*60000,150.,150.02,149.99,150.01] for i in range(60)]
            grid=c.mesh_grid()
            name=c.freeze("mesh",dict(events=[],start=3600,bars=[{"USDJPY":bars},{}]),grid)
            ids=b.page(grid,3,1,4)
            result=b.execute(name,ids,1)
            self.assertEqual(result["counts"],{"no_matching_evidence":4})
            self.assertEqual(b.execute(name,ids,1)["reused"],4)
