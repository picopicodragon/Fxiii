"""Small standard-library contract checks run on both hosted systems."""
import unittest
from fxiii import joint_catalog as book, macro_replay, fundamentals as fund


class Joint(unittest.TestCase):
    def test_coordinate_bounds(self):
        c = book.catalog()
        self.assertEqual(c["macro_size"],350000)
        mesh,levels = book.coordinates(c["mesh_size"]-1,349999)
        self.assertEqual(mesh,{k:v[-1] for k,v in c["mesh_axes"].items()})
        self.assertEqual(set(levels.values()),{1})
        for i,j in ((0,-1),(0,350000),(True,0),(-1,1),(c["mesh_size"],0)):
            with self.assertRaises(ValueError):
                book.coordinates(i,j)

    def test_real_only_and_asof(self):
        record = dict(id="macro:"+"0"*64,as_of=99,at=100,valid_until=200,origin=0,version=1,
                      legs={"USD":fund.leg(direction=1,confidence=.8),
                            "JPY":fund.leg(direction=0,confidence=1)},model_id=1,prompt=1)
        timeline = macro_replay.Timeline([record])
        self.assertIsNone(book.actual(timeline,"USDJPY",99))
        self.assertIsNone(book.actual(timeline,"USDJPY",200))
        self.assertTrue(book.actual(timeline,"USDJPY",100)["known"])
        record["legs"]["JPY"] = fund.leg()
        self.assertFalse(book.actual(timeline,"USDJPY",100)["known"])
        record["origin"] = fund.SIMULATED
        with self.assertRaises(ValueError):
            book.actual(timeline,"USDJPY",110)

    def test_bis_and_missing(self):
        line = "a,b,c,D: Daily,JP: Japan,1970-01-01,-0.1,368: Percent,0: Units,,,,,,,A: Normal"
        missing = line.replace("01-01","01-02").replace("-0.1,","NaN,").replace("A: Normal","M: Missing")
        self.assertEqual(book.rates([line,missing])["JPY"],{0:-.1,1:None})
        with self.assertRaises(ValueError):
            book.rates([line,line])
        self.assertIsNone(book.phi(0,0,2,1))
        self.assertEqual(book.phi(1,0,0,1),1)
        self.assertEqual(book.phi(0,1,1,0),-1)
