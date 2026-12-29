import io
import sqlite3
import struct
import tempfile
import unittest
import zipfile
from contextlib import closing
from datetime import datetime,timezone
from pathlib import Path
from fxiii import history as h


def sample(kind,body):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,"w") as z:
        z.writestr(f"DAT_ASCII_USDJPY_{kind}_202506.csv",body)
    return stream.getvalue()


class HistoryTests(unittest.TestCase):
    def test_fixed_est_disorder_and_partial(self):
        raw=sample("T","20250602 010001000,150,150.1,0\n20250602 010000000,151,151.1,0\n20250602 010001000,152,152.1,0\n")
        ticks=list(h.records(raw,"USDJPY","T","202506"))
        self.assertEqual(ticks[0][0],datetime(2025,6,2,6,tzinfo=timezone.utc).timestamp()*1000)
        self.assertEqual([x[1] for x in ticks],[151,150,152])
        self.assertEqual(next(h.candles(ticks,1))["v"],3)
        with tempfile.TemporaryDirectory() as d,closing(sqlite3.connect(":memory:")) as db:
            db.executescript(h.SCHEMA)
            root=Path(d)
            self.assertEqual(h.ingest(db,root,"USDJPY","T","202506",raw,1800000000),"partial")
            self.assertEqual(db.execute("SELECT reversed,duplicate FROM quality").fetchone(),(1,1))
            with self.assertRaises(ValueError):
                h.load(db,root,"USDJPY","T","202506")
            self.assertEqual(list(h.load(db,root,"USDJPY","T","202506",True)),ticks)
            (root/(h.digest(raw)+".zip")).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                h.load(db,root,"USDJPY","T","202506",True)

    def test_m1_conflicts_and_invalid(self):
        row="20250602 010000;150;152;148;151;0\n"
        raw=sample("M1",row+row+row.replace("010000","010100"))
        candles=list(h.candles(h.records(raw,"USDJPY","M1","202506"),1))
        self.assertEqual(len(candles),1)
        self.assertIsNone(candles[0]["v"])
        for bad in ("20250602 010000000,150,149,0","20250602 010000000,150,nan,0",
                    "20250602 010010000,150,151,0\n20250602 010000000,150,151,0"):
            with self.assertRaises(ValueError):
                list(h.records(sample("T",bad),"USDJPY","T","202506"))

    def test_broker_keeps_closed_and_marks_revision(self):
        with tempfile.TemporaryDirectory() as d,closing(sqlite3.connect(":memory:")) as db:
            db.executescript(h.SCHEMA)
            root=Path(d)
            path=root/"USDJPY15.hst"
            head=bytearray(148)
            struct.pack_into("<I",head,0,401)
            struct.pack_into("<12sI",head,68,b"USDJPY",15)
            for v in (1,1,2):
                raw=head+b"".join(h.HST.pack(900*i,150,152,149,150,v,0,0) for i in (1,2))
                path.write_bytes(raw)
                h.import_hst(db,root,path,"USDJPY",15,10000)
                self.assertEqual(path.read_bytes(),raw)
            self.assertEqual(db.execute("SELECT t,v,conflict FROM broker").fetchall(),[(900,1,1)])
            self.assertEqual(db.execute("SELECT count(*) FROM snapshots").fetchone()[0],2)

    def test_replay_and_scope(self):
        self.assertEqual(len(h.PAIRS),29)
        self.assertNotIn("MXNJPY",h.PAIRS)
        ticks=[(i*1000,150,150.01) for i in range(100,301)]
        result=h.replay(ticks,100,180,"BUY",.01)
        self.assertFalse(result["execution"])
        self.assertIsNone(result["total_net"])
        self.assertEqual(result["outcome"]["immediate"]["at"],101)
        with self.assertRaises(ValueError):
            h.replay(ticks[-5:],100,180,"BUY",.01)
