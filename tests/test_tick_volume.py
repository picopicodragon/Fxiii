import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from contextlib import closing
from pathlib import Path

from test_market_runtime import fixture, NOW, ACCOUNT, write
from fxiii import currency, tick_volume
from fxiii.runtime import Runtime


class VolumeTests(unittest.TestCase):
    def test_selection_timeout_does_not_resubmit(self):
        from fxiii.ai_openai import https_response
        for operation,seconds in (("outlook",25),("contextual_selection",55),("independent_selection",25)):
            with patch("fxiii.ai_openai.http.client.HTTPSConnection") as connect:
                client=connect.return_value
                client.getresponse.side_effect=TimeoutError
                with self.assertRaises(TimeoutError):
                    https_response({"text":{"format":{"name":operation}}},"synthetic")
                connect.assert_called_once_with("api.openai.com",timeout=seconds)
                client.request.assert_called_once()
                client.close.assert_called_once()

    def test_expanded_cycle_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            bridge=root/"bridge"
            fixture(bridge)
            folder=bridge/"monitor_universe_v2"
            head=f"{ACCOUNT}|RakutenSecurities-Demo"
            active={"EURUSD","EURJPY","USDJPY","GBPUSD","GBPJPY","EURGBP"}
            write(folder/"inventory.csv","\n".join([f"universe-v2|{head}|{NOW}"]+
                  [f"{s}|{int(s in active)}|0"+"|1"*10 for s in currency.DIRECT]))
            for s in active:
                rows=[f"monitor-v1|{head}|{s}|{NOW}|0|1.1|1.1001|{NOW+7200}"]
                for f,sec in (("M5",300),("M15",900),("H1",3600)):
                    for i in range(32):
                        c=1.05+i*.001
                        rows.append(f"{f}|{int(NOW)+7200-(32-i)*sec}|{c}|{c+.0001}|{c-.0001}|{c}|{300 if i==31 else 100}")
                write(folder/(s+".csv"),"\n".join(rows))
            runtime=Runtime(root)
            self.assertEqual(runtime.sample_quotes(bridge,lambda:NOW+6),0)
            self.assertEqual(runtime.sample_quotes(bridge,lambda:NOW),len(active))
            self.assertEqual(runtime.sample_quotes(bridge,lambda:NOW+1),0)
            row=runtime.cycle(bridge,2.5,clock=lambda:NOW)
            self.assertFalse(row["execution"])
            self.assertEqual(row["registered_anchor_count"],74)
            self.assertNotIn("candidate_evidence_unavailable",str(row))
            self.assertEqual(set(row["tick_volume"]["eligible"]),active)
            self.assertEqual(row["tick_volume"]["activity"]["EURUSD"],3)
            with runtime.ledger.db() as db:
                count=db.execute("SELECT count(*) FROM mv_candidates WHERE cohort='forward' AND config LIKE '%source/derived/relative_volume/%'").fetchone()[0]
                self.assertEqual(count,32)
                raw=db.execute("SELECT input FROM derived_evaluations WHERE symbol='EURUSD'").fetchone()[0]
                self.assertTrue(db.execute("SELECT 1 FROM mesh_events WHERE symbol='EURUSD'").fetchone())
            evidence=runtime.ledger.derived_input(raw)
            self.assertEqual(evidence["symbol"],"EURUSD")
            self.assertIn("M15",evidence["relative_features"])
            path=root/"tick-volume.sqlite3"
            _,_,q,_=currency.read(bridge,lambda:NOW)
            series,_,stats=tick_volume.refresh(path,q,dict(at=NOW,offset=7200))
            self.assertEqual(series["EURUSD"]["M30"]["bars"][-1]["v"],400)
            self.assertEqual(stats["trials"],row["tick_volume"]["trials"])
            q["EURUSD"]["history"]["M15"][-1]["v"]=301
            series,_,_=tick_volume.refresh(path,q,dict(at=NOW,offset=7200))
            self.assertNotIn("M15",series["EURUSD"])
            q["EURUSD"].update(bid=1.101,ask=1.1011,quote_at=NOW+3600)
            tick_volume.refresh(path,q,dict(at=NOW+3600,offset=7200))
            with closing(sqlite3.connect(path)) as db:
                net,stress=db.execute("SELECT net,stress FROM trials WHERE symbol='EURUSD' AND frame='M15' AND book='PRICE_MOMENTUM'").fetchone()
                self.assertAlmostEqual(net,10000*(1.101/1.1001-1))
                self.assertLess(stress,net)

    def test_seasonality_uses_prior_weeks_only(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory=sqlite3.Row
            db.executescript(tick_volume.SCHEMA)
            bars=[dict(t=int(NOW)+7200-(9-i)*900,o=1,h=1,l=1,c=1,v=10+i) for i in range(9)]
            for week in (1,2,3,0):
                r=tick_volume.history(db,"EURUSD","M15",7200,
                    [dict(b,t=b["t"]-week*604800) for b in bars],NOW)
            v=tick_volume.activity(db,"EURUSD","M15",r,NOW)
            self.assertTrue(v["seasonal"])
            self.assertEqual(v["level"],1)
            self.assertIsNone(tick_volume.peer_activity({"EURUSD":v},"EURUSD"))
