from datetime import datetime,timezone
from hashlib import sha256
import os
import json
from unittest.mock import patch
from fxiii.forward import ResearchProvider, observe
from pathlib import Path
import tempfile
import unittest
from fxiii.market_feed import collect,FRAMES
from fxiii.runtime import Runtime
from fxiii.journal import canonical

NOW=datetime(2026,12,24,12,tzinfo=timezone.utc).timestamp()
ACCOUNT=12345

def write(p,s):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s+"\n",encoding="ascii");os.utime(p,(NOW,NOW))
def fixture(root,server="RakutenSecurities-Demo"):
    row=[int(NOW+7200),ACCOUNT,1,server,"USDJPY",3,.001,150,150.001,1,.001,.01,.01,10,0,0,0,0,10000,10000,10000,0,0,260112,"JPY",100000,.001,"JPY"]
    write(root/"state.csv","|".join(map(str,row)))
    write(root/"clock.csv",f"{ACCOUNT}|{int(NOW+7200)}|{int(NOW)}")
    for name,(suffix,sec) in FRAMES.items():
        close=(int(NOW)+7200)//sec*sec
        records=[]
        for i in range(40):
            c=149+i*.01;records.append("|".join(map(str,[close-(40-i)*sec,c,c+.005,c-.005,c,100+i])))
        write(root/("bars_"+suffix+".csv"),"\n".join(records))
def integrated(payload):
    from fxiii.layer_two import HORIZONS
    missing = dict(direction="UNKNOWN",confidence=0)
    macro = payload["layer_one"]
    ids = [payload["layer_three"]["id"]]
    if macro:
        ids.append(macro["id"])
    frames = payload["layer_three"]["facts"]["frames"]
    assessment = dict(regime="unknown",**missing,center=payload["reference_center"],
                      center_reason="fixture",timing="READY" if {"M1","M5","M15"} & frames.keys() else "UNKNOWN",
                      fundamental=dict(direction="BUY",confidence=.6) if payload["macro_features"] else missing,
                      technical=dict(direction="SELL",confidence=.7),
                      macro_weight=.4 if payload["macro_features"] else 0,weight_reason="test",
                      conflict="disagree" if macro else "missing",lag="test",
                      risk_flags=[],counterargument="test",invalidation="test",exit_plan="test",
                      horizons={h:missing for h in HORIZONS})
    return dict(observation_id=payload["observation"]["id"],option_id=None,reason="outlook_uncertain",
                assessment=assessment,evidence_ids=ids,
                comparisons=[dict(option_id=x["option_id"],reason="test") for x in payload["signals"]])


def hashes(root):return {p.name:sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}

class MarketTests(unittest.TestCase):
    def test_currency_panel_forward_and_identity(self):
        from fxiii import currency
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            bridge=root/"bridge"
            fixture(bridge)
            folder=bridge/"monitor_universe_v2"
            active={"USDJPY","AUDUSD","AUDJPY","MXNJPY"}
            head=f"{ACCOUNT}|RakutenSecurities-Demo"
            inventory=[f"universe-v2|{head}|{NOW}"]
            for s in currency.DIRECT:
                inventory.append(f"{s}|{int(s in active)}|0"+"|1"*10)
            write(folder/"inventory.csv","\n".join(inventory))
            for s in active:
                rows=[f"monitor-v1|{head}|{s}|{NOW}|0|100|100.01|{NOW+7200}"]
                for i in range(13):
                    close=100+i*(.02 if s=="AUDJPY" else .01)
                    rows.append(f"H1|{int(NOW)+7200-(13-i)*3600}|100|101|99|{close}|10")
                write(folder/(s+".csv"),"\n".join(rows))
            runtime=Runtime(root)
            result=runtime.cycle(bridge,2.5,clock=lambda:NOW)
            panel=result["currency"]
            self.assertEqual(len(panel["health"]),36)
            self.assertEqual(panel["ready"],4)
            hourly=panel["frames"]["H1"]
            self.assertAlmostEqual(sum(hourly["scores"].values()),0,places=3)
            self.assertNotIn("MXNJPY",hourly["independent"])
            self.assertGreater(hourly["independent"]["USDJPY"],0)
            self.assertEqual(panel["trials"]["total"],3)
            with runtime.journal.connect() as db:
                record=db.execute("SELECT payload FROM decisions WHERE layer='INPUT'").fetchone()[0]
                self.assertIn("excluding_target_bp",record)
                self.assertNotIn("RakutenSecurities",record)
            data={s:dict(bid=101,ask=101.01,quote_at=NOW+3600) for s in active}
            trials=currency.record(root/"currency.sqlite3",data,{"frames":{}},NOW+3600)
            self.assertEqual(trials["settled"],3)
            write(folder/"AUDUSD.csv","monitor-v1|0|wrong|AUDUSD|0|0|1|2|3")
            _,_,_,panel=currency.read(bridge,lambda:NOW)
            self.assertEqual(panel["health"]["AUDUSD"],"unavailable")
            self.assertNotIn("USDJPY",panel["frames"]["H1"]["independent"])
            with self.assertRaises(ValueError):
                currency.inventory([r.split("|") for r in inventory],(ACCOUNT,"RakutenSecurities-Demo"),NOW+151)

    def test_closed_m5_paired_signals_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            write(root/"bars_M5.csv", "\n".join(
                f"{int(NOW)+7200-(40-i)*300}|{100+i}|{101+i}|{99+i}|{100+i}|5" for i in range(40)))
            rt = Runtime(root/"research")
            row = rt.cycle(root, 2.5, clock=lambda: NOW)
            self.assertEqual(row["forecast_counts"], {"admitted":1})
            with rt.ledger.db() as db:
                paths = db.execute("SELECT side FROM mesh_events WHERE horizon=900").fetchall()
            self.assertCountEqual([r["side"] for r in paths], ["BUY","SELL"])
            write(root/"clock.csv", f"{ACCOUNT}|{int(NOW+7261)}|{int(NOW+61)}")
            for path in root.glob("*.csv"):
                os.utime(path, (NOW+61, NOW+61))
            row = rt.cycle(root, 2.5, clock=lambda: NOW+61)
            self.assertEqual(row["forecast_counts"], {"already_recorded":1})

    def test_forward_consent_latch_and_mock_call(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, OPENAI_API_KEY="synthetic"):
            root = Path(d)
            fixture(root / "bridge")
            rt = Runtime(root)
            (root / "budget.local.json").write_text('{"monthly_jpy":100}')
            policy = dict(max_calls_per_day=10, input_jpy_per_million=100, output_jpy_per_million=300,
                          max_input_tokens=32000, max_output_tokens=1000)
            (root / "forward.local.json").write_text(json.dumps(dict(model="mock", interval_seconds=900, budget=policy)))
            provider = ResearchProvider(root, rt)
            self.assertFalse(provider.ready(NOW))
            with rt.journal.connect() as db:
                db.execute("UPDATE control SET value='0' WHERE name='emergency'")
            with self.assertRaises(FileNotFoundError):
                provider.ready(NOW)
            approval = dict(external_communication_approved=True, destination="https://api.openai.com/v1/responses",
                            scope="Fxiii research L1 outlook and L2 contextual selection",
                            data=["market observations","derived evidence","strategy options","validation metrics"])
            (root / "communication-consent.local.json").write_text(json.dumps(approval))
            def mock(body, key):
                payload = json.loads(body["input"][1]["content"])
                self.assertIsNone(payload["layer_one"])
                self.assertEqual(body["text"]["format"]["name"],"contextual_selection")
                reply = integrated(payload)
                return dict(status="completed", usage=dict(input_tokens=100,output_tokens=40),
                            output=[dict(type="message",content=[dict(type="output_text",text=json.dumps(reply))])])
            provider.transport = mock
            provider.clock = lambda: NOW
            with patch("fxiii.forward.time.time", return_value=NOW):
                with patch.object(rt, "cycle", side_effect=lambda *args, **kw: Runtime.cycle(rt,*args,clock=lambda:NOW,**kw)):
                    row = observe(rt, provider, root / "bridge", 2.5)
            self.assertEqual(row["selection_reasons"], {"outlook_uncertain":1})
            self.assertFalse(provider.ready(NOW+1))
            self.assertFalse(row["execution"])
    def test_read_only_sanitized_demo_source(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"bridge";fixture(root);before=hashes(root)
            feed=collect(root,clock=lambda:NOW)
            self.assertEqual(list(feed["observations"]),["USDJPY"],feed["symbols"])
            self.assertTrue(feed["observations"]["USDJPY"]["frames"]["H1"]["bars"])
            self.assertNotIn("RakutenSecurities-Demo",canonical(feed))
            self.assertNotIn('"account":',canonical(feed))
            self.assertEqual(before,hashes(root))
            write(root/"bars_H1.csv", "bad|private")
            status = collect(root, clock=lambda: NOW)["symbols"]["USDJPY"]
            self.assertEqual(status["frame_errors"]["H1"], "bar_schema")
            fixture(root,server="real")
            self.assertEqual(collect(root,clock=lambda:NOW)["observations"],{})
            fixture(root)
            write(root/"clock.csv",f"{ACCOUNT}|{int(NOW+7200)}|{int(NOW+1000)}")
            self.assertEqual(collect(root,clock=lambda:NOW)["observations"],{})
    def test_runtime_no_paid_ai_no_order(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"bridge";fixture(root);before=hashes(root)
            rt=Runtime(Path(d)/"research")
            a=rt.cycle(root,2.5,clock=lambda:NOW)
            self.assertEqual(a["registered_anchor_count"],28)
            self.assertEqual(a["quotes_recorded"],1)
            self.assertEqual(a["forecast_counts"], {"hold":1})
            with rt.ledger.db() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM forecast_observations").fetchone()[0], 1)
            self.assertEqual(sum(a["research_evaluations"].values()),14,a)
            self.assertEqual(a["selection_count"],0)
            self.assertFalse(a["execution"])
            self.assertEqual(rt.journal.view()["latest_l2"]["payload"]["reason"],"emergency_stop")
            idle=Runtime(Path(d)/"synthetic_idle")
            with idle.journal.connect() as db:
                db.execute("UPDATE control SET value='0' WHERE name='emergency'")
            idle.cycle(root,2.5,clock=lambda:NOW)
            self.assertEqual(idle.journal.view()["latest_l2"]["payload"]["reason"],"layer2_ai_disabled")
            self.assertFalse(idle.journal.view()["latest_l2"]["payload"]["dispatch"])
            self.assertEqual(idle.journal.view()["usage"],[])
            self.assertEqual(before,hashes(root))
            self.assertEqual(rt.cycle(root,2.5,clock=lambda:NOW)["quotes_recorded"],0)
            rt.cycle(Path(d)/"does-not-exist",2.5,clock=lambda:NOW)
            self.assertEqual(rt.journal.view()["latest_l2"]["payload"]["reason"],"market_observation_unavailable")
            self.assertIsNone(rt.journal.view()["latest_l2_review"])
