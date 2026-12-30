from collections import defaultdict, deque
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from fxiii import coverage as c, dynamic_l2 as d, switching as sw, codex_research as book

A=dict(signal="trend",policy="strength",mode="fixed",frames="control",
       stop=1,delay=1,target=5,end=20,session=-1,regime="all")
B=dict(A,signal="fast",policy="contrarian",mode="adaptive",stop=2,delay=6,end=50)
GRID=d.fast_price.GRID
FIRST=c.index(GRID,A)
SECOND=c.index(GRID,B)


def hour(period,j=0):
    return int(datetime.strptime(period,"%Y%m").replace(tzinfo=timezone.utc).timestamp())+3600*j


def frame(at,up=True,trend=True):
    f=dict(price=100.,fx=1.,slow=12. if trend else 5.,fast=4.,relative=1.,learned=0,
           atr=.04,stop=8.,regime="trend" if trend else "range",
           mt4=dict.fromkeys(d.mt.SECONDS,1))
    close=100.25 if up else 99.75
    rows=[((at+i*60)*1000,100.,max(close,100.),min(close,100.),close) for i in range(60)]
    return at,{"USDJPY":f},{"USDJPY":rows}


def replay():
    return sw.Replay({FIRST:A,SECOND:B},FIRST,43)


def trained():
    engine=replay()
    for day in range(24):
        trend=day%2==0
        engine.step(*frame(hour("202201",24*day),trend,trend),"202201",False)
    return engine


class DynamicTests(TestCase):
    def test_switch_across_months_and_balance(self):
        run=trained()
        r=run.step(*frame(hour("202202")),"202202",True)
        s=run.step(*frame(hour("202203"),False,False),"202203",True)
        self.assertEqual(r["selection"]["ensemble"],FIRST)
        self.assertEqual(s["selection"]["ensemble"],SECOND)
        self.assertEqual(r["accounts"]["ensemble"]["legs"][0]["book"],"follow")
        self.assertEqual(s["accounts"]["ensemble"]["legs"][0]["book"],"fade")
        result=run.report()
        primary=result["accounts"]["ensemble"]
        self.assertEqual(primary["switches"],1)
        self.assertEqual(s["action"],"switch")
        self.assertEqual(s["previous"],FIRST)
        self.assertGreater(result["contrasts"]["switch"]["delta"],0)
        self.assertLess(s["hold"]["net"],0)
        self.assertEqual(result["examples"]["switch_helped"][0]["chosen"],SECOND)
        self.assertEqual(primary["counts"]["filled"],2)
        self.assertGreater(primary["modeled_jpy"],primary["stress3_jpy"])
        self.assertAlmostEqual(s["accounts"]["ensemble"]["equity"],
            r["accounts"]["ensemble"]["equity"]+s["accounts"]["ensemble"]["net"])
        self.assertEqual(result["accounts"]["pass"]["modeled_jpy"],0)
        self.assertEqual(len(result["fixed_accounts"]),2)
        self.assertEqual(result["diagnostics"]["training_hours"],24)
        self.assertFalse(result["execution"] or result["dispatch"])

    def test_future_invariance_and_gaps(self):
        at=hour("202202")
        r=trained().step(*frame(at),"202202",True)
        s=trained().step(*frame(at,False),"202202",True)
        run=trained()
        t=run.step(at,frame(at)[1],{},"202202",True)
        self.assertEqual(r["scores"],s["scores"])
        self.assertEqual(r["selection"],s["selection"])
        self.assertEqual(r["selection"],t["selection"])
        self.assertLess(s["accounts"]["ensemble"]["net"],0)
        self.assertEqual(t["reason"],"missing_path")
        self.assertFalse(run.report()["advantage"])
        with self.assertRaises(ValueError):
            run.step(*frame(at),"202202",True)
        with self.assertRaises(ValueError):
            run.step(*frame(at+3600),"202202",False)

    def test_rejection_and_expiry(self):
        r=replay().step(*frame(hour("202201")),"202201",True)
        self.assertEqual(r["reason"],"insufficient_or_missing")
        self.assertIsNotNone(r["post_best_id"])
        self.assertIsNone(r["selection"]["ensemble"])
        run=trained()
        late=run.step(*frame(hour("202212")),"202212",True)
        self.assertEqual(late["reason"],"insufficient_or_missing")
        run=trained()
        run.accounts["ensemble"].equity=900000
        stopped=run.step(*frame(hour("202202")),"202202",True)
        self.assertEqual(stopped["reason"],"allocation_refused")
        self.assertFalse(stopped["accounts"]["ensemble"]["legs"])

    def test_unselected_shadow_can_become_preferred(self):
        run=replay()
        for j in range(12):
            row=run.step(*frame(hour("202201",24*j),False),"202201",True)
            self.assertIsNone(row["selection"]["ensemble"])
        row=run.step(*frame(hour("202201",24*12),False),"202201",True)
        self.assertEqual(row["selection"]["ensemble"],SECOND)
        self.assertEqual(run.report()["diagnostics"]["passed_with_positive_shadow"],12)
        self.assertGreater(row["scores"][SECOND]["learned"],0)

    def test_no_volume_is_not_a_positive_signal(self):
        run=sw.Replay({FIRST:dict(A,volume_tf="H1",volume_filter="above_median"),
                       SECOND:dict(B,volume_tf="H1",volume_filter="control")},FIRST,43)
        for j,ratio in enumerate((None,.8,1.4)):
            at,fs,rows=frame(hour("202201",j))
            if ratio is not None:
                fs["USDJPY"]["tick_ratios"]={"H1":ratio}
            r=run.step(at,fs,rows,"202201",True)
            self.assertEqual(len(r["scores"]),j)
            if not j:
                self.assertEqual(r["reason"],"no_candidate")
                self.assertFalse(r["accounts"]["fixed"]["legs"])

    def test_history_survives_month_boundary_without_current_label(self):
        past=defaultdict(lambda:deque(maxlen=72))
        for month in ("202201","202202"):
            frames=[frame(hour(month,i)) for i in range(12)]
            for j,(_,fs,_) in enumerate(c.chronological(frames,past)):
                seq=fs["USDJPY"]["scores"][1,"all"]["follow"]
                self.assertEqual(len(seq),j+(12 if month=="202202" else 0))
                self.assertEqual(fs["USDJPY"]["learned"],int(month=="202202"))

    def test_same_decision_different_opportunity_costs(self):
        outcomes=[]
        for up in (True,False,None):
            engine=replay()
            engine.step(*frame(hour("202201")),"202201",False)
            at,fs,rows=frame(hour("202201",24),up)
            r=engine.step(at,fs,rows if up is not None else {},"202201",True)
            self.assertEqual(r["selection"]["challenger"],FIRST)
            self.assertEqual(r["probe"],SECOND)
            self.assertIsNone(r["selection"]["ensemble"])
            self.assertEqual(r["accounts"]["ensemble"]["net"],0.)
            audit=engine.report()["opportunity"]
            outcomes.append(audit["passes"]["insufficient_or_missing"])
            self.assertEqual(sum(audit["probes"]["sparse"][k] for k in ("comparable","unresolved")),1)
        self.assertEqual(outcomes[0]["robust_missed"],1)
        self.assertGreater(outcomes[0]["missed_jpy"],0.)
        self.assertEqual(outcomes[1]["avoided"],1)
        self.assertGreater(outcomes[1]["avoided_jpy"],0.)
        self.assertEqual(outcomes[2]["missing"],1)
        self.assertEqual(outcomes[2]["unresolved"],1)
        self.assertEqual(outcomes[2]["comparable"],0)

    def test_unscored_probe_and_drawdown_refusal(self):
        run=replay()
        row=run.step(*frame(hour("202201")),"202201",True)
        self.assertIsNotNone(row["probe"])
        self.assertIsNone(row["selection"]["challenger"])
        run.accounts["ensemble"].equity=900000
        after=run.step(*frame(hour("202201",24)),"202201",True)
        self.assertTrue(after["accounts"]["challenger"]["legs"])
        self.assertFalse(after["alternatives"][FIRST]["allocated"])
        data=run.report()["opportunity"]["passes"]["insufficient_or_missing"]
        self.assertEqual(data["refused"],1)
        self.assertEqual(data["no_challenger"],1)
        self.assertEqual(data["comparable"],0)

    def test_sparse_pre_entry_and_currency_concentration(self):
        engine=trained()
        at,fs,rows=frame(hour("202202"))
        rows["USDJPY"]=rows["USDJPY"][1:]
        r=engine.step(at,fs,rows,"202202",True)
        self.assertEqual(r["reason"],"settled")
        self.assertGreater(r["accounts"]["ensemble"]["net"],0.)
        summary=engine.report()["opportunity"]["observed_only"]
        self.assertEqual(summary["days"],1)
        self.assertEqual(summary["without_best_day"],0.)
        self.assertEqual(summary["without_currency"],{"JPY":0.,"USD":0.})

    def test_better_alternative_during_trade_and_unresolved_path(self):
        engine=trained()
        at=hour("202202")
        row=engine.step(*frame(at,False),"202202",True)
        self.assertEqual(row["selection"]["ensemble"],FIRST)
        self.assertGreater(row["alternatives"][SECOND]["stress"],0)
        stats=engine.report()["opportunity"]
        self.assertFalse(stats["passes"])
        second=stats["candidates"][SECOND]
        self.assertEqual(second["instead_both_better"],1)
        self.assertAlmostEqual(second["instead_delta"],
            row["alternatives"][SECOND]["net"]-row["accounts"]["ensemble"]["net"])
        self.assertEqual(second["pass_comparable"],0)
        self.assertEqual(stats["candidates"][FIRST]["settled"],1)
        run=trained()
        run.step(at,frame(at)[1],{},"202202",True)
        unresolved=run.report()["opportunity"]["candidates"][SECOND]
        self.assertEqual(unresolved["missing"],1)
        self.assertEqual(unresolved["instead_comparable"],0)

    def test_seal_replay_and_codex(self):
        def plan(label):
            return dict(kind="mt4",source=dict(dataset="example",period=label),
                        axes=json.loads(d.encode(list(GRID.items()))),
                        limits=c.t.cap.LIMITS,cost=2.,execution=False)
        def frames(key,label,*unused):
            return [frame(d.mt.utc_time(hour(label,j))) for j in range(24)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(c,"load_plan",side_effect=plan), \
                patch.object(d.mt,"guard_window"),patch.object(d.mt,"month_frames",side_effect=frames) as reader:
            root=Path(tmp)
            fields=dict.fromkeys(book.FIELDS["hypothesis"],"fixture")
            fields.update(train="2022-01-01/2022-02-01",validation="2022-02-01/2022-04-01")
            h=book.append(root/"codex","hypothesis",fields)
            spec=dict(plans={k:k for k in ("202201","202202","202203")},validation="202202",
                      ids=[FIRST,SECOND],fixed=FIRST,seed=8,hypothesis=h)
            for changes in (dict(hypothesis="bad"),dict(validation="202203"),
                            dict(ids=[FIRST,FIRST]),dict(plans={"202201":"202201","202203":"202203"}),
                            dict(sample=513),dict(execution=True)):
                with self.assertRaises(ValueError):
                    d.seal_legacy(dict(spec,**changes),root)
            panel=d.check(dict(spec,horizons=True),book.notebook(root/"codex"))
            self.assertTrue(set(spec["ids"])<=set(panel))
            self.assertTrue({(1.5,20),(3,30),(5,50)}<={(x["target"],x["end"]) for x in panel.values()})
            with self.assertRaises(ValueError):
                d.check(dict(spec,horizons="yes"),book.notebook(root/"codex"))
            key=d.seal_legacy(spec,root)
            self.assertEqual(key,d.seal_legacy(spec,root))
            self.assertNotEqual(key,d.seal_legacy(dict(spec,sample=4),root))
            reader.assert_not_called()
            folder=d.run(key,root)
            self.assertEqual(reader.call_count,3)
            packet=book.packet(root/"codex",dynamic=folder)
            result=packet["dynamic"]["summary"]
            # Repeated hourly observations on only three days are too
            # concentrated to authorize a primary selection.
            self.assertEqual([r["id"] for r in packet["dynamic"]["overlooked"]],[FIRST])
            self.assertEqual(result["opportunity"]["candidates"][str(FIRST)]["pass_both_better"],48)
            self.assertIn("unselected_positive_fixed_control",packet["dynamic"]["challenges"])
            self.assertEqual(result["diagnostics"]["validation_hours"],48)
            self.assertEqual(result["hypothesis"],h)
            with gzip.open(folder/"decisions.jsonl.gz","rt") as f:
                rows=[json.loads(line) for line in f]
            self.assertEqual(len(rows),48)
            self.assertEqual(rows[0]["period"],"202202")
            with self.assertRaises(FileExistsError):
                d.run(key,root)
            (folder/"decisions.jsonl.gz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                book.packet(root/"codex",dynamic=folder)
            (folder.parent/"plan.json").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                d.run(key,root)
