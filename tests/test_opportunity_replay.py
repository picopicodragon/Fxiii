"""Offline discovery regressions. All bars, inputs and hypotheses are synthetic."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from fxiii import opportunity_replay as lab, dynamic_l2 as d, codex_research as book
from test_dynamic_l2 import FIRST, SECOND, A, B, GRID, frame, hour


def plan(label):
    return dict(kind="mt4",source=dict(dataset="fixture",period=label),
                axes=json.loads(d.encode(list(GRID.items()))),
                limits=d.c.t.cap.LIMITS,cost=2.,execution=False)


def frames(key,label,*unused):
    return [frame(hour(label,48+i)) for i in range(8)]


class DiscoveryTests(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home=Path(temp.name)
        for owner,name,fn in ((d.c,"load_plan",plan),(d.mt,"guard_window",lambda *args:None),
                              (d.mt,"month_frames",frames)):
            stub=patch.object(owner,name,side_effect=fn)
            stub.start()
            self.addCleanup(stub.stop)
        fields=dict.fromkeys(book.FIELDS["hypothesis"],"fixture")
        fields.update(train="2022-01-01/2022-03-01",validation="2022-03-01/2022-04-01")
        note=book.append(self.home/"codex","hypothesis",fields)
        self.spec=dict(plans={m:m for m in ("202201","202202","202203")},validation="202203",
                       ids=[FIRST,SECOND],fixed=FIRST,seed=41,hypothesis=note,
                       meta=dict(minimum=5,tune="202202"),exits=["ATR_BRACKET","TP-00"])

    def run_stage(self,stage="all",**kw):
        key=d.seal(dict(self.spec,**kw),self.home)
        return d.run(key,self.home,stage=stage)

    def test_default_research_all_sides_and_independent_account(self):
        result=self.run_stage("select")
        report=book.dynamic_review(result)
        self.assertIsNone(report["account"])
        self.assertEqual(report["summary"]["version"],"dynamic-4")
        phase=report["summary"]["phases"]["validation"]
        self.assertEqual(phase["counts"]["closed"],8*2*2*2)
        self.assertEqual(phase["methods"]["context"]["closed"],8)
        self.assertEqual(phase["selection"]["selected"]["closed"],8)
        self.assertEqual(phase["selection"]["alternative"]["closed"],56)
        self.assertEqual(phase["vs_bracket"]["TP-00"]["n"],32)
        before=d.digest_file(result/"summary.json")
        self.run_stage("account")
        reviewed=book.dynamic_review(result)
        self.assertTrue(reviewed["account"]["validation"]["eligible_for_comparison"])
        self.assertEqual(before,d.digest_file(result/"summary.json"))
        self.assertEqual(reviewed["summary"]["total_net"],None)
        with patch.object(d.mt,"month_frames",side_effect=AssertionError):
            self.run_stage()
        self.assertEqual(d.digest_file(result/"summary.json"),before)

    def test_excluded_and_passed_survive_without_conversion_or_capital(self):
        forced=d.c.index(GRID,dict(A,session=2))
        def without_fx(*args):
            out=frames(*args)
            for _,fs,_ in out:
                fs["USDJPY"]["fx"]=None
            return out
        with patch.object(d.mt,"month_frames",side_effect=without_fx):
            result=self.run_stage(ids=[FIRST,forced],meta=dict(minimum=20,tune="202202"))
        data=book.dynamic_review(result)
        v=data["summary"]["phases"]["validation"]
        self.assertEqual(v["counts"]["hypotheses"],64)
        self.assertEqual(v["counts"]["closed"],64)
        self.assertGreater(v["selection"]["outside"]["closed"],0)
        self.assertGreater(v["selection"]["pass"]["wins"],0)
        self.assertGreater(v["selection"]["pass"]["losses"],0)
        self.assertTrue(data["discovery"]["outside"])
        self.assertFalse(data["account"]["validation"]["eligible_for_comparison"])

    def test_aliases_share_paths_without_merging_labels(self):
        alias=d.c.index(GRID,dict(A,end=30))
        duplicate=d.c.index(GRID,dict(A,signal="fast"))
        result=self.run_stage(ids=[FIRST,alias,duplicate])
        r=book.dynamic_review(result)["summary"]
        counts=r["scan"]["validation"]["counts"]
        self.assertEqual(counts["panel_paths"],64)
        self.assertEqual(counts["unique_paths"],32)
        self.assertEqual(counts["closed"],32)
        validation=r["phases"]["validation"]
        self.assertEqual(validation["counts"]["closed"],64)
        self.assertEqual(sum(v["closed"] for v in validation["distinct"].values()),32)
        self.assertEqual(validation["positive_capture"],.5)
        self.assertEqual(validation["missed_positive_paths"],8)

    def test_unavailable_exit_is_not_a_loss(self):
        result=self.run_stage(exits=["ATR_BRACKET","AI_REVERSE"])
        summary=book.dynamic_review(result)["summary"]
        scan=summary["scan"]["validation"]["counts"]
        self.assertEqual(scan["missing_evidence"],32)
        self.assertEqual(scan["closed"],32)
        missing=summary["phases"]["validation"]["by_exit"]["AI_REVERSE"]
        self.assertNotIn("mean",missing)

    def test_future_labels_cannot_change_any_validation_choices(self):
        first=self.run_stage("select")
        def changed(key,label,*rest):
            if label=="202203":
                return [frame(hour(label,48+i),up=False) for i in range(8)]
            return frames(key,label,*rest)
        with patch.object(d.mt,"month_frames",side_effect=changed):
            other=self.run_stage("select",seed=42)
        def choices(result):
            return [r["choices"] for r in lab.records(result/"decisions.jsonl.gz")]
        self.assertEqual(choices(first),choices(other))
        def net(result):
            return book.dynamic_review(result)["summary"]["phases"]["validation"]["methods"]["context"]["net_bp"]
        self.assertGreater(net(first),net(other))

    def test_concurrent_positions_missing_labels_and_boundary(self):
        def sparse(key,label,*rest):
            out=frames(key,label,*rest)
            for at,fs,rows in out:
                rows["USDJPY"]=[((at+j*60)*1000,100.,100.,100.,100.) for j in range(60)]
            # No further frames required after the gap. All paths get an explicit outcome.
            out[-1][2].clear()
            return out
        with patch.object(d.mt,"month_frames",side_effect=sparse):
            result=self.run_stage("select",exits=["PROTECT"])
        r=book.dynamic_review(result)["summary"]["scan"]["validation"]["counts"]
        self.assertEqual(r["unresolved"],28)
        self.assertEqual(r["missing_entry"],4)
        self.assertEqual(r.get("closed",0),0)

    def test_phase_end_censors_without_realizing_or_training(self):
        def tail(key,label,*rest):
            end=d.mt.utc_time(d.mt.period_range(label)[1])
            out=[]
            for at in (end-7200,end-3600):
                _,fs,rows=frame(at)
                rows["USDJPY"]=[((at+j*60)*1000,100.,100.,100.,100.) for j in range(60)]
                out.append((at,fs,rows))
            return out
        with patch.object(d.mt,"month_frames",side_effect=tail):
            result=self.run_stage("select",exits=["PROTECT"])
        r=book.dynamic_review(result)["summary"]
        self.assertEqual(r["scan"]["training"]["counts"]["censored"],4)
        self.assertEqual(r["scan"]["validation"]["counts"]["censored"],8)
        self.assertNotIn("mean",r["phases"]["validation"]["by_exit"]["PROTECT"])
        self.assertFalse(r["phases"]["validation"]["counts"].get("select"))

    def test_rejected_paper_funding_has_no_effect_on_discovery(self):
        def no_conversion(*args):
            out=frames(*args)
            for _,fs,_ in out:
                fs["USDJPY"]["fx"]=None
            return out
        with patch.object(d.mt,"month_frames",side_effect=no_conversion):
            result=self.run_stage()
        data=book.dynamic_review(result)
        self.assertEqual(data["account"]["validation"]["counts"]["conversion"],8)
        self.assertEqual(data["summary"]["phases"]["validation"]["methods"]["context"]["closed"],8)

    def test_partitioning_rejects_invalid_worker_count(self):
        with self.assertRaisesRegex(ValueError,"discovery_options"):
            d.run(d.seal(self.spec,self.home),self.home,workers=0)

    def test_outside_context_preserves_both_directions(self):
        spec=dict(self.spec,meta=dict(minimum=5,tune="202202",rules=[
            dict(id=i,when=dict(side=side),action="stop")
            for i in (FIRST,SECOND) for side in (-1,1)]))
        result=d.run(d.seal(spec,self.home),self.home)
        data=book.dynamic_review(result)["summary"]["phases"]["validation"]
        self.assertEqual(data["counts"]["outside"],8)
        self.assertEqual(data["selection"]["outside"]["closed"],64)
        self.assertEqual(data["distinct"]["outside"]["wins"],32)
        self.assertFalse(data["methods"]["context"].get("closed"))

    def test_tamper_is_not_silently_resumed(self):
        folder=self.run_stage("scan")
        with (folder/"training/ledger.gz").open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError,"changed_shard"):
            self.run_stage("mine")
