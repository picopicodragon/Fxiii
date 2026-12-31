"""Synthetic evidence and offline regression only."""
from unittest import TestCase
from unittest.mock import patch
from fxiii import decision_research as research, exit_book, hypothesis_lab as lab
from fxiii import dynamic_l2 as d, codex_research as book, opportunity_replay as op
import test_opportunity_replay as discovery
import test_hypothesis_lab as notebook
from test_dynamic_l2 import frame, hour


def spread(key, label, *args):
    return [frame(hour(label, 48+24*i)) for i in range(8)]


class DecisionTests(TestCase):
    setUp = discovery.DiscoveryTests.setUp
    run_stage = discovery.DiscoveryTests.run_stage

    def test_comparisons_and_account_use_frozen_protocol(self):
        with patch.object(d.mt, "month_frames", side_effect=spread):
            path = self.run_stage(decision=dict(primary="edge", days=3))
        report = book.dynamic_review(path)
        v = report["summary"]["phases"]["validation"]
        self.assertEqual(v["decision"]["primary"], "edge")
        self.assertEqual(v["decision"]["observations"], 8)
        for name in ("blind", "single", "prior", "edge", "paired", "recent", "runner"):
            self.assertEqual(v["methods"][name]["closed"], 8)
            if name != "blind":
                self.assertEqual(v["decision"]["vs_blind"][name]["n"], 8)
        self.assertEqual(v["selection"]["selected"]["closed"], 8)
        trace = list(op.records(path/"decisions.jsonl.gz"))
        for row in trace:
            choices = row["choices"]
            self.assertIn("edge", choices)
            self.assertNotEqual(choices["edge"], choices["runner"])
        actual = [row["choice"] for row in op.records(path.parent/"account/orders.gz") if row["choice"]]
        self.assertEqual(actual, [r["choices"]["edge"] for r in trace if r["phase"]=="validation"])
        self.assertIn("decision", lab.brief(self.home, path.parent.name)["evidence"])

    def test_no_unearned_support_from_a_single_training_day(self):
        path = self.run_stage(decision=dict(primary="paired"))
        result = book.dynamic_review(path)
        v = result["summary"]["phases"]["validation"]
        self.assertEqual(v["methods"]["paired"]["pass"], 8)
        self.assertEqual(v["methods"]["context"]["closed"], 8)
        self.assertEqual(v["counts"]["pass"], 8)
        self.assertEqual(result["account"]["validation"]["counts"]["pass"], 8)
        self.assertNotIn("paired", v["decision"]["diagnostics"])

    def test_shadow_pick_is_fixed_even_when_all_lower_bounds_fail(self):
        def losses(key, label, *args):
            rows = spread(key, label)
            for at, fs, prices in rows:
                prices["USDJPY"] = [((at+60*j)*1000,100.,100.5,99.5,100.) for j in range(60)]
            return rows
        with patch.object(d.mt, "month_frames", side_effect=losses):
            path = self.run_stage(decision=dict(primary="edge"))
        v = book.dynamic_review(path)["summary"]["phases"]["validation"]
        self.assertEqual(v["methods"]["passed"]["losses"], 8)
        rows = v["decision"]["opportunities"]
        self.assertEqual(sum(r["closed"] for r in rows), sum(r["closed"] for r in v["by_exit"].values()))
        self.assertTrue(all(row["net_bp"] < 0 for row in rows))
        self.assertEqual(v["methods"]["edge"]["pass"], 8)
        self.assertEqual(v["decision"]["vs_blind"]["passed"]["n"], 8)

    def test_disallow_unfundable_methods_and_duplicate_features(self):
        for raw in ({"primary":"passed"}, {"primary":"blind"}, {"primary":"edge","days":True},
                    {"primary":"edge","axes":["symbol","symbol"]}, {"primary":"edge","axes":["future"]}):
            with self.assertRaises(ValueError):
                d.seal(dict(self.spec,decision=raw), self.home)
        with self.assertRaises(ValueError):
            d.seal(dict(self.spec,decision=dict(primary="edge"),exits=["TR-20"]),self.home)

    def test_once_per_day_and_paired_complete_only(self):
        cfg = research.options(dict(primary="edge", axes=["cost"], days=3), [research.BASE])
        train = research.Trial(cfg, 5, 2., 4)
        for j in range(6):
            labels = {"TR-20": 4.}
            if j != 0:
                labels[research.BASE] = 1.
            train.learn((hour("202201", 48+j*24), "USDJPY", 1, 42),
                        dict(entries=[(42, True), (43, True)], usable=labels, facts=dict(cost="mid")))
        self.assertEqual(sum(n for n,s in train.rows[(42,"TR-20","all","*")].values()), 6)
        frozen = research.Trial(cfg, 5, 2., 4, train.export())
        delta = frozen.score(42, "TR-20", {"cost":"mid"}, paired=True)
        self.assertEqual(delta["lower"], 3.)
        with self.assertRaises(ValueError):
            frozen.learn(None, None)

    def test_confirm_restarts_after_gap_without_seeing_validation_returns(self):
        def spaced(key, label, *args):
            if label != "202203":
                return spread(key, label)
            return [frame(hour(label, j)) for j in (48, 49, 51, 52)]
        with patch.object(d.mt, "month_frames", side_effect=spaced):
            result = self.run_stage(decision=dict(primary="confirm", days=3))
        rows = [r for r in op.records(result/"decisions.jsonl.gz") if r["phase"]=="validation"]
        self.assertEqual([r["reason"] for r in rows], ["pass", "select", "pass", "select"])
        self.assertIn("passed", rows[0]["choices"])
        self.assertNotIn("passed", rows[1]["choices"])
        self.assertEqual(rows[0]["choices"]["passed"]["basis"]["reason"], "await_confirmation")

    def test_cost_and_missing_are_distinct_and_features_can_be_ablated(self):
        at, fs, _ = frame(hour("202203",48))
        row = op.sim.observe(at,fs,{})["USDJPY"]
        facts = research.features(at,dict(row, frames={}, atr=.01),1,2.1)
        self.assertEqual(facts["cost_volume"],"small/missing")
        self.assertEqual(facts["alignment"],"missing")
        self.assertEqual(research.features(at,dict(row,volume={"H1":.6}),1,2.1)["volume"],"thin")
        model = research.Trial(dict(axes=["cost"],days=3),5,2.,4)
        for i in range(30):
            model.add((1,"a","all","*"),i,-1)
            model.add((1,"a","cost","small"),i,4)
        scores = research.Trial(model.cfg,5,2.,4,model.export())
        self.assertEqual(scores.score(1,"a",facts)["axis"],"cost")
        self.assertGreater(scores.score(1,"a",facts)["lower"],0)
        self.assertEqual(scores.score(1,"a",dict(facts,cost="wide"))["lower"],-1)

    def test_controls_and_ties_do_not_depend_on_candidate_sampler(self):
        def trace(seed):
            with patch.object(d.mt, "month_frames", side_effect=spread):
                result = self.run_stage(seed=seed, decision=dict(primary="edge",days=3))
            report = book.dynamic_review(result)["summary"]["phases"]["validation"]
            self.assertEqual(report["decision"]["control_seed"], research.CONTROL_SEED)
            return [r["choices"] for r in op.records(result/"decisions.jsonl.gz")]
        self.assertEqual(trace(99),trace(101))

    def test_concentrated_untaken_paths_remain_visible_without_training(self):
        trial = research.Trial(dict(primary="edge"), 5, 2., 1, [])
        group = dict(facts=dict(cost="wide", volume="thin"), entries=[(1,False),(2,False)])
        for day, symbol, net in ((1,"GBPJPY",30),(2,"USDJPY",-10)):
            trial.audit((hour("202201", day*24),symbol,1,1),group,"TR-20","closed",net,day==1)
        report = trial.report()["opportunities"][0]
        self.assertEqual(report["scope"],"outside")
        self.assertEqual(report["net_bp"],20)
        self.assertEqual(report["without_best_day_bp"],-10)
        self.assertEqual(report["without_best_pair_bp"],-10)
        self.assertEqual(report["clean_bp"],-10)
        self.assertFalse(trial.rows)

    def test_default_shadows_do_not_change_legacy_account(self):
        result = self.run_stage()
        phase = book.dynamic_review(result)["summary"]["phases"]["validation"]
        self.assertEqual(phase["decision"]["primary"],"context")
        self.assertEqual(phase["methods"]["context"]["closed"],8)
        self.assertEqual(phase["methods"]["blind"]["closed"],8)
        self.assertEqual(phase["methods"]["edge"]["pass"],8)

    def test_exit_locks_once_and_stop_wins(self):
        def position():
            return exit_book.Position("USDJPY",1,100.,0,1.,1.,1.5,2.,exit_book.SWITCH,{"at":0})
        p = position()
        self.assertIsNone(p.bar(60,100.,101.5,100.,100.6,{"at":0}))
        self.assertEqual(p.branch, "PRE-BE")
        self.assertIsNone(p.bar(120,100.6,101.4,100.,101.3,{"at":0}))
        self.assertEqual(p.bar(180,101.3,101.3,99.8,99.9,{"at":0})["branch"],"PRE-BE")
        p = position()
        p.bar(60,100.,101.2,100.,101.2,{"at":0})
        self.assertEqual(p.branch, "TR-20")
        self.assertEqual(p.bar(120,101.,103.,98.,102.,{"at":0})["reason"],"stop")
        self.assertNotIn(exit_book.SWITCH, exit_book.EXITS)


class FamilyTests(TestCase):
    setUp = notebook.HypothesisLabTests.setUp
    request = notebook.HypothesisLabTests.request
    submit = notebook.HypothesisLabTests.submit

    def test_classification_preserves_original_and_never_prepares(self):
        batch = self.submit(self.dev)
        before = lab.event(self.home,batch,"batch")
        ident = before["items"][0]["id"]
        request = dict(batch=batch,families={ident:"decision"},reason="reassessed")
        with self.assertRaises(ValueError):
            lab.classify(self.home,dict(request,families={}))
        label = lab.classify(self.home,request)
        events = lab.registry(self.home)
        self.assertEqual(lab.tracks(events)["decision"][ident]["classification"],label)
        self.assertEqual(events[batch],before)
        self.assertFalse(any(e["kind"]=="prepared" for e in events.values()))
        executable = self.submit(dict(self.p, family="strategy"))
        prepared = lab.prepare(self.home, executable)
        target = lab.event(self.home,executable,"batch")["items"][0]["id"]
        lab.classify(self.home,dict(batch=executable,families={target:"meta"},reason="reassessed"))
        self.assertEqual(lab.checked(self.home,prepared)["families"][target],"strategy")

    def test_independent_drafts_lineage_and_sealing(self):
        for family in lab.FAMILIES:
            proposals = lab.brief(self.home,self.source,family)["draft"]["proposals"]
            self.assertTrue(proposals)
            self.assertEqual({p["family"] for p in proposals},{family})
        child = dict(self.p, family="decision", patch=dict(decision=dict(primary="recent")))
        batch = self.submit(child)
        item = lab.event(self.home,batch,"batch")["items"][0]
        self.assertIn(item["id"],lab.tracks(lab.registry(self.home))["decision"])
        plans = lab.checked(self.home,lab.prepare(self.home,batch))["plans"]
        self.assertEqual({book.read(self.home/"dynamic"/k/"plan.json")["decision"]["primary"]
                          for k in plans.values()}, {"context","recent"})
        with self.assertRaisesRegex(ValueError,"family"):
            self.submit(dict(self.p,family="untracked"))
