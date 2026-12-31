"""Synthetic archived reports only. No replay or market access."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fxiii import hypothesis_lab as lab, dynamic_l2 as d, codex_research as book
from test_dynamic_l2 import FIRST, SECOND
from test_opportunity_replay import plan


class HypothesisLabTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        for obj, name, fn in ((d.c, "load_plan", plan), (d.mt, "guard_window", lambda *args: None),
                              (d.mt, "month_frames", AssertionError), (d, "run", AssertionError)):
            mock = patch.object(obj, name, side_effect=fn)
            mock.start()
            self.addCleanup(mock.stop)
        fields = dict.fromkeys(book.FIELDS["hypothesis"], "fixture")
        fields.update(train="2022-01-01/2022-03-01", validation="2022-03-01/2022-04-01")
        note = book.append(self.home/"codex", "hypothesis", fields)
        self.spec = dict(plans={m: m for m in ("202201", "202202", "202203")}, validation="202203",
                         ids=[FIRST, SECOND], fixed=FIRST, seed=41, hypothesis=note,
                         meta=dict(minimum=5, tune="202202"), exits=["ATR_BRACKET", "TP-00"])
        self.source = d.seal_continuous(self.spec, self.home)
        result = self.home/"dynamic"/self.source/"result"
        result.mkdir()
        (result/"decisions.jsonl.gz").write_bytes(b"fixture")
        validation = dict(complete=True, counts=dict(closed=5), account=dict(stress3_jpy=-3),
                          censored=[], by_exit={"TP-00": dict(n=5, net_bp=-3)},
                          vs_bracket={}, open_comparisons=0, eligible_for_comparison=True)
        summary = dict(version="dynamic-3", plan=self.source, hypothesis=note,
                       trace=d.digest_file(result/"decisions.jsonl.gz"),
                       phases=dict(validation=validation), total_net=None, **lab.SAFE)
        (result/"summary.json").write_bytes(d.encode(summary))
        self.packet = lab.brief(self.home, self.source)
        self.p = dict.fromkeys(lab.TEXT, "hypothesis") | dict(
            category="improve", layers=dict.fromkeys(lab.LAYERS, "mechanism"),
            references=["exit/TP-00"], parents=[], patch=dict(minimum=10))
        self.rule = dict(id=FIRST, when=dict(regime=1, strength=-1), action="reduce")
        self.q = dict(self.p, category="meta", patch=dict(
            edits=[dict(id=FIRST, set=dict(signal="fast", stop=3))], rules=[self.rule]))
        self.dev = dict(self.p, category="free", development=dict(
            logic="new observation", observations="known at decision", tests="no lookahead"))
        del self.dev["patch"]

    def request(self, *items):
        return dict(source=self.source, fingerprint=self.packet["fingerprint"],
                    reserve_from="202204", proposals=list(items))

    def submit(self, *items):
        return lab.register(self.home, self.request(*items))

    def test_brief_needs_authored_science_and_verified_source(self):
        self.assertEqual(len(self.packet["questions"]), 10)
        self.assertGreaterEqual(len(self.packet["draft"]["proposals"]), 2)
        with self.assertRaisesRegex(ValueError, "text"):
            self.submit(self.packet["draft"]["proposals"][0])
        with self.assertRaisesRegex(ValueError, "stale"):
            lab.register(self.home, dict(self.request(self.p), fingerprint="0"*64))
        (self.home/"dynamic"/self.source/"result/decisions.jsonl.gz").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "changed_dynamic"):
            self.submit(self.p)

    def test_freeze_common_control_and_remap_rules_without_running(self):
        batch = self.submit(self.p, self.q, self.dev)
        self.assertEqual(self.submit(self.p, self.q, self.dev), batch)
        items = lab.event(self.home, batch, "batch")["items"]
        self.assertEqual([p["level"] for p in items], [1, 2, 3])
        frozen = lab.prepare(self.home, batch)
        self.assertEqual(frozen, lab.prepare(self.home, batch))
        out = lab.checked(self.home, frozen)
        self.assertEqual(out["pending"], [items[2]["id"]])
        self.assertEqual(len(out["plans"]), 3)
        for name, key in out["plans"].items():
            locked = book.read(self.home/"dynamic"/key/"plan.json")
            self.assertEqual(locked["version"], "dynamic-4")
            self.assertEqual(locked["spec"]["plans"], self.spec["plans"])
            self.assertEqual(locked["spec"]["seed"], 41)
            self.assertFalse(locked["execution"] or locked["dispatch"])
            if name == items[1]["id"]:
                i = locked["spec"]["meta"]["rules"][0]["id"]
                self.assertNotEqual(i, FIRST)
                self.assertEqual(locked["spec"]["fixed"], i)
                self.assertEqual(dict(locked["candidates"])[i]["stop"], 3)
                self.assertNotIn("end", dict(locked["candidates"])[i])
        with self.assertRaisesRegex(ValueError, "development_only"):
            lab.prepare(self.home, self.submit(self.dev))
        with self.assertRaisesRegex(ValueError, "workers"):
            lab.run_batch(self.home, frozen, 4)

    def test_reject_unsafe_changed_or_duplicate_before_writing(self):
        for delta in ({"cost": 0}, {"validation": "202202"}, {"seed": 0}, {"code": "x"},
                      dict(minimum=5), dict(minimum=0), dict(exits=["TIME"]),
                      dict(edits=[dict(id=FIRST, set=dict(end=30))]),
                      dict(rules=[dict(self.rule, when=dict(hour=24))]),
                      dict(rules=[dict(self.rule, when=dict(future=1))])):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                self.submit(self.q, dict(self.p, patch=delta))
        for other in (dict(self.p, claim="different title"), dict(self.q, references=["imaginary"]),
                      dict(self.q, parents=["0"*64]), dict(self.q, category="combine")):
            with self.assertRaises(ValueError):
                self.submit(self.p, other)
        with self.assertRaisesRegex(ValueError, "used_holdout"):
            lab.register(self.home, dict(self.request(self.p), reserve_from="202203"))
        self.assertFalse(lab.registry(self.home))

    def test_preflight_checks_all_plans_before_any_worker_is_created(self):
        batch = self.submit(self.p, self.q)
        ident = lab.prepare(self.home, batch)
        plans = lab.checked(self.home, ident)["plans"]
        last = list(plans.values())[-1]
        (self.home/"dynamic"/last/"plan.json").write_bytes(b"{}")
        with patch.object(lab, "ProcessPoolExecutor", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "changed_plan"):
                lab.run_batch(self.home, ident, 2)

    def test_referenced_months_survive_restarting_from_an_earlier_archive(self):
        req = dict(self.request(self.p), additional_used=["202301"], reserve_from="202302")
        batch = lab.register(self.home, req)
        self.assertIn("202301", lab.event(self.home, batch, "batch")["items"][0]["used"])
        with self.assertRaisesRegex(ValueError, "used_holdout"):
            self.submit(self.q)

    def test_multi_parent_ancestry_and_tamper_detection(self):
        parent = self.submit(self.p, self.q)
        ids = [v["id"] for v in lab.event(self.home, parent, "batch")["items"]]
        child = self.submit(dict(self.q, parents=ids, category="combine",
                                 patch=dict(self.q["patch"], minimum=10)))
        row = lab.event(self.home, child, "batch")["items"][0]
        self.assertEqual(row["generation"], 2)
        self.assertEqual(row["used"], sorted(self.spec["plans"]))
        db = sqlite3.connect(self.home/"codex/hypotheses.sqlite3")
        with db:
            db.execute("UPDATE events SET payload='{}' WHERE id=?", (parent,))
        db.close()
        with self.assertRaisesRegex(ValueError, "changed_registry"):
            lab.event(self.home, child, "batch")

    def test_missing_opportunities_and_incomplete_account_are_not_profits(self):
        prepared = dict(plans=dict(control="a", b="b", c="c"), pending=[])
        phase = dict(methods={}, vs_bracket={}, completion=.8, counts={}, by_exit={},
                     distinct=dict(passive={}, outside=dict(wins=2, losses=3)))
        def simulated(home, name):
            v = dict(eligible_for_comparison=name != "c", counts={},
                     account=dict(modeled_jpy=12 if name == "b" else 10, stress3_jpy=-1, max_drawdown=.1))
            return dict(version="dynamic-4"), dict(summary=dict(phases=dict(validation=phase)),
                challenges=["used_period"], account=dict(validation=v), sha256=name,
                discovery=dict(outside=[dict(cell=[FIRST, "trend", "oppose", False, "low", False],
                                             exit="TP-00")]))
        data = lab.evidence(*simulated(self.home, "c"))
        prompts = list(lab.seeds(dict(exits=[]), data))
        self.assertEqual(prompts[0]["candidate"], FIRST)
        self.assertEqual(prompts[1]["losses"], 3)
        with patch.object(lab, "checked", return_value=prepared), patch.object(lab, "archive", simulated):
            result = lab.compare(self.home, "fixture")
            self.assertEqual(result["comparisons"]["b"]["delta"]["modeled_jpy"], 2)
            self.assertIsNone(result["comparisons"]["c"]["delta"])
            finding = dict(finding="lower", limitations="overlap", counterexample="cost", decision="revise",
                           next="new context")
            req = dict(prepared="fixture", fingerprint=lab.digest(result), findings={"b": finding})
            with self.assertRaises(ValueError):
                lab.review(self.home, req)
            req["findings"]["c"] = dict(finding, decision="inconclusive")
            key = lab.review(self.home, req)
            self.assertFalse(lab.event(self.home, key, "review")["independent"])
            req["findings"]["b"]["decision"] = "trade"
            with self.assertRaisesRegex(ValueError, "decision"):
                lab.review(self.home, req)
