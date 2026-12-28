import unittest

from fxiii import evaluation, exit_replay, holdout
from fxiii.mesh import core
from fxiii.native import adaptive, shadow
from fxiii.native.exits import exit_path


class HoldoutTests(unittest.TestCase):
    def test_disjoint_wins_reverse_on_common_observations(self):
        rows = []
        for book in shadow.FIXED:
            leader = book == "G_FUND"
            for day in range(1, 91):
                if 31 <= day <= 50 and not leader or 51 <= day <= 70 and leader:
                    continue
                rows.append(dict(observation_id=str(day), opened=day*100, deadline=day*100+50,
                                 closed=day*100+30, known_at=day*100+60, strategy=book,
                                 symbol="USDJPY", side="BUY", risk_unit="R", cost_policy="fixed",
                                 regime="trend", evidence_class="prospective_native",
                                 net_r=1 if leader == (day <= 70) else -1))
        self.assertEqual(adaptive(rows, 10000)["trend"], "G_FUND")
        report = holdout.paired_native(rows, 10000)
        self.assertEqual(report["common"], 50)
        self.assertEqual(report["leader_r"], -1)
        self.assertAlmostEqual(report["equal_weight_r"], .6)
        self.assertIsNone(report["winner"])
        rows[-1]["known_at"] = 10001
        self.assertEqual(holdout.paired_native(rows, 10000)["common"], 49)
        with self.assertRaises(ValueError):
            holdout.paired_native(rows + rows[:1], 10000)

    def test_outlier_is_visible(self):
        rows = []
        start = core.DAY
        for i in range(20):
            at = start + (8 + 2*i)*core.DAY
            for j in range(5):
                rows.append(dict(at=at+j*3600, observation_id=f"{i}-{j}", trained_at=at-1,
                                 training_count=60, symbol="USDJPY", model="RRL_PROFIT",
                                 known_at=at+j*3600+60, stress3=20 if i == 0 else -1,
                                 momentum_stress3=-2))
        report = holdout.rrl_review(rows, start, 50*core.DAY)
        self.assertEqual(report["matched"], 100)
        self.assertAlmostEqual(report["vs_flat"]["daily"]["mean_bp"], .05)
        self.assertEqual(report["vs_flat"]["daily"]["without_best_bp"], -1)
        self.assertEqual(report["vs_momentum"]["daily"]["without_best_bp"], 1)

    def test_carry_reverses_price_ranking(self):
        options = [dict(option_id=i, config=core.DEFAULT, event_at=10, side="BUY",
                        horizon_seconds=900, contextual_validation={}) for i in ("a", "b")]
        results = {"a": dict(status="filled", ev=5, with_carry_bp=1),
                   "b": dict(status="filled", ev=3, with_carry_bp=3)}
        decision = dict(observation_id="sample", option_id="a")
        group = evaluation.compare(decision, options, results)[0]
        self.assertEqual(group["price_order"], ["a", "b"])
        self.assertEqual(group["carry_inclusive_order"], ["b", "a"])
        results["b"]["with_carry_bp"] = None
        self.assertIsNone(evaluation.compare(decision, options, results)[0]["carry_inclusive_order"])

    def test_recorded_exits(self):
        quotes = [dict(at=10, bid=100., ask=100.001), dict(at=60, bid=100.2, ask=100.201)]
        result = exit_path("USDJPY", "BUY", 10, 600, quotes, arm="TARGET")
        self.assertEqual(result["reason"], "profit_target")
        self.assertIsNone(result["partial"])
        self.assertEqual(exit_path("USDJPY", "BUY", 10, 600, quotes, arm="THESIS")["status"], "missing")
        position = dict(status="closed", side=1, arm="RULE", at=1, symbol="USDJPY", risk=10,
                        entry_at=10, bid=100., ask=100.001, thesis_at=None, deadline=600,
                        exit_at=60, reason="target", detail='{"target":100.1}',
                        price_bp=result["price_bp"], spread_bp=result["spread_bp"])
        self.assertEqual(exit_replay.reconcile(position, quotes, "edge_paths"), "matched")
        position["exit_at"] = 59
        self.assertEqual(exit_replay.reconcile(position, quotes, "edge_paths"), "exit_mismatch")

    def test_delay_control_requires_all_three_entries(self):
        position = dict(at=100, deadline=280, side=1, symbol="USDJPY")
        quotes = [dict(at=t, bid=100+t/10000, ask=100.001+t/10000) for t in (101,160,220,280)]
        immediate, minute, two = exit_replay.delay_control(position, quotes)
        self.assertGreater(immediate, minute)
        self.assertGreater(minute, two)
        self.assertIsNone(exit_replay.delay_control(position, quotes[:-1]))
