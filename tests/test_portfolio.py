"""Core research contract. No network, terminal, numerical libraries or real data."""
from datetime import date
from pathlib import Path
import json
import sqlite3
import tempfile
import unittest

from fxiii.portfolio import SYMBOLS, CURRENCIES, ANCHORS
from fxiii.portfolio.account import Book, settle_swap
from fxiii.portfolio.decision import fill_terms, price, prepare, rate
from fxiii.portfolio.evaluation import target, paired, Outcomes
from fxiii.portfolio.forecast import Forecast, Panel, Quote, centered, shuffle
from fxiii.portfolio.market import server_day, NOON, utc_time
from fxiii.portfolio.rakuten import lots, observe
from fxiii.portfolio.study import policy, read_swaps


DAY = date(2024, 4, 9)


def decision(quotes, capital=5_000_000, edge=25., stress=1, arm="ridge", peak=None):
    values = {c: 0. for c in CURRENCIES}
    values["USD"] = edge
    fc = Forecast(DAY, 70, DAY, {"ridge": values}, dict.fromkeys(SYMBOLS, 40.), (), "ready")
    return prepare(arm, fc, quotes, capital, peak or capital, capital, None, stress)


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        self.quotes = {"USDJPY": Quote(100., 100.01)}

    def test_direct_only(self):
        self.assertEqual((len(SYMBOLS), len(set(SYMBOLS))), (21, 21))
        self.assertNotIn("USDMXN", SYMBOLS)
        self.assertEqual(lots(1000), .01)
        for size in (0, 999, 1500, 2_001_000, 1000.5):
            with self.assertRaises(ValueError):
                lots(size)

    def test_no_anchor_invention(self):
        quotes = dict.fromkeys(ANCHORS, Quote(150., 150.01))
        self.assertAlmostEqual(sum(centered(quotes).values()), 0.)
        del quotes["USDJPY"]
        self.assertIsNone(centered(quotes))
        panel = Panel(100)
        self.assertEqual(panel.update(DAY, quotes).reason, "anchor_missing")
        with self.assertRaises(ValueError):
            panel.update(DAY, quotes)

    def test_bad_quotes(self):
        for pair in ((0., 1.), (1., .9), (1., float("inf")), (float("nan"), 0.)):
            with self.assertRaises(ValueError):
                Quote(*pair)

    def test_permuted_values_are_preserved(self):
        d = dict(zip(CURRENCIES, range(8)))
        shuffled = shuffle(DAY, d, 27)
        self.assertEqual(d.keys(), shuffled.keys())
        self.assertEqual(sorted(shuffled.values()), list(range(8)))
        self.assertNotEqual(shuffled, d)
        self.assertEqual(shuffled, shuffle(DAY, d, 27))

    def test_cash_costs_and_tiny_capital(self):
        for kwargs in ({"capital": 1000}, {"edge": 1.}, {"stress": 3}, {"arm": "cash"},
                       {"peak": 10_000_000}):
            self.assertEqual(decision(self.quotes, **kwargs)[0].action, "flat")
        self.assertEqual(decision(self.quotes, edge=-40.)[0].side, -1)

    def test_recheck_next_price_and_risk(self):
        intent, audit = decision(self.quotes)
        self.assertEqual(len(audit), 21)
        self.assertEqual(intent.action, "enter")
        self.assertEqual(intent.units % 1000, 0)
        args = (5_000_000, 5_000_000, 5_000_000, 1)
        for q, reason in (({}, "missing_fill"), ({"USDJPY": Quote(100., 101.)}, "spread_moved"),
                          ({"USDJPY": Quote(100.4, 100.41)}, "edge_expired")):
            self.assertEqual(fill_terms(intent, q, *args), (None, reason))
        fill, _ = fill_terms(intent, self.quotes, *args)
        self.assertGreater(fill["entry"], 100.01)
        self.assertLess((fill["entry"] - fill["stop"]) * fill["units"], args[0] * .0025)
        self.assertLess(fill["units"] * fill["entry"], args[0] * .75)

    def test_no_spread_double_counting_or_mid_conversion(self):
        q = self.quotes["USDJPY"]
        self.assertAlmostEqual(price(q, 1, 1) - price(q, -1, 1), q.ask - q.bid + q.mid * .5 / 10000)
        self.assertEqual(rate("EURUSD", self.quotes, -1), q.ask)
        self.assertEqual(rate("EURUSD", self.quotes, 1), q.bid)
        with self.assertRaises(ValueError):
            rate("EURUSD", {}, -1)

    def test_swap_schema_and_rounding(self):
        self.assertEqual(settle_swap("12.2", 1000), 1)
        self.assertEqual(settle_swap("-12.2", 1000), -2)
        header = b"day,symbol,long_jpy,short_jpy\n"
        line = b"2024-04-09,USDJPY,0,-2\n"
        self.assertEqual(len(read_swaps(header + line)), 1)
        for body in (line + line, line.replace(b"-2", b"NaN"), line.replace(b"USD", b"AAA")):
            with self.assertRaises(ValueError):
                read_swaps(header + body)

    def test_config_budget_separate_from_objective(self):
        cfg = dict(annual_goal_percent=100, monthly_limit_jpy=100, monthly_service_jpy=0)
        self.assertEqual(policy(cfg), cfg)
        self.assertAlmostEqual((1+target(100)["required_monthly_pct"]/100)**12, 2.)
        for setting in (dict(monthly_service_jpy=101), dict(monthly_limit_jpy=-1),
                        dict(annual_goal_percent=True), dict(execution=True)):
            with self.assertRaises(ValueError):
                policy({**cfg, **setting})

    def test_paired_sessions(self):
        a, b = [Book(name, 1, 1000, 0) for name in ("ridge", "cash")]
        for i in range(210):
            a.curve.append(dict(day=i, equity=1001+i))
            b.curve.append(dict(day=i, equity=1000))
        self.assertEqual(paired(a, b, 11, trials=50)["low_jpy"], 210)
        a.curve[0]["equity"] = None
        self.assertEqual(paired(a, b, 11)["status"], "unpriced")
        a.curve.pop()
        with self.assertRaises(ValueError):
            paired(a, b, 11)

    def test_excluded_counterfactual_costs(self):
        track = Outcomes()
        item = dict(reason="cost", symbol="USDJPY", expected_bp=1)
        for _ in range(6):
            track.observe(self.quotes, [item])
        self.assertEqual(track.report()["by_reason"]["cost"]["against"], 1)
        self.assertEqual(track.report()["right_censored"], 5)

    def test_observation_excludes_future_stale_unlisted_and_account_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "observer.sqlite3"
            t = utc_time(server_day(DAY) + NOON)
            db = sqlite3.connect(path)
            try:
                db.execute("CREATE TABLE snapshots(minute INTEGER, at REAL, data TEXT)")
                quotes = {s: dict(bid=10., ask=11., quote_at=t-15, ignored=15)
                          for s in (*ANCHORS, "USDMXN")}
                quotes["EURJPY"]["quote_at"] = t-61
                quotes["AUDJPY"]["quote_at"] = t+1
                db.execute("INSERT INTO snapshots VALUES(?,?,?)",
                           ((t-1)//60, t-1, json.dumps(dict(quotes=quotes, ignored=1))))
                db.commit()
            finally:
                db.close()
            with self.assertRaises(ValueError):
                observe(folder, path, DAY, t+119)
            self.assertEqual(observe(folder, path, DAY, t+120), ("partial", "absent"))
            file = folder / "observations" / "2024-04-09.local.json"
            obj = json.loads(file.read_text())
            self.assertNotIn("ignored", str(obj))
            self.assertFalse({"USDMXN", "EURJPY", "AUDJPY"} & obj["before"].keys())
            self.assertFalse(obj["execution"] or obj["dispatch"] or obj["account_risk_complete"])
            with self.assertRaises(FileExistsError):
                observe(folder, path, DAY, t+120)
