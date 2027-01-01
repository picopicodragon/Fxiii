"""CI only. Entirely synthetic market, calendar, account and source archives."""
from datetime import date
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from fxiii.portfolio import ANCHORS, SYMBOLS, CURRENCIES
from fxiii.portfolio.account import Book, Position, first_event
from fxiii.portfolio.forecast import Panel, Forecast, next_day
from fxiii.portfolio.market import Session, FILL, NOON, server_day, trading_minutes, read_month
from fxiii.portfolio.study import digest, encode, make_plan, replay, run, verify

DAY = date(2024, 4, 9)


def candles(day, mid=100.):
    t = trading_minutes(day)
    b = np.full(len(t), mid - .005)
    a = b + .01
    return np.rec.fromarrays([t, b, a, b, a, b-.001, a+.001], names="t,bo,ao,bc,ac,bl,ah")


def forecast(day, edge):
    x = {c: 0. for c in CURRENCIES}
    x["USD"] = edge
    return Forecast(day, 60, day, {"ridge": x}, dict.fromkeys(SYMBOLS, 40.), (), "ready")


def step(book, session, edge, swaps=None):
    return book.step(session, forecast(session.day, edge),
                     session.snapshot(NOON-60, close=True), swaps or {})


def generated(days):
    day = date(2019, 1, 7)
    for j in range(days):
        yield Session(day, {s: candles(day, (80 + i*3) * np.exp((i-3)*.0006*j))
                            for i, s in enumerate(ANCHORS)})
        day = next_day(day)


class Smoke(unittest.TestCase):
    def test_maintenance_dst_and_weekends(self):
        for day, first in [(date(2024, 4, 8), 3600), (date(2024, 1, 8), 0), (DAY, 600)]:
            minutes = trading_minutes(day)
            self.assertEqual(minutes[0]-server_day(day), first)
            self.assertEqual(minutes[-1]-server_day(day), 86040)
        self.assertFalse(len(trading_minutes(date(2027, 1, 1))))
        self.assertFalse(len(trading_minutes(date(2024, 4, 7))))

    def test_no_lookahead_and_missing_monday(self):
        a, b = Panel(1), Panel(1)
        for i, session in enumerate(generated(351)):
            q = session.snapshot(NOON-60, close=True)
            left = a.update(session.day, q)
            right = b.update(session.day, {} if i == 350 else q)
            if i < 350:
                self.assertEqual(left, right)
        self.assertEqual(left.reason, "ready")
        self.assertEqual(left.latest_end, session.day)
        self.assertEqual(right.reason, "anchor_missing")
        self.assertEqual(right.count + 1, left.count)
        self.assertLess(right.latest_end, left.latest_end)
        self.assertAlmostEqual(sum(left.predictions["ridge"].values()), 0.)

    def test_entry_after_noon_and_stop_after_fill_only(self):
        tape = candles(DAY)
        at = server_day(DAY) + FILL
        tape.bl[tape.t == at-60] = 90
        future = tape.t == at+60
        tape.bo[future] = 98
        tape.ao[future] = 98.01
        tape.bl[future] = 97.99
        book = Book("ridge", 1, 2_000_000, 0)
        result = step(book, Session(DAY, {"USDJPY": tape}), 40.)
        self.assertEqual(result["result"], "paper")
        trade, = book.trades
        self.assertEqual(trade["opened"], at)
        self.assertEqual(trade["closed"], at+60)
        self.assertEqual(trade["reason"], "stop")
        self.assertLess(trade["value"], 98.)
        self.assertLess(trade["net_jpy"], 0)
        self.assertIsNone(book.position)

    def test_sell_exit_ask_and_carry(self):
        b = Book("ridge", 1, 2_000_000, 50)
        step(b, Session(DAY, {"USDJPY": candles(DAY)}), -40.,
             {(DAY.isoformat(), "USDJPY"): ("99", "-13")})
        self.assertEqual(b.position.side, -1)
        self.assertLess(b.position.carry, 0.)
        later = next_day(DAY)
        step(b, Session(later, {"USDJPY": candles(later, 99.9)}), 0.)
        trade, = b.trades
        self.assertGreater(trade["value"], 99.905)
        self.assertEqual(trade["reason"], "edge_lost")
        self.assertAlmostEqual(b.cash, b.capital - 50 + trade["net_jpy"])
        self.assertFalse(b.flags)

    def test_short_and_long_holes_and_pending_exit(self):
        tape = candles(DAY)
        p = Position("USDJPY", 1, 1000, 100., 98., server_day(DAY), 100000.)
        session = Session(DAY, {"USDJPY": tape[5:]})
        self.assertEqual(first_event(session, p, 0, NOON)[:2], (None, 5))
        session = Session(DAY, {"USDJPY": tape[6:]})
        self.assertEqual(first_event(session, p, 0, NOON)[0][0], "gap")
        t = server_day(DAY) + NOON
        session = Session(DAY, {"USDJPY": tape[(tape.t < t-300) | (tape.t >= t+60)]})
        b = Book("ridge", 1, 2_000_000, 0)
        b.position = p
        step(b, session, 30.)
        self.assertEqual(b.flags["unobserved_position"], 1)
        self.assertEqual(b.trades[0]["reason"], "gap")
        self.assertEqual(b.trades[0]["closed"], t+60)

    def test_stop_price_survives_unavailable_conversion(self):
        day = DAY
        b = Book("ridge", 1, 2_000_000, 0)
        b.position = Position("EURUSD", 1, 1000, 1.2, 1.1, server_day(day)-3600, 150000.)
        tape = candles(day, 1.0)
        step(b, Session(day, {"EURUSD": tape}), 50.)
        self.assertIsNone(b.position)
        self.assertEqual(b.pending_fx["reason"], "stop")
        self.assertEqual(b.pending_fx["closed"], tape.t[0])
        self.assertLess(b.pending_fx["value"], 1.0)
        self.assertNotIn("missing_swap", b.flags)
        self.assertIsNone(b.summary()["scenario_net_jpy"])
        later = next_day(day)
        step(b, Session(later, {"EURUSD": candles(later, 1.5), "USDJPY": candles(later, 140.)}), 50.)
        trade, = b.trades
        self.assertLess(trade["closed"], trade["converted"])
        self.assertLess(trade["price_jpy"], 0)
        self.assertAlmostEqual(trade["price_jpy"], trade["quote_pnl"] * 140.005)
        self.assertIsNone(b.pending_fx)
        self.assertIsNone(b.position)

    def test_delayed_and_unpriced_are_not_zero_cost(self):
        b = Book("ridge", 1, 2_000_000, 0)
        step(b, Session(DAY, {"USDJPY": candles(DAY)}), 40.)
        self.assertLess(b.costs["assumed_swap_jpy"], 0)
        self.assertEqual(b.flags["missing_swap"], 1)
        step(b, Session(next_day(DAY), {}), 0.)
        self.assertIsNone(b.summary()["scenario_net_jpy"])
        self.assertFalse(b.summary()["certified"])
        self.assertEqual(b.position.due, "gap")

    def test_end_to_end_fixed_controls_and_determinism(self):
        settings = dict(monthly_service_jpy=0, monthly_limit_jpy=500, annual_goal_percent=50)
        plan = dict(policy=settings, coverage={"missing_by_month": {}}, seed=27, start="2020-04-01", capital=3_000_000,
                    last="2020-08-14")
        def once():
            days = (s for s in generated(425) if s.day.isoformat() <= plan["last"])
            return run(days, plan, {}, lambda _: None)
        report, ledgers = once()
        self.assertEqual(len(report["results"]), 12)
        self.assertEqual(len(report["comparison"]["paired"]), 9)
        self.assertGreater(report["forecast_days"]["ready"], 0)
        self.assertGreater(report["results"][0]["counts"].get("opened", 0), 0)
        self.assertFalse(report["results"][-1]["closed"])
        self.assertFalse(report["execution"] or report["dispatch"] or report["independent"])
        self.assertTrue(report["counterfactual"]["by_reason"])
        self.assertEqual(report["comparison"]["decision"], "withhold")
        before = encode(ledgers)
        settings["annual_goal_percent"] *= 100
        self.assertEqual(before, encode(once()[1]))

    def test_pinned_archives_replay_and_tampering(self):
        with TemporaryDirectory() as name:
            home = Path(name)
            path = home / "ticks.zip"
            with ZipFile(path, "w") as z:
                z.writestr("DAT_ASCII_USDJPY_T_202404.csv",
                           "20240409 045900000,150,150.01,0\n20240409 045901000,151,151.02,0\n")
            key = digest(path.read_bytes())
            blob = home / (key + ".zip")
            path.rename(blob)
            record = ["USDJPY", "202404", key, 2]
            a = read_month(home, record)
            self.assertEqual(len(a), 1)
            self.assertEqual((a.bo[0], a.bc[0]), (150, 151))
            db = sqlite3.connect(home / "history.sqlite3")
            try:
                db.execute("CREATE TABLE archive(symbol,period,digest,n,kind,state)")
                db.execute("INSERT INTO archive VALUES(?,?,?,?,'T','checked')", record)
                db.commit()
            finally:
                db.close()
            policy = dict(monthly_service_jpy=0, monthly_limit_jpy=500, annual_goal_percent=50)
            (home / "policy.local.json").write_bytes(encode(policy))
            swap = home / "swap.csv"
            swap.write_bytes(b"day,symbol,long_jpy,short_jpy\n")
            plan = make_plan(home, home, date(2022, 1, 3), date(2024, 4, 8), DAY, 100000, 7, swap)
            report = replay(home, home, plan)
            self.assertEqual(report["comparison"]["decision"], "withhold")
            self.assertIn("incomplete_source_months", report["comparison"]["issues"])
            self.assertEqual(report["coverage"]["months"], 28)
            self.assertEqual(len(report["coverage"]["missing_by_month"]["202404"]), 20)
            self.assertEqual(len(report["coverage"]["missing_by_month"]["202403"]), 21)
            with self.assertRaises(FileExistsError):
                replay(home, home, plan)
            (home / plan / "swaps.local.csv").write_bytes(b"")
            with self.assertRaises(ValueError):
                verify(home, plan)
            (home / plan / "plan.local.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                verify(home, plan)
            blob.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                read_month(home, record)


if __name__ == "__main__":
    unittest.main()
