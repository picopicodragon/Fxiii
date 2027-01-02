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
            self.assertEqual((a.bh[0], a.ticks[0]), (151, 2))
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
            from fxiii.portfolio.virtual import experiment, presets
            cfg = experiment(presets(), 1, ["delay"])
            key2 = make_plan(home, home, date(2022, 1, 3), date(2024, 4, 8), DAY,
                             100000, 7, swap, virtual_ai=cfg)
            self.assertNotEqual(plan, key2)
            self.assertEqual(verify(home, key2)[1]["virtual_ai"], cfg)
            self.assertEqual(replay(home, home, key2)["virtual_ai"]["days"]["right_censored"], 1)
            with self.assertRaises(FileExistsError):
                replay(home, home, key2)
            (home / plan / "swaps.local.csv").write_bytes(b"")
            with self.assertRaises(ValueError):
                verify(home, plan)
            (home / plan / "plan.local.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                verify(home, plan)
            blob.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                read_month(home, record)


class VirtualPortfolio(unittest.TestCase):
    def test_strict_experiment_and_cli(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        import json
        from fxiii.portfolio.__main__ import main
        from fxiii.portfolio.virtual import experiment, presets, FACTORS
        out = StringIO()
        with redirect_stdout(out):
            main(["virtual-template"])
        self.assertEqual(json.loads(out.getvalue()), presets())
        options = ["plan", "--warmup", "2020-01-01", "--start", "2022-01-03", "--last", "2022-03-01",
                   "--capital-jpy", "100000", "--seed", "3"]
        for extra in (["--virtual-ai", "presets"], ["--repeats", "1"], ["--ai-cost-jpy", "25"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(options + extra)
        cfg = experiment(presets(), 96, FACTORS)
        self.assertEqual(experiment(**cfg), cfg)
        for n in (None, False, 0, -1, 5.5, 4096):
            with self.assertRaises(ValueError):
                experiment(presets(), n)
        p = presets()[0]
        for delta in (dict(name="bad/name"), dict(delay_minutes=True), dict(focus=float("nan")),
                      dict(false_alarm=-.1), dict(unknown=True), dict(day_share=1.01),
                      dict(direction=1, large_hit=0), dict(reverse=1)):
            with self.assertRaises(ValueError):
                experiment([{**p, **delta}], 2)
        for weight in (True, -1., 1., float("nan")):
            with self.assertRaises(ValueError):
                experiment([p], 1, ridge_weight=weight)
        for args in (([p, p], 1), ([p], 2, ["bad"]), ([p], 2, ["delay"]*2), ([p], 2, [], -1)):
            with self.assertRaises(ValueError):
                experiment(*args)

    def test_truth_firewall_blind_missing_and_skill(self):
        from collections import Counter
        from fxiii.portfolio.virtual import Profile, presets, draws, signal, Outcome, conditional
        from fxiii.portfolio.simulation import diagnostics, assess
        p = Profile(**presets()[1])
        up, down, missing = Outcome(120., 4., True), Outcome(-20., 4., False), Outcome(None, None, None)
        for rate in (p.large_hit, p.ordinary, p.direction):
            self.assertAlmostEqual(.25*conditional(rate, p.focus, True)+.75*conditional(rate, p.focus, False), rate)
        c = Counter()
        for trial in range(4000):
            u = draws(9, trial, DAY, "USDJPY")
            shared = draws(9, trial, DAY, "common")[0]
            def predict(fact, mode="full"):
                return signal(p, mode, 40., fact, u, shared)
            blind = predict(up, "blind")
            self.assertEqual(blind, predict(down, "blind"))
            self.assertEqual(blind, predict(missing))
            self.assertEqual(predict(up).confidence, predict(down).confidence)
            self.assertFalse(predict(up, "without_transition").alarm)
            self.assertFalse(predict(down, "without_veto").warning)
            assess(c, predict(up), up, 40.)
            assess(c, predict(down), down, 40.)
        r = diagnostics(c)
        for key, target in (("large_accuracy", .7), ("ordinary_accuracy", p.ordinary),
                            ("transition_recall", .7), ("false_alarm", .1),
                            ("loss_amount_avoided", .55), ("profit_amount_missed", .20)):
            self.assertAlmostEqual(r[key], target, delta=.04)
        self.assertGreater(r["high_accuracy"], r["all_accuracy"])
        self.assertIsNone(diagnostics(Counter())["weighted_accuracy"])

    def test_h4_current_prior_and_missing(self):
        from fxiii.portfolio.virtual import Activity, bar
        a = candles(DAY)
        times = a.t-server_day(DAY)
        jump = (times >= NOON) & (times < NOON + 14400)
        tape = np.rec.fromarrays([a.t, a.bl, a.bo + np.where(jump, .05, .009), np.where(jump, 8, 2)],
                                 names="t,bl,bh,ticks")
        def label(t):
            activity = Activity()
            activity.history["USDJPY"].extend([(1., 480)]*30)
            return activity.labels(Session(DAY, {"USDJPY": t}))["USDJPY"]
        self.assertTrue(label(tape))
        self.assertIsNone(label(tape[~jump]))
        tape.ticks[jump] = 2
        self.assertFalse(label(tape))
        self.assertIsNone(bar(Session(DAY, {"USDJPY": a}), "USDJPY", NOON))

    def test_delayed_fills_and_protected_reversal(self):
        from fxiii.portfolio.virtual import View
        clock = FILL+1800

        def submit(b, d, tape, side):
            today = Session(d, {"USDJPY": tape})
            return b.step(today, forecast(d, 0.), today.snapshot(NOON-60, close=True), {},
                          views={"USDJPY": View(side, .9, False, False, 30.*side, "")},
                          reverse=True, fill_second=clock)

        later = next_day(DAY)
        for stopped in (False, True):
            b = Book("virtual", 1, 2_000_000, 0)
            self.assertEqual(submit(b, DAY, candles(DAY), 1)["result"], "paper")
            self.assertEqual(b.position.opened, server_day(DAY)+clock)
            tape = candles(later)
            if stopped:
                tape.bl[tape.t == server_day(later)+FILL+600] = 98.
            result = submit(b, later, tape, -1)
            self.assertEqual(result["intent"]["action"], "reverse")
            self.assertEqual(len(b.trades), 1)
            before = b.summary()
            settled = b.drain_settlements()
            self.assertEqual(b.trades, [])
            self.assertEqual(before, b.summary())
            self.assertFalse(b.drain_settlements())
            if stopped:
                self.assertEqual(settled[0]["reason"], "stop")
                self.assertEqual(result["result"], "interrupted")
                self.assertIsNone(b.position)
            else:
                self.assertEqual(b.position.side, -1)
                self.assertEqual(settled[0]["closed"], b.position.opened)
        tape = candles(DAY)
        b = Book("virtual", 1, 2_000_000, 0)
        self.assertEqual(submit(b, DAY, tape[tape.t != server_day(DAY)+clock], 1)["result"], "missing_fill")
        self.assertIsNone(b.position)

    def test_integrated_replay_matches_controls_and_repeat_prefix(self):
        from unittest.mock import patch
        from fxiii.portfolio.virtual import experiment, presets, FACTORS
        from fxiii.portfolio import ARMS
        from fxiii.portfolio.forecast import Quote
        from fxiii.portfolio.virtual import outcomes
        settings = dict(monthly_service_jpy=100, monthly_limit_jpy=500, annual_goal_percent=50)
        days = [DAY]
        for _ in range(4):
            days.append(next_day(days[-1]))
        plan = dict(policy=settings, coverage={"missing_by_month": {}}, seed=27, start=DAY.isoformat(),
                    capital=3_000_000, last=days[-1].isoformat())
        profile = dict(presets()[1], direction=1., large_hit=1., winner_veto=0., loss_recall=0.)
        sessions = [Session(d, {"USDJPY": candles(d, 100.+i)}) for i, d in enumerate(days)]
        self.assertIsNone(outcomes({"USDJPY": Quote(99., 100.)}, Session(days[1], {}), {})["USDJPY"].move_bp)

        def update(panel, day, quotes, prices):
            panel.last = day
            return forecast(day, 25.)

        def once(cfg=None):
            records = []
            p = plan if cfg is None else dict(plan, virtual_ai=cfg)
            with patch.object(Panel, "update", update):
                report, ledger = run(iter(sessions), p, {}, records.append)
            encode([records, report, ledger])
            return report, ledger, records
        baseline, books, _ = once()
        cfg = experiment([profile], 2, FACTORS, 100)
        report, ledger, records = once(cfg)
        self.assertEqual(baseline["results"], report["results"])
        self.assertTrue(all(ledger[key] == value for key, value in books.items()))
        self.assertEqual((report, ledger, records), once(cfg))
        stats = report["virtual_ai"]
        self.assertFalse(stats["execution"] or stats["dispatch"] or stats["independent"])
        self.assertEqual(stats["days"], {"ready": 4, "right_censored": 1})
        self.assertEqual(stats["system_cost_jpy_month"], 200)
        self.assertEqual(stats["diagnostics"]["B/full"]["all_accuracy"], 1.)
        self.assertEqual(len(stats["results"]), (2+len(FACTORS))*3)
        self.assertEqual(set(stats["full_minus_control"]["B/full/1"]),
                         set(ARMS) | {"B/blind"} | {"B/without_"+x for x in FACTORS})
        self.assertEqual(stats["results"]["B/full/1"]["net_jpy"]["n"], 2)
        trace = [r for r in records if r.get("virtual") == "B/full" and r["trial"] == 0]
        self.assertEqual(trace[0]["fill_second"], FILL+1800)
        self.assertEqual(trace[0]["books"][0]["result"], "paper")
        self.assertEqual(trace[-1]["signals"], {})
        self.assertIsNotNone(ledger["virtual/B/full/1"]["trials"][0]["summary"]["open_position"])
        fewer, first, _ = once(experiment([profile], 1, [], 100))
        self.assertEqual(first["virtual/B/blind/1"]["trials"][0], ledger["virtual/B/blind/1"]["trials"][0])
        self.assertEqual(fewer["virtual_ai"]["results"]["B/full/1"]["net_jpy"]["n"], 1)
        with self.assertRaises(ValueError):
            once(experiment([profile], 1, [], 401))

        # The final move is down. At the preceding decision a pure AI reverses.
        sessions[-1] = Session(days[-1], {"USDJPY": candles(days[-1], 96.)})
        hybrid, ledger, rows = once(experiment([profile], 1, [], 100, ridge_weight=.5))
        h = hybrid["virtual_ai"]
        self.assertEqual(h["results"]["B/daily_ridge/1"]["monthly_cost_jpy"], 100)
        self.assertEqual(h["results"]["B/full/1"]["monthly_cost_jpy"], 200)
        self.assertIn("B/ai_only", h["full_minus_control"]["B/full/1"])
        self.assertIn("B/daily_ridge", h["full_minus_control"]["B/full/1"])
        self.assertNotIn("B/daily_ridge", h["diagnostics"])
        ai = [r for r in rows if r.get("virtual") == "B/ai_only"]
        settled = [t for r in ai for t in r.get("settlements", {}).get("1", [])]
        score = ledger["virtual/B/ai_only/1"]["trials"][0]["summary"]
        self.assertGreater(len(settled), 0)
        self.assertEqual(len(settled), score["closed"])
        self.assertAlmostEqual(sum(t["price_jpy"] for t in settled), score["price_net_closed_jpy"])
        px = [r for r in rows if r.get("virtual") == "B/daily_ridge"]
        combined = [r for r in rows if r.get("virtual") == "B/full"]
        self.assertEqual(ai[0]["fill_second"], px[0]["fill_second"])
        self.assertEqual(px[0]["signals"]["USDJPY"]["expected_bp"], 5.)
        self.assertAlmostEqual(combined[0]["signals"]["USDJPY"]["expected_bp"],
                               .5*ai[0]["signals"]["USDJPY"]["expected_bp"]+2.5)

    def test_combination_does_not_override_veto_or_reverse_a_prediction(self):
        from fxiii.portfolio.virtual import View, integrate
        views = {"USDJPY": View(1, .8, False, False, 15., ""),
                 "EURJPY": View(-1, .8, False, True, -10., "loss_warning")}
        revised = integrate(views, views.keys(), forecast(DAY, -120.), .5, "full")
        self.assertEqual(revised["USDJPY"].abstain, "technical_conflict")
        self.assertEqual(revised["EURJPY"], views["EURJPY"])
        self.assertEqual(integrate(views, views.keys(), forecast(DAY, -120.), .5, "ai_only"), views)


if __name__ == "__main__":
    unittest.main()
