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


class CapacityStudy(unittest.TestCase):
    def test_levels_pairs_and_size_preview(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from fxiii.portfolio.__main__ import main
        from fxiii.portfolio.sensitivity import template, expand, configuration
        design = template()
        cfg = configuration(design, 96)
        self.assertGreater(cfg["batches"], 1)
        self.assertLessEqual(cfg["batch_size"]*96*4, 4096)
        with TemporaryDirectory() as name:
            f = Path(name)/"design.json"
            f.write_bytes(encode(design))
            out = StringIO()
            with redirect_stdout(out):
                main(["sensitivity-size", str(f), "--repeats", "96"])
            self.assertEqual(json.loads(out.getvalue())["virtual_accounts"], cfg["cells"]*96*12)
        design.update(levels={"direction": [.5, .55], "recognition": [0., 1.]},
                      crosses=[["recognition", "direction"]])
        cells = expand(design)
        self.assertEqual(len(cells), 6)
        self.assertEqual(cells, expand(json.loads(encode(design))))
        for changes in (dict(levels={"leak":[True]}, crosses=[]),
                        dict(levels={"direction":[.7,.7]}, crosses=[]),
                        dict(levels={"delay_minutes":[5.5]}, crosses=[]),
                        dict(levels={"fusion":["unknown"]}, crosses=[]),
                        dict(min_priced=0), dict(crosses=[["direction","bad"]]),
                        dict(crosses=[["direction","recognition"],["recognition","direction"]])):
            with self.assertRaises(ValueError):
                configuration({**design, **changes}, 96)
        with self.assertRaises(ValueError):
            configuration(design, None)

    def test_recognition_changes_reporting_only_and_alternative_fusion(self):
        from dataclasses import replace
        from fxiii.portfolio.virtual import Profile, presets, Outcome, signal, draws, View, integrate
        p = Profile(**presets()[1])
        blind = replace(p, recognition=0.)
        diff = 0
        for i in range(500):
            u = draws(100, i, DAY, "USDJPY")
            args = ("full", 40., Outcome(-30., 2., True), u, .41)
            a, b = signal(p, *args), signal(blind, *args)
            self.assertEqual((a.side, a.warning, a.alarm), (b.side, b.warning, b.alarm))
            diff += a.confidence != b.confidence
        self.assertGreater(diff, 100)
        v = {"USDJPY":View(1, .8, True, False, 10., "")}
        fc = forecast(DAY, -20.)
        def revised(method):
            return integrate(v, v.keys(), fc, .5, "full", method)["USDJPY"]
        self.assertEqual(revised("blend").expected_bp, 3.)
        self.assertEqual(revised("confirm").abstain, "technical_conflict")
        self.assertEqual(revised("attenuate").expected_bp, 5.)
        self.assertEqual(integrate(v,v.keys(),fc,0., "full","confirm"),v)
        self.assertLess(integrate({},v.keys(),fc,0., "daily_ridge")["USDJPY"].expected_bp, 0.)
        self.assertEqual(integrate({}, {}, forecast(DAY, 0.), .5, "full"), {})

    def test_confidence_interaction_missing_and_frontier(self):
        from fxiii.portfolio.sensitivity import expand, effects, template, frontier, analyze
        design = template()
        design.update(levels={"direction":[.5], "recognition":[0.]},
                      crosses=[["direction", "recognition"]])
        cells = expand(design)
        ref, a, b, both = cells
        numbers = {ref:[1.,1.], a:[2.,2.], b:[3.,None], both:[9.,9.]}
        changes = effects(cells, numbers)
        self.assertEqual(changes[both]["delta_jpy"]["median"], 5.)
        self.assertEqual(changes[both]["delta_jpy"]["missing"], 1)
        self.assertEqual(frontier(cells, list(cells)), [both])
        self.assertEqual(frontier(cells, [ref,a,b]), [a,b])
        for n,c in cells.items():
            c["costs"] = {"1":{"vectors":{k:numbers[n] for k in ("full","gap_stop","closed_ex_gap")},
                               "full":{"net_jpy":{"n":2,"missing":0,"median":1.}},
                               "reasons":[] if n == a else ["counterexample"]}}
        report = analyze(cells, (1,), design)
        self.assertEqual(report["screened_frontier"], [a])
        self.assertTrue(report["single_axis_limits"]["direction"]["nonmonotone"])

    def test_gap_stop_both_directions_respects_worse_reopening(self):
        for side in (1,-1):
            def settle(charged, n, mid):
                b = Book("virtual", 1, 1_000_000, 0, gap_stop=charged)
                b.position = Position("USDJPY", side, 1000, 100., 100.-side, server_day(DAY), 100000.)
                b.guard(Session(DAY, {"USDJPY":candles(DAY,mid)[n:]}), 0, NOON)
                return b.drain_settlements()
            self.assertFalse(settle(True, 5, 100.))
            normal, = settle(False, 6, 100.)
            stressed, = settle(True, 6, 100.)
            self.assertEqual(normal["reason"], "gap")
            self.assertEqual(stressed["closed"], normal["closed"])
            self.assertLess(stressed["net_jpy"], normal["net_jpy"])
            self.assertLess(stressed["net_jpy"], -1000)
            self.assertEqual(settle(False, 6, 100.-side*2), settle(True, 6, 100.-side*2))

    def test_sensitivity_plan_replay_resume_and_sealing(self):
        import json
        from unittest.mock import patch
        from fxiii.portfolio.sensitivity import template, configuration
        settings = dict(monthly_service_jpy=10, monthly_limit_jpy=100, annual_goal_percent=50)
        design = template()
        design.update(levels={"direction":[.5,.55], "delay_minutes":[0,5,10,20,30,40]},
                      crosses=[["direction","delay_minutes"]])
        cfg = configuration(design, 2, 30)
        self.assertEqual(cfg["batches"], 2)
        dates = [DAY]
        for _ in range(3):
            dates.append(next_day(dates[-1]))
        def update(panel, day, quotes, prices):
            panel.last = day
            return forecast(day, 25.)
        def market(*args):
            for i,d in enumerate(dates):
                tape = candles(d,100.+i)
                yield Session(d, {"USDJPY":tape[6:] if i==1 else tape})
        def interrupt(text):
            if text.startswith("batch 2/"):
                raise InterruptedError()
        with TemporaryDirectory() as name, patch.object(Panel, "update", update), \
                patch("fxiii.portfolio.study.sessions", side_effect=market) as replayed, \
                patch("fxiii.portfolio.study.sources",return_value=[]), \
                patch("fxiii.portfolio.study.coverage",return_value={"missing_by_month":{}}):
            home = Path(name)
            (home/"policy.local.json").write_bytes(encode(settings))
            args = home, home, date(2022,1,3), DAY, dates[-1], 1000000, 29
            with self.assertRaises(ValueError):
                make_plan(*args,virtual_ai=configuration(design, 2, 91))
            key = make_plan(*args, virtual_ai=cfg)
            with self.assertRaises(InterruptedError):
                replay(home,home,key,interrupt)
            self.assertEqual(replayed.call_count,1)
            folder, = (home/key/"parts").iterdir()
            archive = folder/"result"/"decisions.local.jsonl.gz"
            original = archive.read_bytes()
            archive.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "damaged batch"):
                replay(home,home,key)
            archive.write_bytes(original)
            report = replay(home,home,key)
            self.assertEqual(replayed.call_count,2)
            self.assertEqual(report,json.loads((home/key/"result"/"summary.local.json").read_bytes()))
            self.assertEqual(len(report["cells"]),18)
            self.assertEqual(report["last_common_day"],dates[-1].isoformat())
            self.assertEqual(report["effects"]["1"]["full"]["S0017"]["order"],2)
            self.assertFalse(report["execution"] or report["dispatch"] or report["independent"])
            self.assertFalse(report["network_calls"])
            self.assertEqual(len(report["parts"]),2)
            for cell in report["cells"].values():
                self.assertEqual(set(cell["costs"]),{"1","2","3"})
                self.assertEqual(cell["costs"]["1"]["full"]["net_jpy"]["n"],2)
            with self.assertRaises(FileExistsError):
                replay(home,home,key)

    def test_screen_is_not_just_positive_terminal_profit(self):
        from fxiii.portfolio.sensitivity import assess_cell, template
        def sample(pnl):
            return dict(scenario_net_jpy=pnl, unpriced_days=0, limitations={}, open_position=None,
                        gap_closed=1, gap_net_jpy=30, closed_ex_gap_jpy=1., closed=2,
                        locked=False, awaiting_conversion=False)
        rows = {m:[sample(x),sample(x)] for m,x in (
            ("full",10),("gap_stop",5),("blind",-1),("daily_ridge",1))}
        self.assertEqual(assess_cell(rows, template())["reasons"],[])
        rows["gap_stop"][0]["scenario_net_jpy"] = -100
        rows["daily_ridge"][1]["scenario_net_jpy"] = None
        rows["full"][1]["closed_ex_gap_jpy"] = -1.
        r = assess_cell(rows, template())
        self.assertIn("gap_stop_profit",r["reasons"])
        self.assertIn("daily_ridge_control",r["reasons"])
        self.assertIn("closed_ex_gap_nonpositive",r["reasons"])


class DecisionReplay(unittest.TestCase):
    def rules(self, **changes):
        return dict(dict(gap_policy="evidence",sizing="fixed",alert="warning",ranking="expected"),**changes)

    def book(self, side=1, gap_stop=False, **changes):
        b = Book("virtual",1,1_000_000,0,rules=self.rules(**changes),gap_stop=gap_stop)
        b.position = Position("USDJPY",side,1000,100.,100.-side,server_day(DAY),100000.)
        return b

    def missing(self, n=6, high=100.1, low=99.9):
        tape = candles(DAY)
        hints = np.rec.fromarrays([tape.t[:n],np.full(n,low),np.full(n,high)],
                                  names="t,low,high")
        return Session(DAY,{"USDJPY":tape[n:]},{"USDJPY":hints})

    def test_bid_only_has_no_execution_and_cannot_clear_short(self):
        from fxiii.portfolio.quality import Quality
        session = self.missing()
        self.assertIsNone(session.at("USDJPY",session.grid[0]))
        audit = Quality()
        audit.observe(session)
        report = audit.report()
        counts = report["by_symbol"]["USDJPY"]
        self.assertEqual((counts["bid_only"],counts["longest"],counts["extended_windows"]),(6,6,1))
        self.assertEqual(report["closed_per_pair"]+report["scheduled_per_pair"],1440)
        self.assertEqual(report["by_server_hour"]["USDJPY/00"]["bid_only"],6)
        long = self.book()
        long.guard(session,0,NOON)
        self.assertIsNotNone(long.position)
        self.assertEqual(long.counts["bid_stop_clear"],6)
        for b in (self.book(-1),self.book(1,gap_stop=True),self.book(1,gap_policy="liquidate")):
            b.guard(session,0,NOON)
            self.assertEqual(b.trades[0]["closed"],session.grid[6])
            self.assertEqual(b.trades[0]["reason"],"gap")
        for side in (1,-1):
            b = self.book(side)
            evidence = self.missing(high=102.,low=98.)
            b.guard(evidence,0,NOON)
            self.assertEqual(b.trades[0]["due"],"bid_stop")
            self.assertLess(b.trades[0]["net_jpy"],-1000)
            self.assertEqual(b.trades[0]["closed"],session.grid[6])

    def test_open_gap_is_prefix_causal_across_noon_and_delay(self):
        tape = candles(DAY)
        zero = server_day(DAY)
        tape = tape[(tape.t < zero+NOON-4*60) | (tape.t >= zero+NOON+2*60)]
        s = Session(DAY,{"USDJPY":tape})
        b = self.book()
        b.guard(s,0,NOON)
        self.assertFalse(b.position.due)
        b.guard(s,NOON,FILL)
        self.assertFalse(b.position.due)
        b.guard(s,FILL,FILL+60)
        self.assertEqual(b.position.due,"gap")
        self.assertFalse(b.trades)
        b.guard(s,FILL+60,86400)
        self.assertEqual(b.trades[0]["closed"],zero+NOON+2*60)
        b = self.book(gap_policy="hold")
        b.guard(s,0,86400)
        self.assertTrue(b.flags["unresolved_hold"])
        self.assertIsNotNone(b.position)
        tape.bl[tape.t == zero+NOON+3*60] = 98.
        b = self.book(gap_policy="hold")
        b.guard(Session(DAY,{"USDJPY":tape}),0,86400)
        self.assertEqual(b.trades[0]["reason"],"stop")

    def test_auxiliary_mark_never_repairs_official_terminal_or_conversion(self):
        from fxiii.portfolio.quality import stale_mark
        tape = candles(DAY)
        b = self.book()
        b.position.symbol = "NZDUSD"
        for n,expect in [(2,2),(5,5),(6,None)]:
            s = Session(DAY,{"NZDUSD":tape[:-1],"USDJPY":tape[:-n]})
            aux = stale_mark(b,s)
            self.assertEqual(aux["age_minutes"] if aux else None,expect)
            self.assertIsNone(b.mark(s.snapshot(86040, close=True)))
        b.position.due = "gap"
        self.assertIsNone(stale_mark(b,Session(DAY,{"NZDUSD":tape,"USDJPY":tape})))

    def test_prepared_price_only_and_conflicting_rows_remain_separate(self):
        from fxiii.mt4_bars import utc_time
        from fxiii.portfolio.prepared import load
        import json
        a = np.zeros(3,dtype=[("t","i8"),("utc","i8"),("src","i8"),("price","f8",4),
                              ("bid","f8",4),("ask","f8",4),("ambiguous","?"),
                              ("valid","?"),("bad","i8"),("n","i8")])
        a["t"] = trading_minutes(DAY)[:3]
        a["utc"] = [utc_time(int(t)) for t in a["t"]]
        a["src"] = 202404090010 + np.arange(3)
        a["price"] = [100,102,98,100]
        a["ambiguous"][1] = True
        a["bid"][2] = a["price"][2]
        a["ask"][2] = a["bid"][2]+.01
        a["n"][2] = 1
        a["valid"][2] = True
        with TemporaryDirectory() as folder:
            path = Path(folder)
            meta = json.dumps(dict(symbol="USDJPY",execution=False,month="202404"))
            np.savez(path/"sample.npz",M1=a,meta=meta)
            item = ("USDJPY","202404","sample.npz",None)
            row,quotes,_,hints = load(path,item,evidence=True)
            self.assertEqual(row,load(path,item)[0])
            self.assertEqual((len(quotes),len(hints)),(1,2))
            self.assertEqual(hints["low"][0],98)
            self.assertTrue(np.isnan(hints["low"][1]))

    def test_shadow_alternative_veto_and_unfilled_have_separate_denominators(self):
        from fxiii.portfolio.alternatives import Comparisons
        from fxiii.portfolio.virtual import View
        from fxiii.portfolio.forecast import next_day
        d = next_day(DAY)
        today = Session(DAY,{s:candles(DAY) for s in ("EURJPY","USDJPY","GBPJPY")})
        tomorrow = Session(d,{s:candles(d,mid) for s,mid in
                              (("EURJPY",101.),("USDJPY",102.),("GBPJPY",99.))})
        views = {s:View(1,.8,False,s=="GBPJPY",edge,"loss_warning" if s=="GBPJPY" else "")
                 for s,edge in (("EURJPY",40.),("USDJPY",30.),("GBPJPY",35.))}
        b = Book("virtual",1,1_000_000,0,rules=self.rules())
        fills = today.snapshot(FILL)
        decision = b.step(today,forecast(DAY,20.),today.snapshot(NOON-60,True),{},views=views)
        original = b.summary()
        tracker = Comparisons()
        pair = tracker.observe(decision,today,tomorrow,fills,FILL,1,{},self.rules())
        self.assertEqual(b.summary(),original)
        self.assertEqual(pair["policy"]["symbol"],"EURJPY")
        self.assertEqual(pair["alternative"]["symbol"],"USDJPY")
        self.assertEqual(pair["rejected"]["symbol"],"GBPJPY")
        self.assertTrue(pair["alternative"]["reserve"])
        self.assertGreater(pair["alternative"]["net_jpy"],pair["policy"]["net_jpy"])
        self.assertLess(pair["rejected"]["net_jpy"],0)
        self.assertEqual(tracker.report()["entry/alternative"]["alternative_better"],1)
        self.assertEqual(tracker.report()["entry/loss_warning"]["assumed_swap"],1)
        del fills["USDJPY"]
        pair = tracker.observe(decision,today,tomorrow,fills,FILL,1,{},self.rules())
        self.assertEqual(pair["alternative"]["status"],"missing_fill")
        self.assertNotIn("net_jpy",pair["alternative"])
        self.assertEqual(tracker.report()["entry/alternative"]["not_comparable"],1)

    @staticmethod
    def cross_day(length=6, tail=100.):
        # Two independent intermediate currencies with one inverse leg.
        times = trading_minutes(DAY)
        grid = times[10:10+length]
        tables = {s:candles(DAY,100.) for s in ANCHORS}
        for s,mid in (("USDCHF",1.),("EURUSD",1.)):
            a = candles(DAY,mid)
            for field in ("bo","bc","bl"):
                a[field] = mid-.00005
            for field in ("ao","ac","ah"):
                a[field] = mid+.00005
            tables[s] = a
        for s in ("EURAUD","AUDCHF","GBPCHF","EURGBP"):
            tables[s] = candles(DAY,1.)
        tables["USDJPY"] = tables["USDJPY"][~np.isin(times,grid)]
        tables["EURJPY"].bl[times > grid[-1]] = tail
        return Session(DAY,tables)

    def test_indirect_evidence_is_bounded_and_never_fills(self):
        from fxiii.portfolio.quality import Quality
        from fxiii.portfolio.triangles import bounds
        s = self.cross_day()
        bounds_low, bounds_high = bounds(s,"USDJPY",int(s.grid[10]))
        self.assertLess(bounds_low,100.)
        self.assertGreater(bounds_high,100.)
        self.assertIsNone(s.at("USDJPY",s.grid[10]))
        q = Quality()
        q.observe(s)
        self.assertEqual(q.report()["by_symbol"]["USDJPY"]["cross_supported_windows"],1)
        for side in (1,-1):
            for policy,held in (("evidence",False),("corroborated",True)):
                b = self.book(side,gap_policy=policy)
                b.guard(s,0,NOON)
                self.assertEqual(b.position is not None,held)
                self.assertEqual(bool(b.flags["indirect_support"]),held)
            b = self.book(side,gap_policy="corroborated")
            b.position.stop = 100.-side*.015
            b.guard(s,0,NOON)
            self.assertEqual(b.trades[0]["reason"],"gap")
        for length in (15,16):
            b = self.book(gap_policy="corroborated")
            b.guard(self.cross_day(length),0,NOON)
            self.assertEqual(b.position is not None, length == 15)

    def test_missing_leg_divergence_and_future_data(self):
        for case in ("missing","disagreement","later"):
            s = self.cross_day(tail=75.)
            if case == "missing":
                del s.tables["USDCHF"]
                s.tables["AUDNZD"] = candles(DAY,1.)
            if case == "disagreement":
                s.tables["EURJPY"] = candles(DAY,110.)
            b = self.book(gap_policy="corroborated")
            b.guard(s,0,int(s.grid[16]-s.zero))
            self.assertFalse(b.trades)
            self.assertEqual(bool(b.position.due),case != "later")

    def test_quality_inventory_is_not_a_replay(self):
        import json
        from unittest.mock import patch
        from fxiii.portfolio.quality import inventory
        with TemporaryDirectory() as folder, \
                patch("fxiii.portfolio.prepared.selected",return_value=([],{"catalog":"example"})), \
                patch("fxiii.portfolio.prepared.sessions",return_value=[self.missing()]), \
                patch("fxiii.portfolio.study.run",side_effect=AssertionError("unexpected replay")):
            root = Path(folder)
            key = inventory(root,root,DAY,DAY)
            report = json.loads((root/"quality"/(key+".local.json")).read_bytes())
            self.assertFalse(report["simulation"] or report["execution"] or report["network_calls"])
            q = report["quality"]
            self.assertEqual(q["last_synchronous_age_minutes"]["USDJPY"],0)
            self.assertIsNone(q["last_synchronous_age_minutes"]["NZDUSD"])
            self.assertEqual(q["by_symbol"]["USDJPY"]["extended_bid_complete"],1)
            self.assertEqual(q["by_symbol"]["USDJPY"]["extended_minutes"],6)
            self.assertEqual(q["by_server_hour"]["USDJPY/00"]["extended_starts"],1)
            with self.assertRaises(ValueError):
                inventory(root,root,next_day(DAY),DAY)

    def test_open_day_without_quotes_is_not_misreported_as_closed(self):
        from fxiii.portfolio.quality import Quality
        q = Quality()
        q.observe(Session(DAY,{}))
        q.observe(Session(date(2027,1,1),{}))
        report = q.report()
        self.assertEqual(report["by_symbol"]["EURJPY"]["extended_market_silent"],1)
        self.assertEqual(report["by_symbol"]["EURJPY"]["sessions"],1)
        self.assertEqual(report["by_symbol"]["EURJPY"]["unpriced_end"],1)
        self.assertEqual(report["scheduled_per_pair"],len(trading_minutes(DAY)))

    def test_joint_design_seals_market_groups_and_private_reports(self):
        from unittest.mock import patch
        from fxiii.portfolio.sensitivity import decision_template, configuration
        d = decision_template()
        d.update(levels=dict(alert=["dual"],ranking=["payoff"]),crosses=[["ranking","alert"]])
        d["base"].update(direction=1.,large_hit=1.,loss_recall=0.,winner_veto=0.,
                         sizing="adaptive",network=0.,ridge_weight=0.)
        dates = [DAY]
        for _ in range(12):
            dates.append(next_day(dates[-1]))
        def update(panel,day,quotes,prices):
            panel.last = day
            return forecast(day,25.)
        def market(*args):
            for j,day in enumerate(dates):
                yield Session(day,{s:candles(day,100.+j*.05) for s in ANCHORS})
        with TemporaryDirectory() as folder, patch.object(Panel,"update",update), \
                patch("fxiii.portfolio.study.sessions",side_effect=market), \
                patch("fxiii.portfolio.study.sources",return_value=[]), \
                patch("fxiii.portfolio.study.coverage",return_value={"missing_by_month":{}}):
            root = Path(folder)
            (root/"policy.local.json").write_bytes(encode(dict(
                monthly_service_jpy=0,monthly_limit_jpy=5000,annual_goal_percent=100)))
            key = make_plan(root,root,date(2022,1,3),DAY,dates[-1],1_000_000,37,
                            virtual_ai=configuration(d,2))
            result = replay(root,root,key)
            self.assertEqual(len(result["cells"]),4)
            self.assertEqual(result["quality"]["by_symbol"]["USDJPY"]["quoted"],
                             sum(len(trading_minutes(day)) for day in dates))
            rec = result["cells"]["S0003"]["costs"]["1"]
            study = rec["full"]["study"]
            self.assertGreater(study["skill"]["counts"]["scored"],32)
            self.assertTrue(study["paired_candidates"])
            self.assertTrue(study["risk"]["totals"]["exposed_days"])
            self.assertFalse(rec["fully_observed"])
            self.assertFalse(result["fully_observed_screened"])
            self.assertFalse(result["execution"] or result["network_calls"] or result["dispatch"])

if __name__ == "__main__":
    unittest.main()
