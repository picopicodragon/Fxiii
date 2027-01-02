"""Pinned local research plans. Output is never registered with any trading process."""
from collections import Counter
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import gzip
import json
import os
import re
import sys

from . import ARMS, SYMBOLS, VERSION
from . import prepared
from .account import Book
from .evaluation import Outcomes, paired, score, target
from .forecast import Panel
from .market import FILL, NOON, coverage, sessions, sources

ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Fxiii"
HOME = ROOT / "portfolio"
HISTORY = ROOT / "history"
STRESS = (1, 2, 3)


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf8")


def digest(raw):
    return sha256(raw).hexdigest()


def policy(values):
    keys = {"annual_goal_percent", "monthly_limit_jpy", "monthly_service_jpy"}
    if not isinstance(values, dict) or set(values) != keys:
        raise ValueError("policy fields")
    if not all(type(x) is int and 0 <= x <= 10**9 for x in values.values()):
        raise ValueError("policy integers")
    if not values["annual_goal_percent"] or values["monthly_service_jpy"] > values["monthly_limit_jpy"]:
        raise ValueError("invalid goal or service budget exceeded")
    return values


def read_swaps(raw):
    if raw is None:
        return {}
    rows = csv.reader(raw.decode("utf-8-sig").splitlines(), strict=True)
    if next(rows, []) != ["day", "symbol", "long_jpy", "short_jpy"]:
        raise ValueError("swap schema")
    swaps = {}
    for day, symbol, buy, sell in rows:
        d = date.fromisoformat(day)
        if d.isoformat() != day or d.weekday() >= 5 or symbol not in SYMBOLS or (day, symbol) in swaps:
            raise ValueError("swap key")
        if not all(re.fullmatch(r"-?\d{1,8}(?:\.\d{1,6})?", v) for v in (buy, sell)):
            raise ValueError("swap price")
        swaps[day, symbol] = (buy, sell)
    return swaps


def fingerprint():
    import numpy as np
    import pandas as pd
    package = Path(__file__).resolve().parent
    paths = [*package.glob("*.py"), package.parent / "mt4_bars.py", package.parent / "market_feed.py"]
    return dict(version=VERSION, python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                files={p.name: digest(p.read_text(encoding="utf8").encode()) for p in paths})


def make_plan(home, history, first, start, last, capital, seed, swap_file=None, *, virtual_ai=None):
    if (not first < start < last or (start - first).days < 500
            or any(d.weekday() >= 5 for d in (first, start, last))):
        raise ValueError("weekday bounds with at least 500 calendar days of warmup required")
    if type(capital) is not int or not 0 < capital <= 10**12 or type(seed) is not int:
        raise ValueError("research capital or seed")
    if virtual_ai is not None:
        from .sensitivity import normalize
        virtual_ai = normalize(virtual_ai)
    settings = policy(json.loads((home / "policy.local.json").read_text(encoding="utf-8-sig")))
    monthly = settings["monthly_service_jpy"] + (virtual_ai["monthly_ai_jpy"] if virtual_ai else 0)
    if monthly > settings["monthly_limit_jpy"]:
        raise ValueError("virtual AI budget exceeded")
    if monthly >= capital:
        raise ValueError("cost above starting balance")
    swaps = swap_file.read_bytes() if swap_file else None
    read_swaps(swaps)
    if (history/prepared.HOME/"current").exists():
        files, inventory = prepared.selected(history,first,last,start)
    else:
        files = sources(history, first, last)
        inventory = coverage(files,first,last)
    plan = dict(warmup=first.isoformat(), start=start.isoformat(), last=last.isoformat(),
                capital=capital, seed=seed, policy=settings, stress=STRESS, arms=ARMS,
                claim="Rolling currency forecasts improve net JPY vs cash, trend and shuffled signals.",
                reason="Relative persistence or reversal can differ by horizon and risk.",
                counterexample="Small predicted differences are consumed by crossing and roll.",
                reject="Nonpositive, unclear, missing costs, unresolved path, high drawdown or weak controls.",
                metric="Net JPY and paired 20-weekday block interval vs each control at all costs.",
                learning="Matured non-overlapping five-weekday labels only, rolling update.",
                independent=False, execution=False, dispatch=False,
                sources=files, coverage=inventory, code=fingerprint(),
                swaps=digest(swaps) if swaps is not None else None)
    if virtual_ai is not None:
        plan.update(virtual_ai=virtual_ai,
                    claim="Controlled noisy signals can improve shared-account net JPY over blind and observed controls.",
                    reason="Selective information about direction, activity or losses may pay for delay and crossing.",
                    counterexample="Good hit rates can lose to missed winners, correlated errors and turnover.",
                    reject="Missing quotes, unresolved costs, locks, nonpositive or unclear net and paired deltas.",
                    metric="Paired net JPY, block intervals, drawdown, opportunity costs, achieved skill and ablations.")
    if virtual_ai and "design" in virtual_ai:
        plan.update(claim="Recognizing skilled opportunities and avoiding losses can compensate for weak direction.",
                    counterexample="Observed profit is explained by gaps, fees or an assumed confidence signal.",
                    metric="Paired factorial differences, closed ex-gap and adverse-stop accounts across all fees.",
                    reject="Missed coverage, weak controls, nonpositive stressed results or materially unknown paths.")
        if "gap_policy" in virtual_ai["design"]["base"]:
            plan.update(claim="Sizing and two-sided selection improve stressed JPY without hiding missed gains.",
                        reason="Detecting unprofitable signals can also remove large winners.",
                        counterexample="The advantage vanishes against paired alternatives or gap stress.",
                        learning="Mature weekly price blocks and past next-noon opportunity outcomes only.",
                        metric="Paired net JPY, opportunity loss, avoided loss, coverage, drawdown and turnover.")
    raw = encode(plan)
    key = digest(raw)
    folder = home / key
    folder.mkdir(exist_ok=False)
    if swaps is not None:
        (folder / "swaps.local.csv").write_bytes(swaps)
    (folder / "plan.local.json").write_bytes(raw)
    return key


def verify(home, key):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("plan id")
    folder = home / key
    raw = (folder / "plan.local.json").read_bytes()
    if digest(raw) != key:
        raise ValueError("plan changed")
    plan = json.loads(raw)
    if plan["code"] != fingerprint():
        raise ValueError("implementation or runtime changed")
    if "virtual_ai" in plan:
        from .sensitivity import normalize
        if normalize(plan["virtual_ai"]) != plan["virtual_ai"]:
            raise ValueError("virtual experiment changed")
    settings = policy(json.loads((home / "policy.local.json").read_text(encoding="utf-8-sig")))
    if settings != plan["policy"]:
        raise ValueError("policy changed")
    swaps = None
    if plan["swaps"] is not None:
        swaps = (folder / "swaps.local.csv").read_bytes()
        if digest(swaps) != plan["swaps"]:
            raise ValueError("swap ledger changed")
    return folder, plan, read_swaps(swaps)


def comparison(accounts, seed, missing_months):
    rows, concerns = {}, []
    if missing_months:
        concerns.append("incomplete_source_months")
    for factor in STRESS:
        main = accounts["ridge", factor]
        if not main.trades or main.locked or main.flags or main.position:
            concerns.append("incomplete_or_locked")
        if main.equity <= main.capital:
            concerns.append("nonpositive")
        for other in ARMS[1:]:
            base = accounts[other, factor]
            result = paired(main, base, seed)
            rows[f"{factor}/{other}"] = result
            if base.flags or base.position or result.get("low_jpy", 0) <= 0:
                concerns.append("weak_or_incomplete_control")
    return dict(paired=rows, issues=sorted(set(concerns)),
                decision="withhold" if concerns else "future_replication_needed")


def run(days, plan, swaps, write):
    from .ability import DailyAbility
    ability = DailyAbility()
    panel = Panel(plan["seed"])
    settings = policy(plan["policy"])
    goal = settings["annual_goal_percent"]
    accounts = {(a, k): Book(a, k, plan["capital"], settings["monthly_service_jpy"])
                for a in ARMS for k in STRESS}
    outcomes, states = Outcomes(), Counter()
    available = Counter()
    from .simulation import Suite
    from .virtual import windows
    suite = Suite(plan, STRESS) if "virtual_ai" in plan else None
    from .quality import Quality
    quality = Quality() if suite and suite.enhanced else None
    for session, following in windows(days, suite is not None):
        day = session.day.isoformat()
        quotes = session.snapshot(NOON - 60, close=True)
        prices = getattr(session,"training_prices",{}) if day < plan["start"] else {}
        fc = panel.update(session.day, quotes, prices)
        if quality and day >= plan["start"]:
            quality.observe(session)
        if suite is not None:
            suite.step(session, following, fc, quotes, swaps, write)
        if day < plan["start"]:
            continue
        states[fc.reason] += 1
        available.update(quotes.keys())
        decisions = [book.step(session, fc, quotes, swaps) for book in accounts.values()]
        fill = session.snapshot(FILL)
        outcomes.observe(fill, decisions[0]["alternatives"])
        ability.observe(day, fill, decisions)
        write(dict(day=day, samples=fc.count, last_label=str(fc.latest_end) if fc.latest_end else None,
                   beta=fc.coefficients, state=fc.reason, predicted_bp=fc.predictions,
                   decisions=decisions))
    if not states or panel.last.isoformat() != plan["last"]:
        raise ValueError("incomplete schedule")
    report = dict(version=VERSION, forecast_days=dict(states), objective=target(goal),
                  system_cost_jpy_month=settings["monthly_service_jpy"],
                  budget_remaining_jpy_month=settings["monthly_limit_jpy"]-settings["monthly_service_jpy"],
                  counterfactual=outcomes.report(), capabilities=ability.report(), evidence="exploratory_proxy_quotes",
                  results=[score(b, goal) for b in accounts.values()],
                  quote_days={s: available[s] for s in SYMBOLS}, coverage=plan["coverage"],
                  comparison=comparison(accounts, plan["seed"], plan["coverage"]["missing_by_month"]),
                  independent=False, execution=False, dispatch=False, network_calls=0)
    ledger = {f"{a}/{k}": dict(curve=b.curve, trades=b.trades) for (a, k), b in accounts.items()}
    if suite is not None:
        report["virtual_ai"] = suite.finish(accounts, goal, ledger)
    if quality:
        report["quality"] = quality.report()
    return report, ledger


def replay(home, history, key, progress=None):
    folder, p, swaps = verify(home, key)
    if "design" in p.get("virtual_ai", {}):
        from .sensitivity import batches
        return batches(home, history, key, p, swaps, progress)
    return seal(folder, history, key, p, swaps, progress)


def seal(folder, history, key, p, swaps, progress):
    first, last = map(date.fromisoformat, (p["warmup"], p["last"]))
    result = folder / "result"
    if result.exists():
        raise FileExistsError("result already sealed")
    reader = prepared.sessions if "catalog" in p["coverage"] else sessions
    days = reader(history, p["sources"], first, last, progress)
    with TemporaryDirectory(dir=folder) as work:
        tmp = Path(work)
        audit = tmp / "decisions.local.jsonl.gz"
        with gzip.GzipFile(filename=str(audit), mode="wb", mtime=0) as stream:
            report, ledger = run(days, p, swaps, lambda obj: stream.write(encode(obj) + b"\n"))
        trades = tmp / "ledgers.local.json"
        trades.write_bytes(encode(ledger))
        report.update(plan=key, ledgers=digest(trades.read_bytes()))
        with audit.open("rb") as f:
            from hashlib import file_digest
            report["decisions"] = file_digest(f, "sha256").hexdigest()
        raw = encode(report)
        (tmp / "summary.local.json").write_bytes(raw)
        if "_cells" in p:
            (tmp / "summary.sha256").write_text(digest(raw), encoding="ascii")
        tmp.rename(result)
    return report
