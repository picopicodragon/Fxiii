"""Weekly clusters, train-only selection and one-slot paper controls."""
from collections import Counter, defaultdict
import gzip
from heapq import merge
from itertools import groupby
from math import sqrt

from . import linked_study as prev, linked_policy as lp, mt4_bars as mt, opportunity_replay as op
from .swing_replay import AXES


def hours(folder, symbols):
    def stream(s):
        for at, mark, fx, fill, opts, _ in op.records(folder/(s+".gz")):
            yield at, s, mark, fx, fill, opts
    for at, rows in groupby(merge(*(stream(s) for s in sorted(symbols))), key=lambda x:x[0]):
        yield at, list(rows)


def lower(values):
    n = len(values)
    if n < 12:
        return None
    mean = sum(values)/n
    return mean-2*sqrt(sum((x-mean)**2 for x in values)/n/(n-1))


def estimate(groups):
    # First average repeated pair/direction observations. Then give each week one vote.
    currencies = sorted({c for _, s, _ in groups for c in (s[:3], s[3:])})
    results = []
    for omit in [None]+currencies:
        samples = defaultdict(list)
        for (week, s, side), (n, y, diff) in groups.items():
            if omit and omit in (s[:3], s[3:]):
                continue
            samples[week].append((y/n, diff/n))
        if not samples:
            return None
        years = defaultdict(list)
        for w, rows in samples.items():
            year = mt.datetime.fromtimestamp(w+3*mt.DAY, mt.timezone.utc).year
            years[year].append(tuple(sum(col)/len(rows) for col in zip(*rows)))
        halves = sorted(years)
        if len(halves) < 2:
            return None
        for period in (halves[:len(halves)//2], halves[len(halves)//2:]):
            data = [r for k in period for r in years[k]]
            bounds = [lower(col) for col in zip(*data)]
            if None in bounds:
                return None
            results.append(bounds)
    return dict(net=min(x[0] for x in results), advantage=min(x[1] for x in results))


def fit(folder, symbols):
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0., 0.]))
    for at, rows in hours(folder, symbols):
        week = mt.bucket(mt.broker_time(at), 7*mt.DAY)
        for _, symbol, _, _, _, opts in rows:
            for name, (side, _, path, solo) in opts.items():
                if path[1] is None or solo[1] is None:
                    continue
                z = groups[name][week, symbol, side]
                z[0] += 1
                z[1] += path[1]
                z[2] += path[1]-solo[1]
    return {k: estimate(g) for k, g in groups.items()}


def choose(options, model, switch):
    """Only projected attributes enter ranking. Prefer eligible swing over day."""
    choices, ranks = {}, {}
    for o in options:
        k = o.key
        if k.startswith("factor/"):
            choices.setdefault(k, o)
            continue
        bound = model.get(k)
        if k in ("swing", "day"):
            methods = ["structural", k]
        else:
            methods = ["research"]
            if k.endswith(":base"):
                methods.append("fixed")
        if bound and min(bound.values()) > switch:
            if k in ("swing", "day"):
                methods.append("primary")
            else:
                methods.append("alternative")
        for mode in methods:
            if not bound and mode in ("research", "fixed"):
                continue
            rank = (int(k == "swing"), min(bound.values()) if bound else -1e9)
            if mode not in ranks or rank > ranks[mode]:
                ranks[mode], choices[mode] = rank, o
    return choices


def score(folder, symbols, cfg, phase, model):
    stats = defaultdict(Counter)
    for s in symbols:
        for k, z in next(op.records(folder/(s+".stats.gz"))).items():
            stats[k].update(z)
    results = {k: z for k, z in stats.items() if not k.startswith("week/")}
    for k, z in results.items():
        if k.startswith("trial/"):
            weeks = [v for name, v in stats.items() if name.startswith("week/") and name.endswith("/"+k[6:])]
            z["weeks"] = len(weeks)
            z["ex_best"] = z["net"]-max((w["net"] for w in weeks), default=0.)
    scores = [v["net"] for k,v in stats.items() if k.startswith("cluster_week/") and v["n"]]
    if scores:
        results["cluster/all"].update(weeks=len(scores), ex_best=sum(scores)-max(scores))
    if model is None:
        return dict(stats=results)
    fee, switch = cfg["fee"], cfg["switch"]
    end = mt.utc_time(mt.period_range(cfg["months"][phase][-1])[1])
    methods = ["primary","swing","day","structural","alternative","research","fixed","weekly"]
    methods += ["factor/"+k for k in AXES]
    accounts = {k: lp.Account(cfg["initial"], fee, switch) for k in methods}
    counts = {k: lp.Results(fee) for k in methods}
    deltas = defaultdict(Counter)
    last, seen = {}, set()
    mix = defaultdict(Counter)
    with gzip.open(folder/"decisions.gz","wb",1) as log:
        for at, rows in hours(folder, symbols):
            day = mt.broker_time(at)//mt.DAY
            week = mt.bucket(day*mt.DAY, 7*mt.DAY)
            opts, data = [], {}
            for _, s, mark, fx, fill, items in rows:
                for k, (side, risk, path, solo) in items.items():
                    o = lp.Option(s, side, k, risk, mark, fx)
                    opts.append(o)
                    data[o] = (fill, path, solo)
            picks = choose(opts, model, switch)
            if "structural" in picks:
                o = picks["structural"]
                group = (week, o.symbol, o.side)
                if group not in seen:
                    picks["weekly"] = o
                    seen.add(group)
            decisions = {}
            for k in methods:
                o = picks.get(k)
                fill = path = None
                if o:
                    fill, path, solo = data[o]
                    extra = switch if last.get(k) not in (None, o.key) else 0.
                    last[k] = o.key
                    counts[k].add(day, o.symbol, path, fill[0] if fill else None, extra)
                    mix[k][o.key] += 1
                    if path[1] is not None and solo[1] is not None:
                        lp.difference(deltas[k], path[1]-extra, solo[1])
                        if path != solo:
                            lp.difference(deltas[k+"/changed"], path[1]-extra, solo[1])
                    if k in ("research", "structural") and ("alternative" if k=="research" else "primary") not in picks:
                        lp.difference(deltas[k+"/pass"], 0., path[1]-extra if path[1] is not None else None)
                status = accounts[k].step(at, o, fill, path)
                decisions[k] = (o.symbol, o.key, o.side, status) if o else status
            prev.write(log, [at, decisions])
    return dict(stats=results, methods={k: v.report() for k,v in counts.items()},
                accounts={k: v.report(end) for k,v in accounts.items()}, mix=mix, contrasts=deltas)
