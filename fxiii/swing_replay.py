"""Local, per-symbol shadow paths. Results never feed back into observation selection."""
from bisect import bisect_left
from collections import defaultdict, Counter
import gzip

from . import linked_market as m, linked_study as previous, mt4_bars as mt
from . import swing_market as sm, history_volume as hv, opportunity_replay as op

AXES = ("base", "target", "stop", "both")


def record(stats, name, path, opened, control=None):
    z = stats[name]
    z["total"] += 1
    if not path or path[1] is None:
        z[path[2] if path else "missing"] += 1
        return
    end, y, reason, gaps = path
    z.update(n=1, net=y, wins=int(y > 0), minutes=(end-opened)/60, loss=min(y, 0),
             overnight=int(mt.broker_time(end)//86400 != mt.broker_time(opened)//86400),
             touched=int(bool(gaps)), stops=int(reason == "stop"))
    if control and control[1] is not None:
        z.update(pairs=1, delta=y-control[1], worse=int(y < control[1]))


def recovery(stats, tape, ctx, index, base, side, width, fee, name, emit):
    z = stats[name]
    stopped, loss = base[:2]
    if tape.extend and stopped+2*sm.WAIT > tape.times[-1]+60 and tape.limit(index) == len(tape.rows):
        return False
    z.update(n=1, loss=loss)
    event = tape.track(index, stopped, side, width, fee)
    z[event["status"]] += 1
    if "at" in event:
        at = event["at"]
        z.update(delay=(at-stopped)/60, before=event["before"])
        frames = [ctx.frame(tf, at) for tf in ("M15", "H4", "D1")]
        event["state"] = [(f.p*side, f.v) if f else None for f in frames]
        for minutes, (net, best, worst, again, goal) in event["post"].items():
            keys = [name+"/"+str(minutes)]
            if minutes in (240, 1440):
                keys.append(keys[0]+"/"+str(event["state"]))
            for key in keys:
                stats[key].update(n=1, net=net, delta=net-loss, wins=int(net > 0),
                                  best=best, worst=worst, again=int(again), paid=int(best >= 0),
                                  target=int(goal), back_loss=int(again and net <= 0),
                                  rebound=int(again and net > 0))
    retry = sm.reentry(ctx, tape, index, stopped, side, width, fee)
    if retry:
        z["confirmed"] += 1
        event["retry"] = retry
        if tape.extend and retry[2] and retry[2].reason == "boundary":
            return False
        if retry[2] and retry[2].end:
            y = retry[2].bp
            z.update(retried=1, extra=y, stress_extra=y-2*fee,
                     combined=loss+y, positive=int(loss+y > 0),
                     retry_stop=int(retry[2].reason == "stop"), delayed_win=int(y > 0))
        else:
            z["retry_unresolved"] += 1
    elif tape.times[tape.limit(index)-1]+60 < stopped+sm.WAIT:
        z["retry_censored"] += 1
    emit([name, tape.times[index], side, base, event])
    return True


def timing(frames):
    """Structural swing first. A smaller intraday thesis has its own exit scale."""
    w, d, h, a, q, f = (frames[k] for k in ("W1", "D1", "H4", "H1", "M15", "M5"))
    if not all((h, a, q, f)) or not q.p or q.p != f.p:
        return []
    side = q.p
    result = []
    if d and w and d.p == h.p == side and w.p != -side and (a.p == -side or a.prev_p == -side):
        result.append(("swing", side, h.atr))
    if a.p == side and q.v == 1 and h.p != -side:
        result.append(("day", side, a.atr))
    return result


def observation(tape, ctx, row, cfg, seen, stats, emit, final):
    at, fill = row["at"], row["fill"]
    mark, fx, atr, offers = row["inputs"]
    if not fill:
        stats["clock"]["no_fill"] += 1
        missing = m.Outcome(None, None, "unfilled", 0)
        opts = {}
        frames = {k: m.Frame(*v) if v else None for k, v in row["frames"].items()}
        for style, side, width in timing(frames):
            opts[style] = (side, max(atr, width), missing, missing)
        for name, side, scale, flow in offers:
            if name not in cfg["arms"]:
                continue
            center, family = name.split("/")
            arm = cfg["arms"][name]
            risk = {"scale": scale, "flow": flow, "double": 2*atr}[arm]
            opts[name+":base"] = (side, atr, missing, missing)
            opts[name+":"+arm] = (side, risk, missing, missing)
            if sm.confirm(ctx, at, center, family, side, mark, fee=cfg["fee"], seen=seen) == at:
                opts["filter/"+name] = opts[name+":"+arm]
            if name == "H4/pullback":
                for axis in AXES:
                    opts["factor/"+axis] = (side, scale if axis in ("stop", "both") else atr, missing, missing)
        return (at, mark, fx, None, opts, {})
    opened, price, _ = fill
    index = bisect_left(tape.times, opened)
    if index >= len(tape.times) or tape.rows[index][:2] != (opened, price):
        raise ValueError("anchor_price")
    fee = cfg["fee"]
    frames = {k: m.Frame(*v) if v else None for k, v in row["frames"].items()}
    paths = row["outcomes"]
    options, trials = {}, {}
    cache = {}

    def run(side, risk, target, j=index, turn=False):
        k = (side, risk, target, j, turn)
        if k not in cache:
            cache[k] = sm.bracket(tape, j, side, risk, target, fee, ctx if turn else None)
        return cache[k]

    def option(key, center, side, risk, path):
        solo = paths[str(-frames[center].p)]
        options[key] = (side, risk, path, solo)

    for side in (-1, 1):
        base = paths[str(side)]
        record(stats, "anchor", base, opened)
        if final and base[2] == "stop":
            kind = "early" if base[0]-opened <= 900 else "late"
            if not recovery(stats, tape, ctx, index, base, side, atr, fee, kind, emit):
                raise Extend
    for style, side, width in timing(frames):
        risk = max(width, atr)
        path = run(side, risk, 1.5*risk)
        record(stats, style, path, opened, paths[str(side)])
        option(style, "H4" if style == "swing" else "H1", side, risk, path)
        if final and path.reason == "stop":
            if not recovery(stats, tape, ctx, index, path, side, risk, fee, style+"_stop", emit):
                raise Extend

    if "D1/pullback" in {o[0] for o in offers}:
        side = frames["D1"].p
        week = mt.bucket(mt.broker_time(at), 7*mt.DAY)
        day = mt.bucket(mt.broker_time(at), mt.DAY)
        path = paths["D1/pullback:flow"]
        for key, stamp in (("all", at), ("first_week", week), ("first_day", day)):
            if seen.get((key, side)) != stamp:
                record(stats, "cluster/"+key, path, opened)
                record(stats, "cluster/"+key+"/"+str(mt.datetime.fromtimestamp(day, mt.timezone.utc).year),
                       path, opened)
                seen[key, side] = stamp
        record(stats, "cluster_week/"+str(week), path, opened)
    for name, side, scale, flow in offers:
        center, family = name.split("/")
        if family in ("price", "solo"):
            continue
        base = paths[str(side)]
        arm = cfg["arms"][name]
        old = paths[name+":"+arm]
        risk = {"scale": scale, "flow": flow, "double": 2*atr}[arm]
        option(name+":base", center, side, atr, base)
        option(name+":"+arm, center, side, risk, old)
        if name == "H4/pullback":
            for axis in AXES:
                stop = scale if axis in ("stop", "both") else atr
                goal = scale if axis in ("target", "both") else atr
                path = run(side, stop, 1.5*goal)
                record(stats, "factor/"+axis, path, opened, base)
                if base[2] == "stop" and base[0]-opened <= 900:
                    record(stats, "factor_early/"+axis, path, opened, base)
                option("factor/"+axis, center, side, stop, path)

        t = sm.confirm(ctx, at, center, family, side, mark, fee, seen)
        wait_bars = {"climax": 1, "failure": 1, "pullback": 3, "bottom": 3}.get(family, 0)
        if t != at and wait_bars:
            sec = mt.SECONDS[m.FRAMES[m.FRAMES.index(center)-1]]
            until = t or at+sec*wait_bars
            last = tape.times[tape.limit(index)-1]+60
            if last < until:
                stats["trial/"+name].update(total=1, missing=1, censored=1)
                trials[name] = (None, None, None, None)
                continue
        j = index if t == at else tape.next_open(index, t) if t else None
        new = changed = None
        if j is not None:
            new = run(side, atr, 1.5*atr, j)
            if t == at:
                changed = old
                option("filter/"+name, center, side, risk, old)
            elif arm == "flow":
                lower = m.FRAMES[m.FRAMES.index(center)-1]
                changed = tape.replay(j, side, risk, fee,
                    lambda end: (ctx.frame(lower, end), ctx.frame(center, end)))
                if tape.extend and changed.reason == "boundary":
                    raise Extend
            else:
                changed = run(side, risk, 1.5*risk, j)
        trials[name] = (t, tape.times[j] if j is not None else None, new, changed)
        z = stats["trial/"+name]
        z.update(total=1, confirmed=int(bool(t)), entered=int(j is not None))
        if base[1] is None or (t and (not new or new[1] is None or changed[1] is None)):
            z["missing"] += 1
            continue
        y, v = (new[1], changed[1]) if t else (0., 0.)
        diff = v-base[1]
        z.update(n=1, baseline=base[1], net=v, fixed=y, delta=diff,
                 wins=int(v > 0), closed=int(bool(t)), missed=max(0., base[1]) if not t else 0.,
                 saved=min(0., base[1]) if not t else 0.)
        if old[1] is not None:
            z.update(common=1, versus_old=v-old[1])
        if base[2] == "stop" and base[0]-opened <= 900:
            z.update(early=1, worse=int(diff < 0))
        server = mt.broker_time(at)
        for axis in ("week/"+str(mt.bucket(server, 7*mt.DAY)), "hour/"+str(server//3600%24)):
            stats[axis+"/"+name].update(n=1, net=v, delta=diff)
    h, a, q = (frames[k] for k in ("H4", "H1", "M15"))
    if h and a and q and h.p and h.p == q.p and a.v is not None:
        typical = ctx.typical("H1", at, activity=False)
        if typical:
            p = h.p
            base = run(p, atr, 1.5*atr)
            room = typical*(1+.25*a.v)
            for rule, side, target, turn in (
                    ("price", p, typical, False), ("width", p, room, False),
                    ("turn", p, room, True), ("direction", -p if a.v < 0 else p, room, True)):
                if target*10000 <= mark*fee:
                    stats["volume/"+rule]["pass"] += 1
                    continue
                path = run(side, atr, target, turn=turn)
                record(stats, "volume/"+rule, path, opened, base)
                if rule == "turn" and path.reason == "turn":
                    record(stats, "volume/held", run(side, atr, target), opened, path)
    if tape.extend and any(r.reason == "boundary" for r in cache.values()):
        raise Extend
    return (at, mark, fx, fill, options, trials)


class Extend(Exception):
    """Retry an incomplete observation with more data, never force a time exit."""

def replay(source, stage, phase, symbol, cfg):
    months = cfg["months"][phase]
    finish = mt.period_range(months[-1])[1]
    final = phase == "validation"
    cutoff = mt.utc_time(finish)-(0 if final else cfg["embargo"]*3600)
    stats = defaultdict(Counter)
    seen = {}
    dest = stage/phase
    anchors = iter(op.records(source/phase/(symbol+".paths.gz")))
    row = next(anchors, None)
    with mt.reader(cfg["dataset"], symbol) as db, gzip.open(dest/(symbol+".gz"), "wb", 1) as out, \
            gzip.open(dest/(symbol+".events.gz"), "wb", 1) as events:
        hv.attach(db, hv.manifest(cfg["volume"], cfg["dataset"]), symbol)
        for month in months:
            start, stop = mt.period_range(month)
            limit = min(finish, stop+10*mt.DAY)
            while row and mt.broker_time(row["at"]) < stop:
                ctx = sm.Context(db, start, limit)
                tape = sm.Tape([(t-60, o, h, l, c) for t,o,h,l,c in db.execute(
                    "SELECT closed,o,h,l,c FROM M1 WHERE t>=? AND t<? AND closed<=? ORDER BY t",
                    (start, limit, cutoff))])
                tape.extend = limit < finish
                while row and mt.broker_time(row["at"]) < stop:
                    if mt.broker_time(row["at"]) < start or row["at"] >= cutoff:
                        raise ValueError("phase_clock")
                    pending = defaultdict(Counter)
                    state, traces = seen.copy(), []
                    try:
                        data = observation(tape, ctx, row, cfg, state, pending, traces.append, final)
                    except Extend:
                        if limit == finish:
                            raise
                        limit = min(finish, limit+30*mt.DAY)
                        break
                    seen = state
                    for k, v in pending.items():
                        stats[k].update(v)
                    for event in traces:
                        previous.write(events, event)
                    if data:
                        previous.write(out, data)
                    stats["clock"]["hours"] += 1
                    row = next(anchors, None)
                ctx.read.cache_clear()
                del ctx.read, ctx, tape
        if row:
            raise ValueError("phase_overrun")
    with gzip.open(dest/(symbol+".stats.gz"), "wb", 1) as out:
        previous.write(out, stats)
    return phase, symbol, stats["clock"]["hours"]
