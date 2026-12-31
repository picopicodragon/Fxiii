"""Paper-only label generation. Never use the observed label to schedule a decision."""
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache

from . import linked_market as m, swing_market as sm, mt4_bars as mt, market_feed
from . import event_rules as rules


class Stats:
    def __init__(self, fee):
        self.fee = fee
        self.values = defaultdict(Counter)
        self.weeks = defaultdict(Counter)

    def add(self, key, at, path, control=None):
        z = self.values[key]
        z["signals"] += 1
        if not path or path[1] is None:
            z["missing"] += 1
            return
        y = path[1]
        z["n"] += 1
        z["net"] += y
        z["wins"] += y > 0
        z["negative"] += min(0.,y)
        z["stress"] += y-2*self.fee
        z["gap"] += bool(path[3])
        if control and control[1] is not None:
            z["pairs"] += 1
            z["delta"] += y-control[1]
        self.weeks[key][mt.bucket(mt.broker_time(at),7*mt.DAY)] += y


def entry(tape, at):
    j = bisect_left(tape.times, at+60)
    if (0 < j < len(tape.times) and tape.times[j] == at+60 and tape.times[j-1] == at
            and open_session(at) and open_session(at+60)):
        return j
    return None


def arm_path(tape, ctx, j, side, atr, scale, arm, tf, fee):
    width = max(atr,min(6*atr,scale))
    if arm == "flow":
        lower = m.FRAMES[m.FRAMES.index(tf)-1]
        lo, mid = ctx.frame(lower,tape.times[j]-60), ctx.frame(tf,tape.times[j]-60)
        hi = ctx.frame(m.FRAMES[m.FRAMES.index(tf)+1],tape.times[j]-60)
        if lo and mid and hi:
            width = max(atr, width*(1.25 if mid.v == lo.v == 1 else .85 if mid.v == hi.v == -1 else 1.))
        return tape.replay(j,side,width,fee,lambda t:(ctx.frame(lower,t),ctx.frame(tf,t)))
    if arm == "double":
        width = 2*atr
    return sm.bracket(tape,j,side,width,1.5*width,fee)


def trial(tape, ctx, stats, state, cfg, at, tf, rows, atr, j, sides, emit, pending):
    lo, mid, hi = rows
    fee = stats.fee
    for family, side in sides.items():
        name = tf+"/"+family
        arm = cfg["arms"][name]
        key = "trial/"+name
        z = stats.values[key]
        z["origins"] += 1
        when = rules.confirmation(ctx,tf,family,side,at,lo,mid,hi,state,fee)
        if when and tf in ("H1","H4","D1"):
            # Release at confirmation only. No trading outcomes or fill flags in this queue.
            pending.setdefault(when,{})[name] = (name,side,max(atr,mid[0].atr))
        if when is False or j is None:
            z["unknown"] += 1
            continue
        k = j if when == at else entry(tape,when) if when else None
        if when and (k is None or k >= tape.limit(j)):
            z["unknown"] += 1
            continue
        if when:
            if state.get(("fill",name)) == when:
                z["duplicates"] += 1
                continue
            state["fill",name] = when
        old = arm_path(tape,ctx,j,side,atr,mid[0].atr,arm,tf,fee)
        stats.add("parent/"+name,at,old)
        if when:
            path = old if j == k else arm_path(tape,ctx,k,side,atr,mid[0].atr,arm,tf,fee)
            stats.add(key,when,path,old)
            if tf in ("H4","D1","H1"):
                emit((name,at,when,side,path))
        elif old.bp is not None:
            z["skipped"] += 1
            z["forgone"] += max(0.,old.bp)
            z["saved"] -= min(0.,old.bp)
        if name == "D1/climax":
            # Original high/low failure independent of the new half-body requirement.
            b = ctx.tables["H4"].get(mt.broker_time(at))
            if not b or b.closed != at+14400:
                continue
            held = b.low >= mid[1].low if side > 0 else b.high <= mid[1].high
            if not held or not mid[1].low < b.close < mid[1].high:
                continue
            k = entry(tape,b.closed)
            if k is None or k >= tape.limit(j):
                stats.values["daily/first"]["missing"] += 1
                continue
            trail = arm_path(tape,ctx,k,side,atr,mid[0].atr,"flow",tf,fee)
            fixed = sm.bracket(tape,k,side,atr,1.5*atr,fee)
            stats.add("daily/first",b.closed,trail,fixed)
            stats.add("daily/fixed",b.closed,fixed)
            emit(("unique",at,b.closed,side,trail))


@lru_cache(maxsize=65536)
def open_session(t):
    return market_feed.expected_session(t) == "open"


def extension(tape, ctx, j, side, width, fee, base):
    """First half-width M5 progress with confirmed H1 expansion. Never resurrect a close."""
    price = tape.rows[j][1]
    t = (tape.times[j]//300+1)*300
    while base.end and t < base.end:
        f = ctx.bar("M5", t)
        if f and f.closed == t and side*(f.close-price) >= width/2:
            a = ctx.get("H1",mt.broker_time(t),t)
            if a and a[0].v == 1 and (a[1].high>a[2].high if side>0 else a[1].low<a[2].low):
                return sm.bracket(tape,j,side,width,3*width,fee)
        t += 300
    return base


def management(tape, ctx, stats, at, j, side, path, rows, width):
    """Causal shadow alternatives on the same entry. No timed liquidation."""
    stats.add("hold/full",at,path)
    server = mt.broker_time(at)
    friday = (server//mt.DAY+3)%7 == 4
    density = tape.times[j-1]-tape.times[j-60] > 59*60
    group = "thin" if density else "regular"
    stats.add("density/"+group,at,path)
    if not path.end:
        return
    price = tape.rows[j][1]
    last = bisect_left(tape.times,path.end,j)
    stats.values["hold/calendar"].update(n=1,elapsed=(path.end-tape.times[j])/60,
        observed=last-j, gap=int(bool(path.gap)), rolls=mt.broker_time(path.end)//mt.DAY-server//mt.DAY)
    stats.add("hold/friday" if friday else "hold/weekday",at,path)
    cut = path
    t = mt.bucket(server,14400)+14400
    while True:
        try:
            closed = mt.utc_time(t)
        except ValueError:
            t += 14400
            continue
        if closed+60 >= path.end:
            break
        h = ctx.frame("H4",closed)
        if h and h.p == -side:
            k = entry(tape,closed)
            if k is not None and k < last:
                gain = side*(tape.rows[k][1]-price)*10000/price-stats.fee
                cut = m.Outcome(closed+60,gain,"review",0)
                break
        t += 14400
    stats.add("hold/review",at,cut,path)
    stats.add("hold/half",at,cut._replace(bp=(cut.bp+path.bp)/2),path)
    for q in range(bisect_left(tape.holes,j+1),len(tape.holes)):
        i = tape.holes[q]
        if i >= last:
            break
        if tape.gaps[i]:
            z = stats.values["gap/"+group]
            left = side*(tape.rows[i-1][4]-price)
            right = side*(tape.rows[i][1]-price)
            z.update(n=1, jump=(right-left)*10000/price,
                     left_stop=int(left <= -width),right_stop=int(right <= -width))
            break
    main, daily = rows["H4"], rows["D1"]
    border = min(x.low for x in main[1:]) if side > 0 else max(x.high for x in main[1:])
    risk = side*(rows["M5"][1].close-border)
    target = side*((daily[1].high if side>0 else daily[1].low)-rows["M5"][1].close)
    if risk > 0 and target > risk+stats.fee*price/10000:
        stop = side*(price-border)
        room = target-side*(price-rows["M5"][1].close)
        if min(stop,room)>0:
            stats.add("structure/fixed",at,sm.bracket(tape,j,side,stop,room,stats.fee),path)
            stats.add("structure/flow",at,tape.replay(j,side,stop,stats.fee,
                lambda t:(ctx.frame("H1",t),ctx.frame("H4",t))),path)


def recover(tape,ctx,stats,event,emit):
    """Prior stopped anchors only, including failures. Recovery fields never enter the first decision."""
    name, opened, side, base, detail = event
    z = stats.values["recovery"]
    z["origins"] += 1
    z[detail["status"]] += 1
    if detail["status"] != "hit":
        return
    i = bisect_left(tape.times,opened)
    if i == len(tape.times) or tape.times[i]!=opened:
        raise ValueError("recovery_anchor")
    price = tape.rows[i][1]
    start = detail["at"]
    limit = tape.limit(i)
    end = min(base[0]+sm.WAIT,tape.times[limit-1]+60)
    # Exclude the touch bar. A second dip must be visible before the confirmation bar.
    t = (start//900+1)*900
    cursor = bisect_left(tape.times,start)
    low = 0.
    tries = set()
    while t <= end and len(tries)<2:
        stop = bisect_left(tape.times,t,cursor,limit)
        q = ctx.get("M15",mt.broker_time(t),t)
        h = ctx.get("H1",mt.broker_time(t),t)
        if q and h and q[1].closed == t and side*(q[1].close-price)>0 and h[0].atr>0:
            risk = h[0].atr
            room = side*((h[1].high if side>0 else h[1].low)-q[1].close)
            for k,ok in (("second",-risk/4<=low<0 and q[0].v == -1),
                         ("shadow",room*10000>3*stats.fee*q[1].close and h[0].p==side)):
                if not ok or k in tries:
                    continue
                tries.add(k)
                j = entry(tape,t)
                if j is None or j>=limit:
                    stats.values[k]["unfilled"] += 1
                    continue
                path = sm.bracket(tape,j,side,risk,1.5*risk,stats.fee)
                stats.add(k,t,path)
                emit((k,opened,t,side,path))
                if path.end:
                    stat = stats.values[k]
                    stat.update(combined=base[1]+path.bp, recovered=int(base[1]+path.bp>0))
                    if k == "shadow":
                        fixed = sum(max(b[2],a[4])-min(b[3],a[4])
                                    for a,b in zip(tape.rows[i-16:i-2],tape.rows[i-15:i-1]))/14 if i>=16 else 0.
                        if fixed>0:
                            old = sm.bracket(tape,j,side,fixed,1.5*fixed,stats.fee)
                            stats.add("shadow/narrow",t,old,path)
        if "second" not in tries:
            for n in range(cursor,stop):
                low = min(low,side*(tape.rows[n][3 if side>0 else 2]-price))
        cursor = stop
        t += 900
