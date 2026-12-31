"""Per-symbol stream of closed observations, paper fills and independent counterfactuals."""
from bisect import bisect_left
from collections import deque
import gzip
from math import log

from . import event_rules as rules, event_paths as paths, event_clock as clock
from . import linked_market as m, linked_study as prev, mt4_bars as mt
from . import swing_market as sm, history_volume as hv, opportunity_replay as op


def alternatives(tape,ctx,stats,at,server,rows,j,atr,released):
    """Pair the two directions with identical stop, target and cost."""
    fee = stats.fee
    items = []
    for style, side, risk in (*rules.setup(rows), *released):
        width = max(risk,atr)
        paths_by_side = {s:sm.bracket(tape,j,s,width,1.5*width,fee) if j is not None else None
                         for s in (side,-side)}
        path = paths_by_side[side]
        opposite = paths_by_side[-side]
        h = rows["H1"][0] if rows["H1"] else None
        state = (int(bool(rows["W1"] and rows["W1"][0].p==side)),
                 h.v if h else None, int(width*10000 >= tape.rows[bisect_left(tape.times,at)-1][4]*fee*10))
        items.append((style,side,width,state,path,opposite))
        stats.add("all/"+style,at,path,opposite)
        if j is None:
            continue
        if style=="swing" and server%3600==0 and rows["M5"]:
            paths.management(tape,ctx,stats,at,j,side,path,rows,width)
        if style=="day" and h.v == -1:
            usual = rules.seasonal(ctx,"H1",server,lambda b:b.ticks)
            body = rules.seasonal(ctx,"H1",server,rules.body)
            if usual and body is not None:
                label = str(int(rows["H1"][1].ticks < usual))+str(int(rules.body(rows["H1"][1]) > body))
                for n,v in (("keep",path),("reverse",opposite)):
                    stats.add("fall/"+label+"/"+n,at,v)
                    stats.add("fall/"+n,at,v)
    if server%3600==0 and j is not None and all(rows[x] for x in ("H1","H4","D1")):
        signal = m.signals(*(rows[k][0] for k in ("H1","H4","D1"))).get("pullback")
        if signal:
            base = sm.bracket(tape,j,signal,atr,1.5*atr,fee)
            alt = paths.extension(tape,ctx,j,signal,atr,fee,base)
            stats.add("extend/base",at,base)
            stats.add("extend/target",at,alt,base)
            if base != alt and base.bp is not None and alt.bp is not None:
                stats.values["extend/target"].update(changed=1,lost=int(base.bp>0>=alt.bp))
    return items


def observe(tape,ctx,stats,state,cfg,start,stop,emit,record):
    # Rolling TR uses only minutes ending no later than the decision.
    left = bisect_left(tape.times,mt.utc_time(start)-60)
    right = bisect_left(tape.times,mt.utc_time(stop)-60)
    ranges = deque(maxlen=14)
    rows = {}
    for i in range(max(1,left-14),right):
        t,_,high,low,price = tape.rows[i]
        prev_close = tape.rows[i-1][4]
        ranges.append(max(high,prev_close)-min(low,prev_close))
        if i < left or i<59 or t-tape.times[i-59] > 64*60 or len(ranges)<14:
            continue
        at = t+60
        server = mt.broker_time(at)
        if at >= tape.cutoff or not paths.open_session(at):
            continue
        atr = sum(ranges)/14
        if atr <= 0:
            continue
        if not rows or at != rows["time"]+60 or server%300 == 0:
            for tf in m.FRAMES[1:]:
                rows[tf] = ctx.get(tf,server,at)
        rows["time"] = at
        j = i+2 if i+2 < len(tape.times) and tape.times[i+1]==at and tape.times[i+2]==at+60 else None
        if j is not None and not paths.open_session(at+60):
            j = None
        pending = state.setdefault("pending",{})
        for n,tf in enumerate(m.CENTERS,1):
            lt = m.FRAMES[n-1]
            step = mt.SECONDS[lt]
            if server%step:
                break
            mid,hi = rows[tf],rows[m.FRAMES[n+1]]
            if not mid or not hi or not mid[0].p or mid[0].v is None or hi[0].v is None:
                continue
            lo = ctx.get(lt,server,at) if n==1 else rows[lt]
            if not lo or lo[1].closed!=at or lo[0].v is None:
                continue
            signals = m.signals(lo[0],mid[0],hi[0])
            sides = rules.fresh(state,tf,mid[1].closed,at,signals,step)
            if sides:
                paths.trial(tape,ctx,stats,state,cfg,at,tf,(lo,mid,hi),atr,j,sides,emit,pending)
        if server%300 == 0:
            fast = rows["M5"]
            jump = boundary = False
            if fast and fast[1].closed == at:
                jump = clock.shock(fast[1].ticks,fast[2].ticks)
                boundary = clock.breakout(price,fast[2].high,fast[2].low)
            released = pending.pop(at,{}).values()
            for expired in [t0 for t0 in pending if t0<at]:
                del pending[expired]
            opts = alternatives(tape,ctx,stats,at,server,rows,j,atr,released)
            fill = tape.rows[j][1] if j is not None else None
            record((at,price,10000*log(price/tape.rows[i-59][1]),jump,boundary,fill,opts))
            stats.values["clock"]["rows"] += 1


def replay(source, stage, phase, symbol, cfg):
    months = cfg["months"][phase]
    first, finish = mt.period_range(months[0])[0], mt.period_range(months[-1])[1]
    cutoff = mt.utc_time(finish)-(0 if phase=="validation" else cfg["embargo"]*3600)
    stats = paths.Stats(cfg["fee"])
    state = {}
    dest = stage/phase
    old = (x for x in op.records(source/phase/(symbol+".events.gz")) if x[0]=="early")
    event = next(old,None)
    with mt.reader(cfg["dataset"],symbol) as db, gzip.open(dest/(symbol+".gz"),"wb",1) as out, \
            gzip.open(dest/(symbol+".audit.gz"),"wb",1) as events:
        hv.attach(db,hv.manifest(cfg["volume"],cfg["dataset"]),symbol)
        tape = sm.Tape([(t-60,o,h,l,c) for t,o,h,l,c in db.execute(
            "SELECT closed,o,h,l,c FROM M1 WHERE t>=? AND t<? AND closed<=? ORDER BY t",
            (first,finish,cutoff))])
        tape.cutoff = cutoff
        tape.holes = sorted(tape.gaps)
        def emit(r):
            prev.write(events,r)
        def record(r):
            prev.write(out,r)
        for month in months:
            start,stop = mt.period_range(month)
            ctx = rules.Context(db,start,min(finish,stop+5*mt.DAY))
            observe(tape,ctx,stats,state,cfg,start,stop,emit,record)
            while event and mt.broker_time(event[1]) < stop:
                paths.recover(tape,ctx,stats,event,emit)
                event = next(old,None)
            ctx.release()
        if event:
            raise ValueError("late_anchor")
    with gzip.open(dest/(symbol+".stats.gz"),"wb",1) as out:
        prev.write(out,(stats.values,stats.weeks))
    return phase,symbol,stats.values["clock"]["rows"]
