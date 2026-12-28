"""Prospective tick activity, verified history and paired volume controls."""
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from statistics import mean, median
import math
import sqlite3

from .derived import volume, relative, universe
from .market_feed import gap_ok
from .journal import canonical

SCHEMA = """
CREATE TABLE IF NOT EXISTS bars(
 symbol TEXT,frame TEXT,offset INTEGER,t INTEGER,o REAL,h REAL,l REAL,c REAL,v INTEGER,
 seen REAL,conflict INTEGER DEFAULT 0,PRIMARY KEY(symbol,frame,offset,t));
CREATE TABLE IF NOT EXISTS trials(
 symbol TEXT,frame TEXT,closed REAL,book TEXT,basis TEXT,side INTEGER,accepted INTEGER,
 started REAL,bid REAL,ask REAL,due REAL,exit_at REAL,net REAL,stress REAL,
 PRIMARY KEY(symbol,frame,closed,book));
CREATE INDEX IF NOT EXISTS due_idx ON trials(due) WHERE exit_at IS NULL;
CREATE TABLE IF NOT EXISTS features(
 symbol TEXT,frame TEXT,closed REAL,observed REAL,data TEXT,PRIMARY KEY(symbol,frame,closed));
"""


def history(db,symbol,frame,offset,bars,now):
    sec=relative.FRAMES[frame]
    key=(symbol,frame,offset)
    db.executemany("""INSERT INTO bars VALUES(?,?,?,?,?,?,?,?,?,?,0)
        ON CONFLICT(symbol,frame,offset,t) DO UPDATE SET conflict=1
        WHERE bars.o!=excluded.o OR bars.h!=excluded.h OR bars.l!=excluded.l
           OR bars.c!=excluded.c OR bars.v!=excluded.v""",
        [(*key,b["t"],b["o"],b["h"],b["l"],b["c"],b["v"],now)
         for b in bars if volume.valid(b) and b["t"]+sec-offset<=now])
    rows=db.execute("""SELECT t,o,h,l,c,v,conflict FROM bars WHERE symbol=? AND frame=?
        AND offset=? AND seen<=? ORDER BY t DESC LIMIT 160""",(*key,now))
    result=[]
    for row in rows:
        if row["conflict"] or (result and not gap_ok(row["t"],result[-1]["t"],sec,offset)):
            break
        result.append({k:row[k] for k in ("t","o","h","l","c","v")})
    if not result:
        return None
    origin=result[0]["t"]+sec-offset
    if not 0<=now-origin<sec:
        return None
    return dict(origin=origin,offset_seconds=offset,bars=result[::-1])


def activity(db,symbol,frame,series,now):
    bars=series["bars"][-9:]
    if len(bars)<9 or min(b["v"] for b in bars)<=0:
        return None
    adjusted=[]
    for b in bars:
        previous=db.execute("""SELECT v FROM bars WHERE symbol=? AND frame=? AND offset=?
            AND t IN (?,?,?,?,?,?,?,?) AND seen<=? AND v>0 AND conflict=0""",
            (symbol,frame,series["offset_seconds"],*(b["t"]-604800*i for i in range(1,9)),now)).fetchall()
        if len(previous)<3:
            break
        adjusted.append(b["v"]/median(r[0] for r in previous))
    seasonal=len(adjusted)==9
    values=adjusted if seasonal else [b["v"] for b in bars]
    trend=mean(values[-3:])/mean(values[-6:-3])-1
    prior=mean(values[-6:-3])/mean(values[:3])-1
    return dict(trend=trend,prior_trend=prior,acceleration=trend-prior,
                level=values[-1]/median(values[:-1]),seasonal=seasonal)


def peer_activity(activities,symbol):
    groups=defaultdict(list)
    own=activities.get(symbol)
    if not own:
        return None
    for peer,a in activities.items():
        if peer!=symbol and a and a["seasonal"]==own["seasonal"]:
            for c in (peer[:3],peer[3:]):
                groups[c].append(a["trend"])
    a,b=groups[symbol[:3]],groups[symbol[3:]]
    if min(len(a),len(b))<2:
        return None
    return dict(trend=(mean(a)+mean(b))/2,base=mean(a),quote=mean(b),seasonal=own["seasonal"])


@lru_cache(maxsize=4096)
def fit(edges):
    return universe.scores(dict(edges))


def gap(panel,symbol,n,lag=0):
    def window(bars):
        return bars[-n-1-lag:len(bars)-lag]
    target=window(panel[symbol])
    if len(target)!=n+1:
        return None
    grid=[b["t"] for b in target]
    edges=[]
    for peer,bars in panel.items():
        seq=window(bars)
        if peer!=symbol and [b["t"] for b in seq]==grid:
            edges.append((peer,10000*math.log(seq[-1]["c"]/seq[0]["c"])))
    scores=fit(tuple(sorted(edges)))
    a,b=symbol[:3],symbol[3:]
    return scores[a]-scores[b] if a in scores and b in scores else None


def relative_features(panels,frame,s):
    panel=panels[frame]
    bars=panel[s][-13:]
    if len(bars)<13:
        return None
    g,p,m=gap(panel,s,4),gap(panel,s,4,4),gap(panel,s,12)
    if None in (g,p,m):
        return None
    moves=[10000*math.log(b["c"]/a["c"]) for a,b in zip(bars,bars[1:])]
    upper=relative.UPPER.get(frame)
    other=panels.get(upper,{})
    up=None
    if s in other and other[s][-1]["t"]+relative.FRAMES[upper]<=bars[-1]["t"]+relative.FRAMES[frame]:
        up=gap(other,s,4)
    actual=sum(moves[-4:])
    return dict(gap=g,prior=p,medium=m,actual=actual,residual=g-actual,
                scale=max(1,median(map(abs,moves))*4),last_move=moves[-1],upper=up)


def evaluate(db,frames,quotes,now):
    panels=defaultdict(dict)
    activities=defaultdict(dict)
    result=defaultdict(dict)
    for symbol,series in frames.items():
        for frame,r in series.items():
            panels[frame][symbol]=r["bars"]
            activities[frame][symbol]=activity(db,symbol,frame,r,now)
    for frame,data in panels.items():
        tf=volume.FRAMES[frame]
        for s,bars in data.items():
            r=frames[s][frame]
            closed=r["origin"]
            v=activities[frame][s]
            ca=peer_activity(activities[frame],s)
            metrics=volume.metrics(bars,tf,r["offset_seconds"],now) if bars[-1]["v"] else None
            if metrics and tf<1440:
                # Intraday windows of 160 bars cannot cover even five M5 sessions.
                t=bars[-1]["t"]
                slots=[row[0] for row in db.execute("""SELECT v FROM bars
                    WHERE symbol=? AND frame=? AND offset=? AND t IN (""" +
                    ",".join("?" for _ in range(30)) + """) AND seen<=? AND conflict=0 AND v>0
                    ORDER BY t DESC LIMIT 20""",
                    (s,frame,r["offset_seconds"],*(t-86400*i for i in range(1,31)),now))]
                metrics.update(session_count=len(slots),
                    vol_session_ratio=bars[-1]["v"]/median(slots) if len(slots)>=5 else None)
            x=relative_features(panels,frame,s)
            info=dict(activity=v,currency_activity=ca,metrics=metrics,relative=x,origin=closed)
            result[s][frame]=info
            db.execute("INSERT OR IGNORE INTO features VALUES(?,?,?,?,?)",(s,frame,closed,now,canonical(info)))
            q=quotes[s]
            if not (0<=now-q["quote_at"]<=60 and closed<=q["quote_at"] and now-closed<=300):
                continue
            bid,ask=q["bid"],q["ask"]
            spread=20000*(ask-bid)/(ask+bid)
            signals=[]
            if metrics:
                for book in volume.FAMILIES:
                    if book=="V_FUTURES_OI":
                        continue
                    side=volume.signal(book,metrics,{})
                    if side:
                        signals.append((book,side,True,"direct",volume.horizon(tf)*3600))
                if metrics["direction"]:
                    signals.append(("PRICE_MOMENTUM",metrics["direction"],True,"price",volume.horizon(tf)*3600))
            if x:
                for book,side,passed in relative.choices(x,v,ca,spread):
                    basis="price" if book in relative.FAMILIES[-4:] else (
                        "missing" if passed is None else "seasonal" if v["seasonal"] else "raw")
                    signals.append((book,side,passed,basis,min(86400,max(3600,4*tf*60))))
            for book,side,passed,basis,hold in signals:
                db.execute("""INSERT OR IGNORE INTO trials VALUES(?,?,?,?,?,?,?,?,?,?,?,NULL,NULL,NULL)""",
                           (s,frame,closed,book,basis,side,passed,now,bid,ask,now+hold))
    return result


def summary(rows):
    out={}
    for f,r in rows.items():
        if f not in ("M15","H1") or not r["activity"]:
            continue
        values={**r["activity"],"peer_trend":(r["currency_activity"] or {}).get("trend")}
        for k in ("vol_ratio","vol_rank","vol_mfi","vol_obv_norm","vol_vwap_bp"):
            values[k]=(r["metrics"] or {}).get(k)
        out[f]={k:round(v,5) if type(v) is float else v for k,v in values.items()}
    return out


def refresh(path,quotes,snapshot):
    now=snapshot["at"]
    offset=snapshot["offset"]
    frames={}
    with closing(sqlite3.connect(path)) as db,db:
        db.row_factory=sqlite3.Row
        db.executescript(SCHEMA)
        for s,q in quotes.items():
            series={}
            for f,bars in q["history"].items():
                r=history(db,s,f,offset,bars,now)
                if r:
                    series[f]=r
            if "M15" in series:
                bars=volume.aggregate30(series["M15"]["bars"],offset)
                half=history(db,s,"M30",offset,bars,now) if bars else None
                if half:
                    series["M30"]=half
            frames[s]=series
            t=q["quote_at"]
            if 0<=now-t<=60:
                db.execute("""UPDATE trials SET exit_at=?,
                    net=10000*CASE WHEN side=1 THEN ?/ask-1 ELSE 1-?/bid END,
                    stress=10000*(CASE WHEN side=1 THEN ?/ask-1 ELSE 1-?/bid END
                           -((ask-bid)+?)/(bid+ask))
                    WHERE exit_at IS NULL AND symbol=? AND due BETWEEN ? AND ?""",
                    (t,q["bid"],q["ask"],q["bid"],q["ask"],q["ask"]-q["bid"],s,now-120,t))
        result=evaluate(db,frames,quotes,now)
        stats=[dict(r) for r in db.execute("""SELECT book,frame,basis,accepted,count(*) n,count(net) settled,
            avg(net) bp,avg(stress) stress_bp,sum(exit_at IS NULL AND due<?) missing
            FROM trials GROUP BY book,frame,basis,accepted ORDER BY frame,book,basis,accepted""",(now-120,))]
        return frames,result,dict(pairs=len(frames),trials=stats,
            activity={s:round(d["M15"]["activity"]["level"],3) for s,d in result.items()
                      if d.get("M15",{}).get("activity")})
