"""Prospective research only. No order interfaces or historical replay scheduler."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3
import time

from . import strategy_lab as lab
from .market_feed import expected_session

t=lab.t
SCHEMA="""
CREATE TABLE IF NOT EXISTS strategies(id TEXT PRIMARY KEY, config TEXT, registered REAL);
CREATE TABLE IF NOT EXISTS sources(id TEXT, run TEXT, registered REAL, digest TEXT, PRIMARY KEY(id,run));
CREATE TABLE IF NOT EXISTS windows(hour INTEGER PRIMARY KEY, known REAL, state TEXT, symbols INTEGER);
CREATE TABLE IF NOT EXISTS paths(hour INTEGER, id TEXT, legs TEXT, status TEXT, net REAL,
 stress REAL, settled REAL, PRIMARY KEY(hour,id));
CREATE INDEX IF NOT EXISTS pending_paths ON paths(status,hour);
"""
PROBES=[(signal,regime,-1,policy,"fixed",6,2,3,30)
        for signal in lab.GRID["signal"] for regime,policy in (("trend","strength"),("range","contrarian"))]+[lab.BASE]


def identity(x):
    lab.check(dict(zip(lab.GRID,x,strict=True)))
    return sha256(lab.encode(["M1-v1",x]).encode()).hexdigest()


def register(db,x,now,source,digest=None):
    key=identity(x)
    db.execute("INSERT OR IGNORE INTO strategies VALUES(?,?,?)",(key,lab.encode(x),now))
    db.execute("INSERT OR IGNORE INTO sources VALUES(?,?,?,?)",(key,source,now,digest))
    return key


def connect(root):
    db=sqlite3.connect(root/"research-link.sqlite3",timeout=2)
    db.executescript(SCHEMA)
    return db


def publish(root,run,report):
    if report["status"]!="needs_tick_and_forward_confirmation":
        return
    x=report["chosen"]
    if not any(v["config"]==x and v["status"]=="research_only" for v in report["verdicts"]):
        raise ValueError("unverified")
    with closing(connect(root)) as db,db:
        register(db,x,time.time(),run,sha256(lab.encode(report).encode()).hexdigest())


def quotes(market,s,start,end):
    return market.execute("""SELECT at,bid,ask FROM observed_quotes
        WHERE symbol=? AND at>=? AND at<? AND origin>=? AND origin<=at
        AND at-origin<=5 AND ask>=bid AND bid>0 ORDER BY at""",(s,start,end,start))


def features(market,hour):
    data={}
    for s in t.PAIRS:
        bars={}
        for at,bid,_ in quotes(market,s,hour-3600,hour):
            minute=int(at//60)*60000
            b=bars.setdefault(minute,[minute,bid,bid,bid,bid])
            b[2]=max(b[2],bid)
            b[3]=min(b[3],bid)
            b[4]=bid
        data[s]=list(bars.values())
    result=t.factors(data)
    for s,f in result.items():
        lab.signals(data[s],f)
    return result


def freeze(db,market,hour,clock):
    state=expected_session(hour)
    fs=features(market,hour) if state=="open" and clock()<hour+55 else {}
    batch=[]
    if fs:
        for key,raw in db.execute("SELECT id,config FROM strategies WHERE registered<?",(hour,)):
            x=tuple(json.loads(raw))
            if key!=identity(x):
                raise ValueError("config_identity")
            order=lab.decisions(hour,fs,x)
            legs=t.Portfolio().reserve(hour,order,x[4],lab.FEE)
            for p in legs:
                f=fs[p["symbol"]]
                p.update(atr=f["atr"],reference=f["price"])
            batch.append((hour,key,lab.encode(legs),"pending" if legs else "pass"))
    known=clock()
    if state=="open":
        state="late" if known>=hour+55 else "incomplete" if not fs else "recorded"
    db.execute("INSERT INTO windows VALUES(?,?,?,?)",(hour,known,state,len(fs)))
    if state=="recorded":
        db.executemany("INSERT INTO paths(hour,id,legs,status) VALUES(?,?,?,?)",batch)


def price(rows,p,x,start,end):
    d=p["direction"]
    entry=None
    last=start
    for at,bid,ask in rows:
        if at-last>15:
            return None
        last=at
        if entry is None:
            entry=ask if d==1 else bid
            p.update(entry_at=at,entry=entry)
            spread=ask-bid
            continue
        move=d*((bid if d==1 else ask)-entry)
        if move<=-x[6]*p["atr"] or move>=x[7]*p["atr"] or at>=end:
            p.update(exit_at=at,exit_price=bid if d==1 else ask)
            scale=p["gross"]/p["reference"]
            return move*scale,(move-spread-(ask-bid))*scale
    return None


def settle(db,market,now):
    rows=db.execute("""SELECT hour,id,legs,config FROM paths JOIN strategies USING(id)
         WHERE status='pending' AND hour+3075<=? ORDER BY hour LIMIT 100""",(now,)).fetchall()
    for hour,key,raw,config in rows:
        x=json.loads(config)
        start,end=hour+x[5]*60,hour+(x[8]+1)*60
        net=stress=0.
        legs=json.loads(raw)
        for p in legs:
            value=price(quotes(market,p["symbol"],start,end+15),p,x,start,end)
            if value is None:
                net=stress=None
                break
            net+=value[0]
            stress+=value[1]
        db.execute("UPDATE paths SET legs=?,status=?,net=?,stress=?,settled=? WHERE hour=? AND id=?",
                   (lab.encode(legs),"missing" if net is None else "filled",net,stress,now,hour,key))


def summary(db,now):
    base=identity(lab.BASE)
    items=[]
    for key,raw,registered in db.execute("SELECT id,config,registered FROM strategies ORDER BY id"):
        source=db.execute("SELECT min(registered) FROM sources WHERE id=? AND run!='probe'",(key,)).fetchone()[0]
        start=max(source or registered,now-90*86400)
        result=db.execute("""SELECT count(*),sum(p.status='filled' AND b.status='filled'),sum(p.status='pass'),
            sum(p.status='missing' OR b.status='missing'),sum(p.status='pending' OR b.status='pending'),
            count(distinct CASE WHEN p.status='filled' AND b.status='filled' THEN CAST(p.hour/86400 AS INTEGER) END),
            sum(CASE WHEN p.status IN ('filled','pass') AND b.status IN ('filled','pass') THEN coalesce(p.net,0) END),
            sum(CASE WHEN p.status IN ('filled','pass') AND b.status IN ('filled','pass') THEN coalesce(p.stress,0) END),
            sum(CASE WHEN p.status IN ('filled','pass') AND b.status IN ('filled','pass') THEN coalesce(p.net,0)-coalesce(b.net,0) END)
            FROM paths p JOIN paths b ON p.hour=b.hour AND b.id=?
            WHERE p.id=? AND p.hour>? AND p.hour+3075<=? AND p.status!='pending' AND coalesce(p.settled,p.hour)<=? AND coalesce(b.settled,b.hour)<=?""",
            (base,key,start,now,now,now)).fetchone()
        n,fills,passes,missing,pending,days,net,stress,delta=result
        passed=bool(n and fills>=30 and days>=20 and not missing and not pending
                    and net>0 and stress>0 and delta>0)
        items.append(dict(id=key,config=json.loads(raw),source="lab" if source else "probe",
                          hours=n,paired_fills=fills or 0,passes=passes or 0,missing=missing or 0,
                          days=days,ready=passed,net=net,stress=stress,delta=delta))
    return items


def hypotheses(root):
    with closing(connect(root)) as db:
        db.execute("BEGIN")
        items=summary(db,time.time())
    return [dict(zip(lab.GRID,r["config"],strict=True)) for r in items
            if r["ready"] and r["source"]=="probe"][:16]


def advice(items):
    result=[]
    for r in items:
        if r["ready"] and r["source"]=="lab":
            x=r["config"]
            if identity(x)!=r["id"]:
                raise ValueError("strategy_mismatch")
            result.append(dict(signal=x[0],regime=x[1],session_utc_block=x[2],policy=x[3]))
    return result[:3]


def cycle(runtime):
    now=time.time()
    hour=int(now//3600)*3600
    with closing(connect(runtime.root)) as db,db,closing(sqlite3.connect(
            runtime.market_path.as_uri()+"?mode=ro",uri=True,timeout=1)) as market:
        for x in PROBES:
            register(db,x,now,"probe")
        if not db.execute("SELECT 1 FROM windows WHERE hour=?",(hour,)).fetchone():
            freeze(db,market,hour,time.time)
        settle(db,market,now)
        items=summary(db,now)
        state,symbols=db.execute("SELECT state,symbols FROM windows WHERE hour=?",(hour,)).fetchone()
        return dict(at=time.time(),state=state,symbols=symbols,strategies=len(items),
                    lab=sum(r["source"]=="lab" for r in items),
                    hypotheses=sum(r["ready"] and r["source"]=="probe" for r in items),
                    paired=sum(r["paired_fills"] for r in items),missing=sum(r["missing"] for r in items),
                    context=advice(items),execution=False,dispatch=False,total_net=None)


def worker(runtime,stop):
    while not stop.is_set():
        try:
            runtime.link_report=cycle(runtime)
        except Exception as exc:
            runtime.link_report=dict(state="unavailable",error=type(exc).__name__,execution=False)
        stop.wait(20)


def context(runtime,at):
    report=getattr(runtime,"link_report",{})
    if report.get("context") and 0<=at-report["at"]<=120:
        return dict(portfolio_patterns=report["context"],
                    caution="過去と前向きの価格比較のみ。費用未確定。個別方向の根拠・候補追加・昇格には使わない。")
    return None
