"""Closed-bar currency panel and prospective, spread-inclusive research."""
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from itertools import combinations
import math
import sqlite3

from .contracts import finite, require
from .derived import universe
from .journal import canonical
from .market_feed import read_rows, state, clock_offset, expected_session

CURRENCIES = universe.CURRENCIES
DIRECT = tuple(a+b for a,b in combinations(CURRENCIES,2))
WINDOWS = {"M15":4, "H1":12, "H4":6}


def inventory(rows, identity, now):
    header = rows[0]
    require(len(header)==4 and header[0]=="universe-v2" and
            (int(header[1]),header[2])==identity and 0<=now-float(header[3])<=150,"inventory")
    listed = set()
    seen = set()
    for row in rows[1:]:
        require(len(row)==13 and row[0] in DIRECT and row[0] not in seen and
                row[1:3] in (["0","0"],["1","0"],["1","1"]), "inventory_row")
        seen.add(row[0])
        if row[1]=="1":
            listed.add(row[0])
    require(seen==set(DIRECT),"partial_inventory")
    return listed


def parse(rows, symbol, identity, offset, now):
    header = rows[0]
    require(len(header)==9 and header[0]=="monitor-v1" and
            (int(header[1]),header[2],header[3])==(*identity,symbol),"identity")
    at,age,bid,ask,broker = map(float,header[4:])
    require(all(map(finite,(at,age,bid,ask,broker))) and 0<=now-at<=100 and
            age>=0 and age+now-at<=120 and 0<bid<ask and abs(broker-at-offset)<=120,"quote")
    frames = defaultdict(list)
    history = defaultdict(list)
    for row in rows[1:]:
        require(len(row)==7 and row[0] in universe.FRAMES,"schema")
        frame = row[0]
        if frame not in ("M5","M15","H1","H4","D1"):
            continue
        t,o,h,l,c,v = map(float,row[1:])
        sec = universe.FRAMES[frame]
        bars = frames[frame]
        require(all(map(finite,(t,o,h,l,c,v))) and 0<l<=min(o,c)<=max(o,c)<=h and v>=0
                and 0<t<=broker and t%sec==0 and (not bars or t>bars[-1][0]),"bar")
        require(v.is_integer() and v<=1e9,"ticks")
        if t+sec<=min(broker,at+offset):
            bars.append((int(t),c))
            history[frame].append(dict(t=int(t),o=o,h=h,l=l,c=c,v=v))
    usable = {}
    for frame,bars in frames.items():
        if frame not in WINDOWS:
            continue
        sec = universe.FRAMES[frame]
        last = bars[-(WINDOWS[frame]+1):]
        if (len(last)==WINDOWS[frame]+1 and 0<=now+offset-last[-1][0]-sec<sec
                and universe.contiguous(last,frame,offset)):
            usable[frame] = last
    return dict(quote_at=at-age,bid=bid,ask=ask,frames=usable,history=dict(history))


@lru_cache(maxsize=32)
def fit(returns):
    edges = dict(returns)
    scores = universe.scores(edges)
    independent = {}
    for pair in edges:
        other = universe.scores({k:v for k,v in edges.items() if k!=pair})
        a,b = pair[:3],pair[3:]
        if a in other and b in other:
            independent[pair] = round(other[a]-other[b],4)
    return {k:round(v,4) for k,v in scores.items()}, independent


def summarize(quotes, offset):
    result = {}
    for frame in WINDOWS:
        grids = defaultdict(dict)
        for symbol,q in quotes.items():
            bars = q["frames"].get(frame)
            if bars:
                grids[tuple(t for t,c in bars)][symbol] = 10000*math.log(bars[-1][1]/bars[0][1])
        if not grids:
            continue
        times = max(grids,key=lambda grid:(len(grids[grid]),grid))
        edges = grids[times]
        scores,independent = fit(tuple(sorted(edges.items())))
        result[frame] = dict(closed=times[-1]+universe.FRAMES[frame]-offset,
            scores=scores, independent=independent, pairs=len(edges),
            counts={c:sum(c in (s[:3],s[3:]) for s in edges) for c in CURRENCIES})
    return result


def read(root, clock):
    primary,_,_ = state(root,"USDJPY",clock())
    identity = primary["account"],primary["server"]
    offset = clock_offset(root,primary,clock())
    folder = root/"monitor_universe_v2"
    require(not folder.is_symlink() and not folder.is_junction(),"link")
    rows,_ = read_rows(folder,"inventory.csv")
    listed = inventory(rows,identity,clock())
    quotes = {}
    health = {s:"unlisted" for s in DIRECT}
    for s in sorted(listed):
        try:
            rows,_ = read_rows(folder,s+".csv")
            quotes[s] = parse(rows,s,identity,offset,clock())
            health[s] = "ready"
        except (ValueError,IndexError,OverflowError,OSError):
            health[s] = "unavailable"
    frames = summarize(quotes,offset)
    return identity,offset,quotes,dict(health=health,frames=frames,ready=len(quotes),listed=len(listed))


def record(path, quotes, snapshot, now):
    with closing(sqlite3.connect(path,timeout=1)) as db,db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS snapshots(minute INTEGER PRIMARY KEY,at REAL,data TEXT);
            CREATE TABLE IF NOT EXISTS trials(symbol TEXT,closed REAL,started REAL,score REAL,
                bid REAL,ask REAL,settled REAL,net_bp REAL,PRIMARY KEY(symbol,closed));
            CREATE INDEX IF NOT EXISTS pending_trials ON trials(started) WHERE settled IS NULL;
        """)
        compact={s:{k:v for k,v in q.items() if k!="history"} for s,q in quotes.items()}
        db.execute("INSERT OR IGNORE INTO snapshots VALUES(?,?,?)",
                   (int(now//60),now,canonical(dict(snapshot,quotes=compact))))
        hourly = snapshot["frames"].get("H1",{})
        for s,q in quotes.items():
            bid,ask,t = q["bid"],q["ask"],q["quote_at"]
            if not 0<=now-t<=60:
                continue
            db.execute("""UPDATE trials SET settled=?,net_bp=10000*CASE WHEN score>0
                THEN (?/ask-1) ELSE (1-?/bid) END WHERE symbol=? AND settled IS NULL
                AND started BETWEEN ? AND ?""",(t,bid,ask,s,now-3720,t-3600))
            score = hourly.get("independent",{}).get(s)
            if score and 0<=now-hourly["closed"]<=300 and t>=hourly["closed"]:
                db.execute("INSERT OR IGNORE INTO trials VALUES(?,?,?,?,?,?,NULL,NULL)",
                           (s,hourly["closed"],now,score,bid,ask))
        total,done,net,missing = db.execute("""SELECT count(*),count(net_bp),avg(net_bp),
            count(CASE WHEN settled IS NULL AND started<? THEN 1 END) FROM trials""",(now-3720,)).fetchone()
        return dict(total=total,settled=done,mean_bp=net,missing=missing)


def observe(root, path, clock):
    if expected_session(clock())!="open":
        return None,{},{"state":"closed"}
    try:
        identity,offset,quotes,snapshot = read(root,clock)
        now = clock()
        snapshot["trials"] = record(path,quotes,snapshot,now)
        snapshot.update(state="observed",at=now,offset=offset)
        return identity,quotes,snapshot
    except (ValueError,IndexError,OSError,OverflowError,sqlite3.Error):
        return None,{},{"state":"unavailable"}


def context(snapshot, symbol):
    return {frame:{"strength_bp":data["scores"],"pairs":data["pairs"],
                   "excluding_target_bp":data["independent"].get(symbol),"closed":data["closed"]}
            for frame,data in snapshot.get("frames",{}).items()}


def hourly_peers(quotes):
    return {s:bars for s,q in quotes.items() if (bars:=q["frames"].get("H1"))}
