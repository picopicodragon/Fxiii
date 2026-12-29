"""Isolated paper mesh search. No network, broker access or order authority."""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import heapq
import math
from pathlib import Path
import random
import sqlite3
import sys
import time

from . import core as m, validation as v
from ..selection import decode_row, valid_source, global_qualified
from ..research import ResearchLedger

DAY=m.DAY
BROAD, DETAIL, LOCKED = 1_000_000, 10_000, 1000
WINDOW=56
SCHEMA="""
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY,cutoff REAL,registered REAL,start INTEGER,
    audit TEXT);
CREATE TABLE IF NOT EXISTS finalists(run INTEGER,ident TEXT,config TEXT,score REAL,
    PRIMARY KEY(run,ident));
CREATE TABLE IF NOT EXISTS daily(run INTEGER,day INTEGER,ident TEXT,data TEXT,
    PRIMARY KEY(run,day,ident));
CREATE TABLE IF NOT EXISTS reviews(run INTEGER,phase INTEGER,ident TEXT,verdict TEXT,data TEXT,
    PRIMARY KEY(run,phase,ident));
"""


def axes(directions):
    # Do not spend the search budget on constant vetoes or unavailable sources.
    return dict(direction=sorted(directions),symbol=("ALL","CORE","EXPANDED"),
                regime=("ALL","TREND","RANGE"),veto=("ALLOW","LOW_COST","RECORDED_ACCEPT"),
                entry=tuple(x for x in m.timing.policies(DAY) if x!="SKIP"),
                hold=m.HOLDS,exit=m.EXITS,risk=m.LAYERS["risk"][1],
                portfolio=m.LAYERS["portfolio"][1],lifecycle=("FIXED",))


def unpack(index,grid):
    c={}
    for key,values in grid.items():
        index,i=divmod(index,len(values))
        c[key]=values[i]
    return c


def read_paths(db,start,end,cutoff,limit,seed,allowed=None):
    """Choose first opportunity per source/hour before looking at outcomes."""
    first=defaultdict(dict)
    last=0
    while True:
        batch=db.execute("""SELECT rowid,symbol,side,at,horizon,sources FROM mesh_events
            WHERE account=? AND server=? AND rowid>? AND at>=? AND at<? AND received_at<=?
            ORDER BY rowid LIMIT 1000""",(*ResearchLedger.key,last,start,end,cutoff)).fetchall()
        if not batch:
            break
        for r in batch:
            last=r["rowid"]
            if limit and r["at"]+r["horizon"]+120>cutoff:
                continue
            key=(r["symbol"],r["side"],int(r["at"]//3600),r["horizon"])
            order=(r["at"],r["symbol"],r["side"],r["horizon"],last)
            for source,signal in m.decode(r["sources"]).items():
                if (valid_source(source) and (allowed is None or source in allowed)
                        and signal.get("decision")=="accepted" and not signal.get("counterfactual")):
                    group=first[source]
                    if key not in group or group[key]>order:
                        group[key]=order
    for source,group in sorted(first.items()):
        orders=sorted(group.values())
        if limit and len(orders)>limit:
            orders=sorted(random.Random(str(seed)+source).sample(orders,limit))
        rows=[]
        for *_,rid in orders:
            r=db.execute("SELECT * FROM mesh_events WHERE rowid=?",(rid,)).fetchone()
            rows.append(decode_row(r,cutoff))
        yield source,rows


def policy(rows,c):
    # Daily portfolios restart with no reservations, just like validation.block.
    from itertools import groupby
    for _,items in groupby(rows,lambda r:int(r["at"]//DAY)):
        yield from m.portfolio(items,c)


def score(rows,c,detail=False):
    n=filled=known=0
    total=squares=0.
    trace=[]
    for r,x in policy(rows,c):
        n+=1
        if detail:
            trace.append((r["at"],r["symbol"],r["side"],r["horizon"],x["status"],
                          x.get("entry_at"),x.get("exit_at"),x.get("stress3")))
        if x["status"] not in ("filled","skipped","cancelled"):
            continue
        known+=1
        filled+=x["status"]=="filled"
        total+=x["stress3"]
        squares+=x["stress3"]**2
    if not filled or known<.6*n:
        return None
    mean=total/known
    penalty=math.sqrt(max(0,squares/known-mean**2)/known)
    return ((mean-penalty)*known/(known+8),sha256(m.encode(trace).encode()).digest() if detail else None)


def search(data,seed,progress,broad=BROAD,detail=DETAIL,locked=LOCKED):
    rng=random.Random(seed)
    grid=axes(data)
    space=math.prod(map(len,grid.values()))
    # A coprime stride visits each mixed-radix configuration at most once.
    step=rng.randrange(1,space)
    while math.gcd(step,space)!=1:
        step=rng.randrange(1,space)
    offset=rng.randrange(space)
    count=min(space,broad)
    samples={s:sorted(rng.sample(rows,min(8,len(rows))),key=lambda r:(r["at"],r["symbol"],r["side"],r["horizon"]))
             for s,rows in data.items()}
    heaps=defaultdict(list)
    random_pool=[]
    quota=max(1,detail//len(data))
    stats=Counter()
    posterior=defaultdict(lambda:[1,1])
    for i in range(count):
        index=(offset+i*step)%space
        c=unpack(index,grid)
        s=c["direction"]
        value=score(samples[s],c)
        if value is not None:
            stats[s]+=1
            for k,x in c.items():
                posterior[k,x][int(value[0]<=0)]+=1
            for pool,item,size in ((heaps[s],(value[0],index),quota),(random_pool,(rng.random(),index),detail//4)):
                if len(pool)<size:
                    heapq.heappush(pool,item)
                elif size and item>pool[0]:
                    heapq.heapreplace(pool,item)
        if (i+1)%25000==0:
            progress(i+1,sum(stats.values()))
    # Preserve alternatives outside the top ranks. Adaptive proposals draw
    # from smoothed per-axis success rates, then cross or mutate two parents.
    parents=[unpack(j,grid) for pool in heaps.values() for _,j in sorted(pool,reverse=True)]
    extras=[unpack(j,grid) for _,j in random_pool]
    rng.shuffle(extras)
    rng.shuffle(parents)
    seed_pool=parents[:detail//2]+extras
    proposals=list(seed_pool)
    for _ in range(detail//2 if parents else 0):
        a,b=rng.choice(parents),rng.choice(parents)
        child={k:rng.choice((a[k],b[k])) for k in grid}
        key=rng.choice(list(grid))
        child[key]=max(grid[key],key=lambda x:rng.betavariate(*posterior[key,x]))
        proposals.append(child)
    proposals.extend(parents)
    tested=set()
    unique={}
    for c in proposals:
        key=tuple(c.values())
        if key in tested:
            continue
        tested.add(key)
        v1=score(data[c["direction"]],c,True)
        if v1:
            rank,signature=v1
            if signature not in unique or rank>unique[signature][0]:
                unique[signature]=(rank,c)
        if len(tested)>=detail:
            break
    # Round-robin directions, with an exploration slot in every fifth position.
    groups=defaultdict(list)
    for rank,c in sorted(unique.values(),key=lambda x:-x[0]):
        groups[c["direction"]].append((rank,c))
    chosen=[]
    while groups and len(chosen)<locked:
        for s in list(groups):
            pool=groups[s]
            chosen.append(pool.pop(rng.randrange(len(pool)) if len(chosen)%5==4 else 0))
            if not pool:
                del groups[s]
            if len(chosen)>=locked:
                break
    return chosen,dict(seed=seed,space=space,stride=step,offset=offset,screened=count,
        usable=sum(stats.values()),replayed=len(tested),distinct=len(unique),locked=len(chosen),
        sources=len(data),rows=sum(map(len,data.values())),by_source=dict(stats))

def daily(rows,c):
    stats=v.blank()
    end=0
    intervals=[]
    for row,x in policy(rows,c):
        v.add(stats,row,x)
        if x["status"]=="missing" and x.get("reason")=="gate_evidence_missing":
            stats["input_missing"]+=1
        if x["status"]=="filled" and x["exit_at"]<(int(row["at"]//DAY)+1)*DAY:
            intervals.append((x["exit_at"],x["entry_at"]))
    for finish,start in sorted(intervals):
        if start>=end:
            stats["nonoverlap"]+=1
            end=finish
    return stats


def assess(days,family,run):
    alpha=.05/(2*family*run*(run+1))
    need=math.ceil(-math.log2(alpha))
    a=v.metrics(days,2*family*run*(run+1))
    values=[s["policy_stress2"]/s["matched"] for _,s in days if s["matched"]]
    n=len(values)
    wins=sum(x>0 for x in values)
    p=sum(math.comb(n,i) for i in range(wins,n+1))/2**n
    coverage=sum(a["counts"].get(k,0) for k in ("filled","skipped","cancelled"))/max(1,sum(a["counts"].values()))
    weeks=Counter()
    for day,s in days:
        if s["matched"]:
            weeks[day//7]+=s["policy_stress3"]/s["matched"]
    robust=len(weeks)>=4 and sum(weeks.values())>max(weeks.values())
    passed=(p<=alpha and robust and coverage>=.9 and global_qualified(a))
    verdict="insufficient_power" if n<need else "passed" if passed else "not_confirmed"
    return verdict,dict(days=n,required=need,p=p,alpha=alpha,coverage=coverage,counts=a["counts"],
        input_missing=sum(s.get("input_missing",0) for _,s in days),stress3=a["policy_stress3"],
        delta=a["matched_delta"],random_delta=a["random_delta"],lcb=a["lcb"],closed=a["closed"])


def advance(db,source,run,start,now):
    configs=defaultdict(list)
    for ident,body in db.execute("SELECT ident,config FROM finalists WHERE run=?",(run,)):
        c=m.decode(body)
        configs[c["direction"]].append((ident,c))
    family=sum(map(len,configs.values()))
    if not family:
        return
    # Fixed two-day outcome lag. Each day is immutable, including empty days.
    finished={r[0] for r in db.execute("SELECT DISTINCT day FROM daily WHERE run=?",(run,))}
    for day in range(start,min(start+2*WINDOW,int(now//DAY)-2)):
        if day in finished:
            continue
        results={}
        for direction,rows in read_paths(source,day*DAY,(day+1)*DAY,(day+3)*DAY,None,run,configs):
            for ident,c in configs[direction]:
                results[ident]=m.encode(daily(rows,c))
        with db:
            db.executemany("INSERT INTO daily VALUES(?,?,?,?)",
                [(run,day,ident,results.get(ident,'{"counts":{}}')) for group in configs.values() for ident,_ in group])
    for phase in (0,1):
        begin=start+phase*WINDOW
        if int(now//DAY)<begin+WINDOW+2 or db.execute(
                "SELECT 1 FROM reviews WHERE run=? AND phase=?",(run,phase)).fetchone():
            continue
        blocks=defaultdict(list)
        for day,ident,body in db.execute("""SELECT day,ident,data FROM daily WHERE run=?
            AND day>=? AND day<? ORDER BY day""",(run,begin,begin+WINDOW)):
            s=m.decode(body)
            block=v.blank()
            block.update(s)
            block["counts"]=Counter(s["counts"])
            blocks[ident].append((day,block))
        with db:
            for ident,days in blocks.items():
                verdict,metrics=assess(days,family,run)
                db.execute("INSERT INTO reviews VALUES(?,?,?,?,?)",(run,phase,ident,verdict,m.encode(metrics)))


def publish(root,**state):
    tmp=root/"mesh-search.tmp"
    tmp.write_text(m.encode(dict(state,at=time.time(),execution=False)),encoding="utf-8")
    tmp.replace(root/"mesh-search.local.json")


def work(root):
    now=time.time()
    with closing(sqlite3.connect((root/"mesh.sqlite3").as_uri()+"?mode=ro",uri=True,timeout=10)) as src, closing(
            sqlite3.connect(root/"mesh-search.sqlite3",timeout=10)) as db:
        src.row_factory=sqlite3.Row
        db.executescript(SCHEMA)
        last=db.execute("SELECT id,cutoff,start,audit FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not last or now-last[1]>=28*DAY:
            run=1 if not last else last[0]+1
            seed=47800+run
            data={s:rows for s,rows in read_paths(src,now-28*DAY,now,now,96,seed)
                  if sum(r["outcome"] is not None for r in rows)>=4}
            if data:
                def report(n,usable):
                    publish(root,state="search",screened=n,usable=usable,target=BROAD)
                report(0,0)
                chosen,audit=search(data,seed,report)
                stamp=time.time()
                with db:
                    db.execute("INSERT INTO runs VALUES(?,?,?,?,?)",
                               (run,now,stamp,int(stamp//DAY)+2,m.encode(audit)))
                    for rank,c in chosen:
                        body=m.encode(c)
                        db.execute("INSERT INTO finalists VALUES(?,?,?,?)",
                            (run,sha256(body.encode()).hexdigest(),body,rank))
                del data
        last=db.execute("SELECT id,start,audit FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not last:
            publish(root,state="waiting")
            return
        for run,start in db.execute("SELECT id,start FROM runs WHERE start>=?",(int(now//DAY)-2*WINDOW-32,)):
            advance(db,src,run,start,now)
        run,start,body=last
        audit=m.decode(body)
        checks=[dict(run=r,phase=p,verdict=k,n=n) for r,p,k,n in db.execute(
            "SELECT run,phase,verdict,count(*) FROM reviews GROUP BY 1,2,3 ORDER BY 1 DESC LIMIT 12")]
        top=[dict(config=m.decode(c),score=x) for c,x in db.execute(
            "SELECT config,score FROM finalists WHERE run=? ORDER BY score DESC LIMIT 5",(run,))]
        audit.pop("by_source",None)
        publish(root,state="tracking",run=run,start=start,checks=checks,top=top,
                required=math.ceil(math.log2(2*max(1,audit["locked"])*run*(run+1)/.05)),**audit)



def transfer(root,ledger,now):
    """Only both independently passed windows can enter fresh L2 research."""
    path=root/"mesh-search.sqlite3"
    if not path.exists():
        return
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=.3)) as db:
        rows=db.execute("""SELECT f.run,f.ident,f.config FROM finalists f JOIN runs r ON r.id=f.run
            JOIN reviews a ON a.run=f.run AND a.ident=f.ident AND a.phase=0
            JOIN reviews b ON b.run=f.run AND b.ident=f.ident AND b.phase=1
            WHERE a.verdict='passed' AND b.verdict='passed' AND r.start+?<=?
            ORDER BY f.run DESC,f.ident LIMIT 16""",(2*WINDOW+2,int(now//DAY))).fetchall()
    if not rows:
        return
    with ledger.db() as db:
        db.execute("BEGIN IMMEDIATE")
        for run,ident,body in rows:
            c=m.decode(body)
            if sha256(body.encode()).hexdigest()!=ident or set(c)!=set(m.LAYERS):
                continue
            if not valid_source(c["direction"]) or any(c[k] not in values for k,values in axes([c["direction"]]).items()):
                continue
            if not db.execute("""SELECT 1 FROM mv_candidates WHERE account=? AND server=? AND cohort='forward'
                AND json_extract(config,'$.direction')=?""",(*ledger.key,c["direction"])).fetchone():
                continue
            if db.execute("SELECT count(*) FROM mv_candidates WHERE account=? AND server=? AND cohort='forward' AND state!='parked'",ledger.key).fetchone()[0]>=v.MAX_CANDIDATES+16:
                break
            v.register(db,ledger.key,c,time.time(),"forward",2,"mesh-search/"+str(run)+"/"+ident)


def schedule(runtime):
    import subprocess
    now=time.time()
    job=getattr(runtime,"mesh_job",None)
    root=runtime.root.resolve()
    if (job is None or job.poll() is not None) and now>=getattr(runtime,"mesh_due",0):
        runtime.mesh_due=now+3600
        try:
            runtime.mesh_job=subprocess.Popen([sys.executable,"-B","-m","fxiii.mesh.search",str(root)],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)|getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0))
        except OSError:
            return dict(state="error",reason="worker_start")
    try:
        info=m.decode((root/"mesh-search.local.json").read_text(encoding="utf-8"))
        if info["state"]=="tracking" and getattr(runtime,"mesh_report",None)!=info["at"]:
            transfer(root,runtime.ledger,now)
            runtime.mesh_report=info["at"]
        return info
    except FileNotFoundError:
        return dict(state="waiting")
    except (OSError,sqlite3.Error,ValueError,KeyError,TypeError) as exc:
        return dict(state="error",reason=type(exc).__name__)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    try:
        work(root)
    except Exception as exc:
        publish(root,state="error",reason=type(exc).__name__)
        raise
