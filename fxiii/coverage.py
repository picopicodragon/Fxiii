"""Chunked offline coverage. Explicit runs only. No registration or order path."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
import json
from math import prod
import sqlite3
import time
import zlib

from . import strategy_lab as lab, registry, research_link, mt4_bars
from .mesh import core, search
from .runtime import ANCHORS, VOLUME_ANCHORS, placement
from .selection import decode_row
from .research import ResearchLedger

t=lab.t
ROOT=t.ROOT.parent
HOME=ROOT/"coverage"
SIGNALS=tuple(dict.fromkeys((*lab.GRID["signal"],*t.L1)))
POLICIES=tuple(dict.fromkeys((*lab.GRID["policy"],*t.L2)))
M1=dict(lab.GRID,signal=SIGNALS,policy=POLICIES)
# Low-order axes vary first. Historical laboratory settings remain a named subset.
M1={k:M1[k] for k in ("target","end","delay","mode","stop","policy","signal","regime","session")}
VERSION="0.5.3-1"


def size(grid):
    return prod(map(len,grid.values()))


def index(grid,config):
    result=0
    for k,values in reversed(list(grid.items())):
        result=result*len(values)+values.index(config[k])
    return result


def config(grid,i):
    if not 0<=i<size(grid):
        raise ValueError("range")
    return search.unpack(i,grid)


def mesh_grid(dynamic=()):
    axes={k:tuple(v["options"]) for k,v in registry.catalog().items()}
    anchors=["source/derived/"+placement(old,{})["research_key"] for old in ANCHORS+VOLUME_ANCHORS]
    axes["direction"]=tuple(dict.fromkeys((*axes["direction"],*anchors,*sorted(dynamic))))
    return dict(axes,signal=SIGNALS,policy=POLICIES)


def readonly(path):
    db=sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=60)
    db.row_factory=sqlite3.Row
    return db


def inventory(root):
    with closing(readonly(root/"mesh.sqlite3")) as db:
        rows=[(r[0],json.loads(r[1])) for r in db.execute(
            "SELECT cohort,config FROM mv_candidates WHERE account=? AND server=?",ResearchLedger.key)]
    forward=[c for cohort,c in rows if cohort=="forward"]
    grid=mesh_grid(c["direction"] for c in forward)
    old={}
    for p in sorted((root/"derived-registry").glob("*/registry.local.json")):
        d=json.loads(p.read_text(encoding="utf-8-sig"))
        if d["summary"]["status"]!="DERIVED_REGISTRY_VERIFIED":
            continue
        old[p.parent.name]=dict(summary=d["summary"],keys=sorted({
            m["placement"]["research_key"] for part in d["partitions"] for m in part["modules"]}))
    return dict(version=VERSION,execution=False,legacy=old,registered=forward,
                registered_unique=len({core.encode(c) for c in forward}),
                directions=len({c["direction"] for c in forward}),
                static=registry.catalog(),original=lab.GRID,m1=list(M1.items()),mesh=list(grid.items()),
                static_mesh=prod(len(v["options"]) for v in registry.catalog().values()),
                combined_mesh=size(grid),mesh_only=size(grid)//len(SIGNALS)//len(POLICIES),
                combined_m1=size(M1),original_m1=lab.SPACE,controls=[t.L1,t.L2,t.MODES],
                outside=["unrecorded_model_outputs","unregistered_rules","legacy_only","true_execution_cost"])


def prepared(frames):
    # Previous hours only. Learned policies use the same reference BRACKET labels.
    for _ in chronological(frames,defaultdict(lambda:deque(maxlen=72))):
        pass
    return frames


def chronological(frames,past):
    # The caller consumes the current decision before any current labels exist.
    for at,fs,rows in frames:
        for s,f in fs.items():
            buy,sell=(past[s,1,"all",b] for b in ("follow","fade"))
            f["learned"]=t.sign(sum(buy)-sum(sell)) if min(len(buy),len(sell))>=12 else 0
            f["scores"]={}
            for d in (1,-1):
                for scope in ("all",f["regime"]):
                    f["scores"][d,scope]={b:tuple(past[s,d,scope,b]) for b in t.BOOKS}
        yield at,fs,rows
        for s,f in fs.items():
            for d in (1,-1):
                for wait in (False,True):
                    v=t.trade(rows.get(s,()),at,f,d,wait)
                    if v is None:
                        continue
                    for side,b in ((d,"follow"),(-d,"fade")):
                        for scope in ("all",f["regime"]):
                            past[s,side,scope,("wait_" if wait else "")+b].append(v-lab.FEE)


def choose(at,fs,c):
    signal,policy=c["signal"],c["policy"]
    clock=mt4_bars.broker_time(at) if "frames" in c else at
    if c.get("session",-1) not in (-1,clock//28800%3):
        return []
    choices=[]
    history={}
    for s,f in sorted(fs.items()):
        if c.get("regime_filter","all") not in ("all",f["regime"]) or not f["fx"]:
            continue
        d=f[signal] if signal in ("wick","breakout","acceleration") else t.outlook(signal,f,f["learned"])
        if "volume_tf" in c:
            ratio=f.get("tick_ratios",{}).get(c["volume_tf"])
            if ratio is None or (c["volume_filter"]=="above_median" and ratio<=1):
                continue
        if "frames" in c and not mt4_bars.aligned(f.get("mt4"),d,c["frames"]):
            continue
        if not d or policy=="aligned" and (f["relative"] is None or f["relative"]*d<=0):
            continue
        if policy in ("recent","regime"):
            scope=f["regime"] if policy=="regime" else "all"
            for b,seq in f["scores"][d,scope].items():
                history[s,d,scope,b]=seq
        choices.append((s,dict(f,stop=f["stop"]*c.get("stop",2)/2),d))
    return t.rank("strength" if policy=="aligned" else policy,choices,history,at)


def evaluate_m1(frames,c,orders):
    p=t.Portfolio()
    label=c["signal"],c["policy"],c["regime"],c["session"],c["stop"],c.get("frames"),c.get("volume_tf"),c.get("volume_filter")
    if label not in orders:
        orders.clear()
        orders[label]=[choose(at,fs,dict(c,regime_filter=c["regime"])) for at,fs,_ in frames]
    for (at,fs,rows),order in zip(frames,orders[label],strict=True):
        clock=mt4_bars.broker_time(at) if "frames" in c else at
        legs=p.reserve(clock,order,c["mode"],lab.FEE)
        outcomes={}
        for leg in legs:
            s,d,b=leg["symbol"],leg["direction"],leg["book"]
            side=-d if b.endswith("fade") else d
            outcomes[s,d,b]=t.trade(rows.get(s,()),at,fs[s],side,False,
                delay=c["delay"]+5*int(b.startswith("wait")),loss=c["stop"],gain=c["target"],end=c["end"])
        p.settle(legs,outcomes,lab.FEE)
    result=p.report()
    if "volume_tf" in c:
        result["missing_volume_inputs"]=sum(c["volume_tf"] not in f.get("tick_ratios",{})
            for _,fs,_ in frames for f in fs.values())
    if not p.counts["filled"] and c["policy"]!="pass":
        result["status"]="no_matching_evidence"
    else:
        result["status"]="missing" if p.counts["missing"] else "filled" if p.counts["filled"] else "pass"
    return result


def recorded(grid_config,frames,events,cache):
    c=grid_config
    key=c["signal"],c["policy"]
    if key not in cache:
        cache.clear()
        chosen={}
        for at,fs,_ in frames:
            for s,_,d,b in choose(at,fs,c)[:3]:
                side=d*(-1 if b.endswith("fade") else 1)
                chosen[at,s]=("BUY" if side>0 else "SELL",at+300*int(b.startswith("wait")))
        cache[key]=chosen
    paths=[]
    incompatible=0
    for r in events:
        side,start=cache[key].get((int(r["at"]//3600)*3600,r["symbol"]),(None,0))
        if side!=r["side"] or r["at"]<start:
            continue
        if c["direction"]!="ANY" and c["direction"] not in r["sources"]:
            continue
        if c["entry"] not in core.timing.policies(r["horizon"]):
            incompatible+=1
            continue
        paths.append(r)
    if c["policy"]=="pass":
        return dict(status="pass" if any(c["direction"]=="ANY" or c["direction"] in r["sources"] for r in events) else "no_matching_evidence",total_net=None)
    if not paths:
        return dict(status="incompatible" if incompatible else "no_matching_evidence")
    counts=Counter()
    net=stress=0.
    for row,result in core.portfolio(paths,c):
        state=result["status"]
        if state=="filled" and result["entry_at"]<row["received_at"]:
            state="missing"
        counts[state]+=1
        if state=="filled":
            net+=result["ev"]
            stress+=result["stress3"]
    status="missing" if set(counts)-{"filled","cancelled","skipped"} else "filled" if counts["filled"] else "pass"
    return dict(status=status,counts=counts,excluded_horizon=incompatible,
                sum_bp=net if status=="filled" else None,stress3_bp=stress if status=="filled" else None,total_net=None)


def archive_snapshot(start,end,cutoff):
    if not (0<start<end<=cutoff<=time.time() and start%3600==end%3600==0 and end-start<=86400):
        raise ValueError("closed_utc_hours_up_to_one_day")
    with closing(readonly(ROOT/"mesh.sqlite3")) as db:
        rows=[decode_row(r,cutoff) for r in db.execute("""SELECT * FROM mesh_events
            WHERE account=? AND server=? AND at>=? AND at<? AND received_at<=?
            ORDER BY at,symbol,side,horizon""",(*ResearchLedger.key,start,end,cutoff))]
    market_rows=[]
    with closing(readonly(ROOT/"market-observations.sqlite3")) as db:
        for at in range(start-3600,end,3600):
            bars={}
            for s in t.PAIRS:
                minutes={}
                for when,bid,_ in research_link.quotes(db,s,at,at+3600):
                    minute=int(when//60)*60000
                    b=minutes.setdefault(minute,[minute,bid,bid,bid,bid])
                    b[2]=max(b[2],bid)
                    b[3]=min(b[3],bid)
                    b[4]=bid
                bars[s]=list(minutes.values())
            market_rows.append(bars)
    return dict(start=start,end=end,cutoff=cutoff,events=rows,bars=market_rows)


def reserve_month(period,*,dataset=None,available=False):
    from .history_periods import reserve,source_period,coverage
    start,stop=mt4_bars.period_range(period)
    if period<"201001":
        raise ValueError("warmup_only")
    symbols=t.PAIRS
    if dataset:
        archives=mt4_bars.manifest(dataset)["archives"]
        symbols=tuple(s for s in symbols if coverage(archives[s],period,(start,stop)))
        if not symbols or (not available and len(symbols)!=len(t.PAIRS)):
            raise ValueError("incomplete_universe")
    with closing(readonly(t.ROOT/"history.sqlite3")) as db:
        if dataset:
            keys={}
            for symbol in symbols:
                a=archives[symbol]
                label=source_period(a,period)
                key=next(h for p,h,_ in a if p==label)
                if not db.execute("SELECT 1 FROM archive WHERE symbol=? AND period=? AND digest=? AND kind='M1' AND state='checked'",
                                  (symbol,label,key)).fetchone():
                    raise ValueError("unmatched_archive")
                keys[symbol]=key
            source=source_period(archives[symbols[0]],period)
            if any(source_period(archives[s],period)!=source for s in symbols):
                raise ValueError("mixed_granularity")
        else:
            source,keys=t.resolve(db,period,symbols)
    reserve(t.ROOT,period,"coverage",warmup=bool(dataset))
    result=dict(period=period,keys=keys)
    if source!=period:
        result["archive_period"]=source
    if len(symbols)!=len(t.PAIRS):
        result["symbols"]=list(symbols)
    return result


def freeze(kind,source,grid):
    if kind=="mesh":
        seen={k for r in source["events"] for k in r["sources"] if k.startswith("source/derived/")}
        grid=mesh_grid(set(grid["direction"])|seen)
    plan=dict(version=VERSION,kind=kind,source=source,axes=list(grid.items()),
              cost=lab.FEE,limits=t.cap.LIMITS,symbols=t.PAIRS,execution=False)
    if kind in ("m1","mt4"):
        plan["minute_path"]="timestamp"
    raw=core.encode(plan).encode()
    name=sha256(raw).hexdigest()
    path=HOME/(name+".z")
    if not path.exists():
        with path.open("xb") as f:
            f.write(zlib.compress(raw,1))
    return name


@lru_cache(maxsize=1)
def load_plan(name):
    if len(name)!=64 or any(c not in "0123456789abcdef" for c in name):
        raise ValueError("plan")
    raw=zlib.decompress((HOME/(name+".z")).read_bytes())
    if sha256(raw).hexdigest()!=name:
        raise ValueError("changed")
    plan=json.loads(raw)
    if plan["version"]!=VERSION:
        raise ValueError("version")
    return plan


@lru_cache(maxsize=1)
def inputs(name):
    plan=load_plan(name)
    src=plan["source"]
    frames=[]
    if plan["kind"]=="mt4":
        return prepared(mt4_bars.month_frames(src["dataset"],src["period"],src.get("volume"),src.get("volume_scope","exact"),src.get("symbols"))),[]
    if plan["kind"]=="mesh":
        pairs=((src["start"]+i*3600,a,b) for i,(a,b) in enumerate(zip(src["bars"],src["bars"][1:])))
    else:
        def hours():
            last=None
            for at,rows in t.hourly(src["keys"],src["period"],t.PAIRS,src.get("archive_period")):
                if last and at-last[0]==3600:
                    yield at,last[1],rows
                last=at,rows
        pairs=hours()
    for at,before,rows in pairs:
        fs=t.factors(before)
        for s,f in fs.items():
            lab.signals(before[s],f)
        frames.append((at,fs,rows))
    if not any(fs for _,fs,_ in frames):
        raise ValueError("no_closed_inputs")
    return prepared(frames),src.get("events",[])


def chunk(job):
    name,ids=job
    plan=load_plan(name)
    if plan["kind"] in ("m1","mt4") and plan.get("minute_path")!="timestamp":
        raise ValueError("refreeze_for_timestamp_ledger")
    frames,events=inputs(name)
    grid=dict(plan["axes"])
    cache={}
    results=[]
    for i in ids:
        c=config(grid,i)
        row=evaluate_m1(frames,c,cache) if plan["kind"] in ("m1","mt4") else recorded(c,frames,events,cache)
        results.append((i,row["status"],core.encode(row)))
    return results


def ledger(path):
    db=sqlite3.connect(path,timeout=15)
    db.execute("CREATE TABLE IF NOT EXISTS results(i INTEGER PRIMARY KEY,status TEXT,payload TEXT)")
    return db


def progress(db,total):
    counts=dict(db.execute("SELECT status,count(*) FROM results GROUP BY status"))
    tried=sum(counts.values())
    evaluated=sum(counts.get(k,0) for k in ("filled","pass"))
    gap=0
    for i, in db.execute("SELECT i FROM results ORDER BY i"):
        if i!=gap:
            break
        gap+=1
    return dict(total=total,attempted=tried,unattempted=total-tried,counts=counts,
                evaluated=evaluated,coverage=evaluated/total,first_unattempted=gap if gap<total else None)


def execute(name,limit,workers,start):
    plan=load_plan(name)
    total=size(dict(plan["axes"]))
    if not 0<=start<total or not 0<=limit<=10000 or not 1<=workers<=4:
        raise ValueError("bounds")
    with closing(ledger(HOME/(name+".sqlite3"))) as db:
        if limit:
            ids=[]
            cursor=start
            for i, in db.execute("SELECT i FROM results WHERE i>=? ORDER BY i",(start,)):
                ids.extend(range(cursor,min(i,cursor+limit-len(ids))))
                if len(ids)>=limit:
                    break
                cursor=i+1
            ids.extend(range(cursor,min(total,cursor+limit-len(ids))))
            jobs=[(name,ids[i:i+32]) for i in range(0,len(ids),32)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for rows in pool.map(chunk,jobs):
                    with db:
                        db.executemany("INSERT OR IGNORE INTO results VALUES(?,?,?)",rows)
        return progress(db,total)


def inherit(name,run):
    plan=load_plan(name)
    if plan["kind"]!="m1" or len(run)!=16 or any(c not in "0123456789abcdef" for c in run):
        raise ValueError("source")
    path=t.ROOT/"strategy-lab"/(run+".local.json")
    data=json.loads(path.read_text(encoding="utf-8"))
    old=data["plan"]
    period=plan["source"]["period"]
    versions=("0.5.9",) if plan.get("minute_path")=="timestamp" else ("0.5.1","0.5.2","0.5.6")
    if (old["version"] not in versions or old["execution"] is not False
            or sha256(lab.encode(old).encode()).hexdigest()[:16]!=run
            or old["periods"][0]!=period or old["fee_bp"]!=lab.FEE
            or data["inputs"][period]["keys"]!=plan["source"]["keys"]
            or core.encode(old["grid"])!=core.encode(lab.GRID)):
        raise ValueError("different_experiment")
    grid=dict(plan["axes"])
    with closing(ledger(HOME/(name+".sqlite3"))) as db,db:
        for r in data["trials"]:
            c=dict(zip(lab.GRID,r["config"],strict=True))
            lab.check(c)
            counts=r["counts"]
            state="missing" if counts.get("missing") else "filled" if counts.get("filled") else "pass"
            row=dict(r,origin=run,status=state)
            db.execute("INSERT OR IGNORE INTO results VALUES(?,?,?)",(index(grid,c),state,core.encode(row)))
        return progress(db,size(grid))


def main():
    cli=argparse.ArgumentParser()
    cmd=cli.add_subparsers(dest="action",required=True)
    cmd.add_parser("inventory")
    ranges=cmd.add_parser("periods")
    ranges.add_argument("first")
    ranges.add_argument("last")
    prior=cmd.add_parser("inherit")
    prior.add_argument("name")
    prior.add_argument("run")
    cmd.add_parser("m1").add_argument("period")
    bars=cmd.add_parser("mt4")
    bars.add_argument("period")
    bars.add_argument("--available",action="store_true")
    bars.add_argument("--volume",nargs="?",const="exact",choices=("exact","interval"))
    mesh=cmd.add_parser("mesh")
    for k in ("start","end","cutoff"):
        mesh.add_argument(k,type=int)
    for action in ("run","status","show"):
        p=cmd.add_parser(action)
        p.add_argument("name")
        if action=="run":
            p.add_argument("--limit",type=int,required=True)
            p.add_argument("--workers",type=int,default=1)
            p.add_argument("--start",type=int,default=0)
        if action=="show":
            p.add_argument("index",type=int)
    args=cli.parse_args()
    HOME.mkdir(exist_ok=True)
    if args.action=="inventory":
        report=inventory(ROOT)
        raw=core.encode(report)
        path=HOME/(sha256(raw.encode()).hexdigest()+".inventory.local.json")
        path.write_text(raw,encoding="utf-8")
        print(path)
        print({k:v for k,v in report.items() if isinstance(v,int)})
    elif args.action=="periods":
        from .history_periods import inventory as history_inventory
        print(core.encode(history_inventory(args.first,args.last)))
    elif args.action=="inherit":
        print(core.encode(inherit(args.name,args.run)))
    elif args.action=="mesh":
        src=archive_snapshot(args.start,args.end,args.cutoff)
        print(freeze("mesh",src,dict(inventory(ROOT)["mesh"])))
    elif args.action=="mt4":
        key=mt4_bars.current()
        start,stop=mt4_bars.period_range(args.period)
        mt4_bars.guard_window(key,start,stop)
        src=reserve_month(args.period,dataset=key,available=args.available)
        grid=dict(M1,frames=("aligned","control"))
        if args.volume:
            from . import history_volume
            src["volume"]=history_volume.current(key)
            src["volume_scope"]=args.volume
            grid.update(volume_tf=tuple(mt4_bars.SECONDS),volume_filter=("control","above_median"))
        print(freeze("mt4",dict(src,dataset=key),grid))
    elif args.action=="m1":
        print(freeze("m1",reserve_month(args.period),M1))
    elif args.action=="show":
        grid=dict(load_plan(args.name)["axes"])
        with closing(ledger(HOME/(args.name+".sqlite3"))) as db:
            row=db.execute("SELECT payload FROM results WHERE i=?",(args.index,)).fetchone()
        print(core.encode(dict(config=config(grid,args.index),result=json.loads(row[0]) if row else "unattempted")))
    elif args.action=="status":
        print(core.encode(execute(args.name,0,1,0)))
    else:
        print(core.encode(execute(args.name,args.limit,args.workers,args.start)))


if __name__=="__main__":
    main()
