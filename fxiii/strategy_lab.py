"""Manual, offline search. No scheduled job, model calls or order path."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
from hashlib import sha256
from itertools import product
import json
from math import exp, log, sqrt
import random
import sqlite3
from statistics import mean, stdev

from . import three_layer as t
from .mesh.search import unpack
from .status_file import publish_text

GRID=dict(signal=("trend","fast","relative","consensus","breakout","wick","acceleration"),
          regime=("all","range","trend"),session=(-1,0,1,2),
          policy=("strength","contrarian","aligned"),mode=t.MODES,
          delay=(1,6,12),stop=(1,2,3),target=(1.5,3,5),end=(20,30,50))
BASE=("trend","all",-1,"strength","fixed",1,2,1.5,30)
SEED=502
FEE=2.
# A bounded categorical search, plus a local hypothesis channel.
SPACE=1
for axis in GRID.values():
    SPACE*=len(axis)


def check(h):
    if not isinstance(h,dict) or h.keys()!=GRID.keys():
        raise ValueError("axes")
    for key,values in GRID.items():
        if type(h[key]) not in (str,int,float) or h[key] not in values:
            raise ValueError(key)
    return tuple(h[k] for k in GRID)


def initial():
    for signal,policy,mode in product(GRID["signal"],GRID["policy"],t.MODES):
        yield signal,"all",-1,policy,mode,*BASE[5:]


def children(rng,parents):
    x,y=rng.sample(parents,2)
    child=[rng.choice(pair) for pair in zip(x,y)]
    i=rng.randrange(len(child))
    child[i]=rng.choice([v for v in list(GRID.values())[i] if v!=child[i]])
    return tuple(child)


def kernel(x,y):
    return exp(-.55*sum(a!=b for a,b in zip(x,y)))


def posterior(scores):
    # Gaussian process with Hamming kernel, Gaussian noise and Cholesky solves.
    keys=list(scores)
    center=mean(scores.values())
    scale=stdev(scores.values()) or 1.
    lower=[]
    z=[]
    def solve(values):
        out=[]
        for row,v in zip(lower,values):
            out.append((v-sum(a*b for a,b in zip(row,out)))/row[-1])
        return out
    for x in keys:
        v=solve(kernel(x,y) for y in keys)
        diag=sqrt(max(1e-10,1.05-sum(a*a for a in v)))
        z.append(((scores[x]-center)/scale-sum(a*b for a,b in zip(v,z)))/diag)
        lower.append(v+[diag])
    def acquisition(x):
        v=solve(kernel(x,y) for y in keys)
        return sum(a*b for a,b in zip(v,z))+1.5*sqrt(max(0,1-sum(a*a for a in v)))
    return acquisition


def signals(rows,f):
    a=rows[-1]
    prior=rows[-21:-1]
    hi=max(r[2] for r in prior)
    lo=min(r[3] for r in prior)
    lower=min(a[1],a[4])-a[3]
    upper=a[2]-max(a[1],a[4])
    f["breakout"]=int(a[4]>hi)-int(a[4]<lo)
    f["wick"]=t.sign(lower-upper) if abs(lower-upper)>f["atr"]*.5 else 0
    f["acceleration"]=t.sign(4*f["fast"]-f["slow"])


def decisions(at,features,x):
    signal,regime,session,policy,mode,delay,stop,target,end=x
    if session!=-1 and at//28800%3!=session:
        return []
    choices=[]
    for s,f in features.items():
        if regime!="all" and regime!=f["regime"]:
            continue
        d=f[signal] if signal in ("wick","breakout","acceleration") else t.outlook(signal,f,0)
        if not d or not f["fx"]:
            continue
        if policy=="aligned" and (f["relative"] is None or d*f["relative"]<=0):
            continue
        choices.append((s,dict(f,stop=f["stop"]*stop/2),-d if policy=="contrarian" else d))
    return t.rank("strength",choices,{},at)


def evaluate(frames,x):
    p=t.Portfolio()
    for at,features,rows in frames:
        order=decisions(at,features,x)
        positions=p.reserve(at,order,x[4],FEE)
        outcomes={}
        for pos in positions:
            s,d=pos["symbol"],pos["direction"]
            outcomes[s,d,"follow"]=t.trade(rows.get(s,()),at,features[s],d,False,
                delay=x[5],loss=x[6],gain=x[7],end=x[8])
        p.settle(positions,outcomes,FEE)
    result=p.report()
    result["daily"]=dict(p.daily)
    result["score"]=result["stress3_jpy"]-p.max_dd*t.INITIAL
    result["eligible"]=p.counts["filled"]>=30 and not p.counts["missing"] and len(p.daily)>=12
    return result


def discover(frames,hypotheses):
    rng=random.Random(SEED)
    trials={}
    def add(x,source):
        if x not in trials:
            trials[x]=dict(evaluate(frames,x),source=source,config=x)
    for x in initial():
        add(x,"grid")
    for h in hypotheses:
        add(check(h),"hypothesis")
    for _ in range(3):
        scores={x:r["score"] for x,r in trials.items() if r["counts"].get("filled",0)>=10}
        if len(scores)<2:
            break
        elite=sorted(scores,key=scores.get,reverse=True)[:10]
        for i in range(10):
            add(children(rng,elite),"genetic")
        acquisition=posterior(scores)
        pool=[check(unpack(i,GRID)) for i in rng.sample(range(SPACE),128)]
        for x in sorted(pool,key=acquisition,reverse=True)[:6]:
            add(x,"bayesian")
    return trials


def neighbors(x):
    for i in range(5,9):
        axis=list(GRID.values())[i]
        for j,value in enumerate(axis):
            if abs(axis.index(x[i])-j)==1:
                yield x[:i]+(value,)+x[i+1:]


def screen(results,controls,family):
    # Approximate one-sided daily lower bounds, not a proof of independence.
    daily=[]
    delta=[]
    for r,c in zip(results,controls,strict=True):
        if not r["eligible"] or c["counts"].get("missing") or r["stress3_jpy"]<=0:
            return "insufficient_or_unprofitable"
        for day,value in r["daily"].items():
            daily.append(value)
            delta.append(value-c["daily"][day])
    for series in (daily,delta):
        if len(series)<30 or mean(series)<=sqrt(2*log(2*family/.05)/len(series))*stdev(series):
            return "weak_evidence"
    return "research_only"


def months(periods):
    if len(periods)!=5 or list(periods)!=sorted(set(periods)):
        raise ValueError("five_distinct_ordered_months")
    for p in periods:
        if len(p)!=6 or not p.isascii() or not p.isdigit():
            raise ValueError("month")
        datetime.strptime(p,"%Y%m")
    return list(periods)


def read_month(period):
    with closing(sqlite3.connect((t.ROOT/"history.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        keys=dict(db.execute("SELECT symbol,digest FROM archive WHERE kind='M1' AND period=? AND state='checked'",(period,)))
    if not set(t.PAIRS)<=keys.keys():
        raise ValueError("incomplete_month")
    frames=[]
    prev=None
    coverage=Counter()
    gaps=0
    for at,rows in t.hourly(keys,period,t.PAIRS):
        if prev and prev[0]+3600==at:
            features=t.factors(prev[1])
            for s,f in features.items():
                signals(prev[1][s],f)
            coverage.update(features.keys())
            frames.append((at,features,rows))
        elif prev:
            gaps+=1
        prev=at,rows
    if not set(t.PAIRS)<=coverage.keys():
        raise ValueError("empty_symbol")
    return frames,dict(keys=keys,coverage=coverage,segments=gaps+1)


def encode(value):
    return json.dumps(value,sort_keys=True,allow_nan=False)


def run(periods,*,include_hypotheses=False,include_forward=False):
    train,*validation,final=months(periods)
    if final=="202610" or (t.ROOT/("three-layer-"+final+".local.json")).exists():
        raise ValueError("previous_replay")
    with closing(sqlite3.connect((t.ROOT/"history.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        for p in periods:
            present={row[0] for row in db.execute("SELECT symbol FROM archive WHERE kind='M1' AND period=? AND state='checked'",(p,))}
            if not set(t.PAIRS)<=present:
                raise ValueError("incomplete_month")
    root=t.ROOT/"strategy-lab"
    root.mkdir(exist_ok=True)
    hypotheses=[]
    if include_hypotheses:
        hypotheses=json.loads((root/"hypotheses.local.json").read_text(encoding="utf-8-sig"))
        if not isinstance(hypotheses,list) or len(hypotheses)>16:
            raise ValueError("hypothesis_limit")
        for h in hypotheses:
            check(h)
    from . import research_link
    forward=research_link.hypotheses(t.ROOT.parent) if include_forward else []
    plan=dict(forward=forward,periods=periods,seed=SEED,grid=GRID,hypotheses=hypotheses,version="0.5.2",
              fee_bp=FEE,baseline=BASE,dispatch=False,execution=False,total_net=None)
    ident=sha256(encode(plan).encode()).hexdigest()[:16]
    path=root/(ident+".local.json")
    report=dict(plan=plan,inputs={},status="registered")
    def save():
        if not publish_text(path,encode(report)):
            raise OSError("report_locked")
    # Refuse reuse of any month already seen by this lab as a final holdout.
    with closing(sqlite3.connect(root/"registry.sqlite3")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS seen(month TEXT PRIMARY KEY, role TEXT, run TEXT)")
        db.execute("BEGIN IMMEDIATE")
        for p in periods:
            old=db.execute("SELECT role FROM seen WHERE month=?",(p,)).fetchone()
            if old and (p==final or old[0]=="final"):
                raise ValueError("reserved_month")
            db.execute("INSERT OR IGNORE INTO seen VALUES(?,?,?)",(p,"final" if p==final else "study",ident))
    save()
    frames,report["inputs"][train]=read_month(train)
    trials=discover(frames,hypotheses+forward)
    del frames
    report["trials"]=list(trials.values())
    top=sorted((x for x,r in trials.items() if r["eligible"] and r["score"]>0),
               key=lambda x:trials[x]["score"],reverse=True)[:5]
    report.update(status="no_training_candidate",shortlist=top)
    save()
    if not top:
        return path
    candidates=sorted(set(top+[BASE]+[n for x in top for n in neighbors(x)]))
    folds={x:[] for x in candidates}
    family=len(trials)+len(candidates)
    for p in validation:
        frames,report["inputs"][p]=read_month(p)
        for x in candidates:
            folds[x].append(evaluate(frames,x))
        del frames
    report["validation"]=[dict(config=x,folds=v) for x,v in folds.items()]
    verdicts=[]
    for x in top:
        reason=screen(folds[x],folds[BASE],family)
        nearby=list(neighbors(x))
        stable=sum(all(r["eligible"] and r["stress3_jpy"]>0 for r in folds[y]) for y in nearby)
        if reason=="research_only" and stable*2<len(nearby):
            reason="unstable"
        verdicts.append(dict(config=x,status=reason,stable=stable,total=len(nearby)))
    report.update(verdicts=verdicts,status="validation_rejected",family=family)
    save()
    chosen=next((v["config"] for v in verdicts if v["status"]=="research_only"),None)
    if chosen is None:
        return path
    report.update(status="frozen",chosen=chosen)
    save()
    frames,report["inputs"][final]=read_month(final)
    result=evaluate(frames,chosen)
    control=evaluate(frames,BASE)
    report.update(final=result,control=control,status="holdout_inconclusive")
    if (result["eligible"] and not control["counts"].get("missing")
            and result["stress3_jpy"]>0 and result["modeled_jpy"]>max(0,control["modeled_jpy"])):
        report["status"]="needs_tick_and_forward_confirmation"
    save()
    research_link.publish(t.ROOT.parent,ident,report)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("months",nargs=5)
    parser.add_argument("--include-hypotheses",action="store_true")
    parser.add_argument("--include-forward",action="store_true")
    args=parser.parse_args()
    run(args.months,include_hypotheses=args.include_hypotheses,include_forward=args.include_forward)
