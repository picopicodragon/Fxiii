"""Chronological three-layer research on closed M1 bars. Paper JPY only."""
import argparse
from bisect import bisect_left
from operator import itemgetter
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import datetime, timezone
import heapq
from itertools import groupby, product
import json
import math
import random
import sqlite3
from statistics import mean
import time

from . import allocation as cap
from .history import ROOT, PAIRS, digest, records
from .status_file import publish_text

L1=("none","trend","reverse","fast","relative","consensus","online")
L2=("fixed","strength","contrarian","recent","regime","random","pass")
MODES=("fixed","risk","adaptive")
BOOKS=("follow","fade","wait_follow","wait_fade")
INITIAL=1000000.
FEE_BP=2.0


def sign(x):
    return (x>0)-(x<0)


def factors(data,*,observed_window=False):
    result={}
    for s,rows in data.items():
        # A research window has already been checked against the observation clock.
        if len(rows)!=60 or (not observed_window and any(
                b[0]-a[0]!=60000 for a,b in zip(rows,rows[1:]))):
            continue
        p=rows[-1][4]
        atr=mean(max(a[4],b[2])-min(a[4],b[3]) for a,b in zip(rows[-15:],rows[-14:]))
        if atr<=0:
            continue
        result[s]=dict(price=p,slow=math.log(p/rows[0][1])*10000,
                       fast=math.log(p/rows[-15][1])*10000,atr=atr,
                       stop=20000*atr/p)
    for s,f in result.items():
        def strength(currency):
            values=[(1 if peer[:3]==currency else -1)*g["slow"] for peer,g in result.items()
                    if s!=peer and currency in (peer[:3],peer[3:])]
            return mean(values) if len(values)>=2 else None
        a,b=strength(s[:3]),strength(s[3:])
        f["relative"]=a-b if None not in (a,b) else None
        f["regime"]="trend" if abs(f["slow"])>f["stop"] else "range"
        q=s[3:]
        f["fx"]=1. if q=="JPY" else result.get(q+"JPY",{}).get("price")
        if q=="MXN" and "USDMXN" in result and "USDJPY" in result:
            f["fx"]=result["USDJPY"]["price"]/result["USDMXN"]["price"]
    return result


def outlook(name,f,learned):
    slow,fast=sign(f["slow"]),sign(f["fast"])
    rel=sign(f["relative"]) if f["relative"] is not None else None
    if name=="none":
        return 1
    if name=="relative":
        return rel
    if name=="consensus":
        return None if rel is None else slow if slow==fast==rel else 0
    if name=="online":
        return learned
    return {"trend":slow,"fast":fast,"reverse":-slow}[name]


def trade(rows,at,f,side,wait,*,delay=None,loss=2,gain=1.5,end=30):
    return path(rows,at,f,side,wait,delay=delay,loss=loss,gain=gain,end=end)[0]


def path(rows,at,f,side,wait,*,delay=None,loss=2,gain=1.5,end=30,detail=None):
    """Sorted M1 rows may be sparse. Require only entry through actual exit."""
    offset=(6 if wait else 1) if delay is None else delay
    if not 1<=offset<=end<60:
        raise ValueError("outside_hour")
    first=bisect_left(rows,(at+offset*60)*1000,key=itemgetter(0))
    entry=None
    adverse=favorable=0.
    cause="timeout"
    for i in range(offset,end+1):
        j=first+i-offset
        if j>=len(rows) or rows[j][0]!=(at+i*60)*1000:
            return None,("empty" if not rows else "entry" if entry is None else "exit")
        _,o,h,l,c=rows[j]
        if entry is None:
            entry=o
        stop=entry-side*loss*f["atr"]
        target=entry+side*gain*f["atr"]
        # Stop first on ambiguous OHLC paths. Gaps through stops use the worse open.
        if (l<=stop if side==1 else h>=stop):
            cause="stop"
            close=min(stop,o) if side==1 else max(stop,o)
            break
        if (h>=target if side==1 else l<=target):
            cause="target"
            close=target
            break
        close=c
        if detail is not None:
            adverse=min(adverse,side*(l-entry),side*(h-entry))
            favorable=max(favorable,side*(l-entry),side*(h-entry))
    if detail is not None:
        # No intrabar ordering assumption beyond stop-first. Only include the
        # actual fill and open for a trigger bar, never its post-exit extrema.
        scale=10000/f["price"]
        detail.update(mae=-min(adverse,side*(close-entry),side*(o-entry))*scale,
                      mfe=max(favorable,side*(close-entry))*scale,
                      minutes=i-offset+1,exit=cause)
    return 10000*side*(close-entry)/f["price"],None


def rank(policy,choices,history,at):
    if policy=="pass":
        return []
    if policy=="random":
        rng=random.Random(at)
        out=[(s,f,d,rng.choice(BOOKS)) for s,f,d in choices]
        rng.shuffle(out)
        return out
    pool=[]
    for s,f,side in choices:
        strength=abs(f["slow"])/f["stop"]
        if policy=="fixed":
            if s!="USDJPY":
                continue
            book="follow"
        elif policy=="strength":
            book="follow"
        elif policy=="contrarian":
            book="fade"
        else:
            scope=f["regime"] if policy=="regime" else "all"
            scores=[]
            for b in BOOKS:
                seq=history[s,side,scope,b]
                if len(seq)>=12:
                    scores.append((sum(seq)/(len(seq)+12),b))
            if not scores or max(scores)[0]<=0:
                continue
            strength,book=max(scores)
        pool.append((-strength,s,f,side,book))
    return [(s,f,d,b) for _,s,f,d,b in sorted(pool,key=lambda p:(p[0],p[1]))]


class Portfolio:
    def __init__(self):
        self.equity=self.peak=self.opening=INITIAL
        self.day=-1
        self.counts=Counter()
        self.max_dd=self.max_lev=self.turnover=0.
        self.daily=defaultdict(float)
        self.extra_cost=0.

    def reserve(self,at,ordered,mode,cost):
        if at//86400!=self.day:
            self.day=at//86400
            self.opening=self.equity
        positions=[]
        for s,f,d,b in ordered:
            if len(positions)>=cap.LIMITS["positions"]:
                break
            quality=min(1.,max(.25,abs(f["slow"])/f["stop"]))
            p=cap.allocate(s,f["price"],f["fx"],f["stop"],cost,self.equity,
                    self.peak,self.opening,positions,cap.PAPER,mode=mode,quality=quality,complete=True)
            if not p["lots"]:
                self.counts[p["reason"]]+=1
                continue
            p.update(direction=d,book=b)
            positions.append(p)
            self.max_lev=max(self.max_lev,p["leverage"])
        self.counts["allocated" if positions else "pass"]+=1
        return positions

    def settle(self,positions,outcomes,cost):
        pnl=0.
        for p in positions:
            move=outcomes[p["symbol"],p["direction"],p["book"]]
            if move is None:
                self.counts["missing"]+=1
                pnl-=p["risk"]
                self.extra_cost+=p["gross"]*2*cost/10000
                continue
            self.extra_cost+=p["gross"]*2*cost/10000
            self.turnover+=p["lots"]
            self.counts["filled"]+=1
            pnl+=p["gross"]*(move-cost)/10000
        self.equity+=pnl
        self.peak=max(self.peak,self.equity)
        self.max_dd=max(self.max_dd,1-self.equity/self.peak)
        self.daily[self.day]+=pnl

    def report(self):
        return dict(counts=dict(self.counts),modeled_jpy=round(self.equity-INITIAL,2),
            stress3_jpy=round(self.equity-INITIAL-self.extra_cost,2),
            max_drawdown=self.max_dd,peak_leverage=self.max_lev,
            lots=round(self.turnover,4),days=len(self.daily),total_net=None)


def resolve(db,period,symbols=PAIRS):
    """Pick one complete granularity for every symbol. Never mix revisions."""
    if period[:4]<"2010" or len(period) not in (4,6) or not period.isascii() or not period.isdigit():
        raise ValueError("period")
    datetime.strptime(period,"%Y%m" if len(period)==6 else "%Y")
    for source in dict.fromkeys((period,period[:4])):
        keys=dict(db.execute("SELECT symbol,digest FROM archive WHERE kind='M1' AND period=? AND state='checked'",(source,)))
        if all(keys.get(s) for s in symbols):
            return source,{s:keys[s] for s in symbols}
    raise ValueError("incomplete_month")


def clip(rows,period):
    # Legacy input labels are fixed EST. MT4 calendar slicing is separate.
    if len(period)==4:
        yield from rows
        return
    year,month=int(period[:4]),int(period[4:])
    start=int(datetime(year,month,1,5,tzinfo=timezone.utc).timestamp())*1000
    end=int(datetime(year+int(month==12),month%12+1,1,5,tzinfo=timezone.utc).timestamp())*1000
    for r in rows:
        if r[0]>=end:
            break
        if r[0]>=start:
            yield r


def hourly(keys,period,symbols,source=None):
    source=source or period
    if source not in (period,period[:4]):
        raise ValueError("wrong_year")
    def stream(symbol):
        key=keys[symbol]
        if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("digest")
        raw=(ROOT/(key+".zip")).read_bytes()
        if digest(raw)!=key:
            raise ValueError("checksum")
        for r in clip(records(raw,symbol,"M1",source,month=period if source!=period else None),period):
            yield r[0],symbol,r
    streams=[stream(s) for s in sorted(symbols)]
    for hour,items in groupby(heapq.merge(*streams),lambda r:r[0]//3600000):
        group=defaultdict(list)
        for _,s,row in items:
            group[s].append(row)
        yield hour*3600,group


def simulate(hours,start):
    portfolios={key:Portfolio() for key in product(L1,L2,MODES)}
    past=defaultdict(lambda:deque(maxlen=72))
    previous=None
    counts=Counter()
    coverage=Counter()
    books=defaultdict(Counter)
    for at,rows in hours:
        before=previous
        previous=at,rows
        if not before or at-before[0]!=3600:
            counts["segments"]+=1
            continue
        features=factors(before[1])
        orders={}
        if at>=start:
            counts["hours"]+=1
            coverage.update(features.keys())
            for l1 in L1:
                choices=[]
                for s,f in sorted(features.items()):
                    seq=past[s,1,"all","follow"]
                    other=past[s,1,"all","fade"]
                    learned=sign(sum(seq)-sum(other)) if min(len(seq),len(other))>=12 else 0
                    side=outlook(l1,f,learned)
                    if side:
                        choices.append((s,f,side))
                for policy in L2:
                    ordered=rank(policy,choices,past,at)
                    for mode in MODES:
                        key=l1,policy,mode
                        orders[key]=portfolios[key].reserve(at,ordered,mode,FEE_BP)
        else:
            counts["warmup"]+=1

        # No current bar or current outcome enters ordering or sizing.
        outcomes={}
        for s,f in features.items():
            for side in (1,-1):
                for wait in (False,True):
                    value=trade(rows.get(s,()),at,f,side,wait)
                    for d,name in ((side,"follow"),(-side,"fade")):
                        b=("wait_" if wait else "")+name
                        outcomes[s,d,b]=value
                        if value is not None:
                            for scope in ("all",f["regime"]):
                                past[s,d,scope,b].append(value-FEE_BP)
                    if at>=start:
                        bucket=books[s+("/buy" if side==1 else "/sell")+("/wait" if wait else "/early")]
                        if value is None:
                            bucket["missing"]+=1
                        else:
                            bucket["n"]+=1
                            bucket["net_bp"]+=value-FEE_BP
        for key,positions in orders.items():
            portfolios[key].settle(positions,outcomes,FEE_BP)
    if not counts["hours"] or not coverage:
        raise ValueError("no_evaluation")
    results={"/".join(k):v.report() for k,v in portfolios.items()}
    for (a,b,m),p in portfolios.items():
        row=results["/".join((a,b,m))]
        row["delta_jpy"]={label:round(p.equity-portfolios[k].equity,2) for label,k in (
            ("long_bias",("none",b,m)),("single_pair",(a,"fixed",m)),
            ("random",(a,"random",m)),("fixed_lot",(a,b,"fixed")))}
    return dict(counts=counts,coverage=coverage,results=results,counterfactual=books,
                evaluation_start=start,limits=cap.LIMITS,contract=vars(cap.PAPER),initial_jpy=INITIAL,
                cost_bp=FEE_BP,source="HistData_M1_proxy",execution=False,dispatch=False)


def run(period):
    date=datetime.strptime(period,"%Y" if len(period)==4 else "%Y%m").replace(tzinfo=timezone.utc)
    if len(period) not in (4,6) or not period.isascii() or not period.isdigit():
        raise ValueError("period")
    start=int(date.timestamp())+18000+7*86400
    with closing(sqlite3.connect((ROOT/"history.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        source,keys=resolve(db,period)
    from .history_periods import reserve
    reserve(ROOT,period,"three_layer")
    # Release the archive reader before opening any compressed data.
    report=simulate(hourly(keys,period,PAIRS,source),start)
    report.update(period=period,archive_period=source,digests=keys,finished=time.time(),version="0.5.9")
    payload=json.dumps(report,allow_nan=False,sort_keys=True)
    if not publish_text(ROOT/("three-layer-"+period+".local.json"),payload):
        raise OSError("report_locked")
    summary={k:report[k] for k in ("period","finished","counts","source","execution","version")}
    summary["rows"]={k:v for k,v in report["results"].items()
                     if k.startswith(("consensus/regime/","trend/strength/")) or k in (
                     "none/regime/adaptive","consensus/fixed/adaptive","consensus/random/adaptive",
                     "trend/strength/adaptive","consensus/pass/adaptive")}
    if not publish_text(ROOT.parent/"three-layer.local.json",json.dumps(summary,allow_nan=False)):
        raise OSError("summary_locked")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("period")
    run(parser.parse_args().period)
