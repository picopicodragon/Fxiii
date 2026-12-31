"""Causal joint entry/exit selection. No order, network or broker interfaces."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import sqrt, isfinite
from statistics import fmean
from functools import lru_cache
import random

from . import allocation, exit_book as law, market_feed, mt4_bars as mt, three_layer as t


@lru_cache(maxsize=8192)
def gap_minutes(first, end):
    """Count missing tradable M1 intervals in [first, end). No fabricated bars."""
    if first%60 or end%60 or end<first:
        raise ValueError("minute_order")
    if end-first+60>4*86400:
        raise ValueError("price_gap")
    n=0
    for t0 in range(first,end,60):
        if market_feed.expected_session(t0)=="open":
            n+=1
            if n>mt.SHORT_GAP_MINUTES:
                raise ValueError("price_gap")
    return n


def fill_bar(rows, at, planned, lag):
    """No fill inside a gap. A delayed entry cannot cross market close."""
    prev=at-60*lag
    for ms,op,_,_,_ in rows:
        if ms<planned*1000:
            prev=ms//1000+60
            continue
        if ms==planned*1000:
            return planned,op
        if ms%60000:
            return None
        minute=ms//1000
        if (minute>=at+3600 or minute-prev>60*mt.SHORT_GAP_MINUTES or
                any(market_feed.expected_session(t0)!="open"
                    for t0 in range(planned,minute+60,60))):
            return None
        return minute,op
    return None


def observe(at, fs, learned):
    """L1 has no concept of an admissible strategy, exit or trade."""
    out={}
    for s,f in fs.items():
        votes={k:t.outlook(k,f,learned.get(s,0)) for k in t.L1 if k!="none"}
        votes["none"]=0
        votes.update({k:f.get(k) for k in ("wick","breakout","acceleration")})
        out[s]=dict(at=at,votes=votes,frames=f.get("mt4",{}),relative=f["relative"],
                    regime=f["regime"],trend=t.sign(f["slow"]),atr=f["atr"],
                    price=f["price"],fx=f.get("fx"),fast=f["fast"],slow=f["slow"],
                    volume=f.get("tick_ratios",{}),window_gaps=f.get("window_gaps",0))
    return out


def context(row, extra, previous):
    data=dict(at=row["at"],relative=row["relative"],trend=row["trend"],regime=row["regime"])
    activity=row["volume"].get("H1")
    if activity is not None:
        data["activity"]=activity
        if previous is not None:
            data["slope"]=activity-previous
    if extra:
        if set(extra)-{"at","ai","fundamental","technical","mood","edge","thesis",
                       "volume_thesis","universe","spread","rollover","rrl"}:
            raise ValueError("unknown_observation")
        if extra.get("at")!=row["at"]:
            raise ValueError("unconfirmed_input")
        data.update(extra)
    return law.observed(data,row["at"])


@dataclass(frozen=True)
class Offer:
    i: int
    symbol: str
    side: int
    relation: str
    aligned: bool
    regime: str
    score: float
    delay: int
    scale: float

    def cell(self):
        return self.i,self.relation,self.aligned,self.regime


def options(at, evidence, panel, seed, rules, counts, *, research=False):
    """L2 sees both sides even when no L1 expert votes for either."""
    clock=mt.broker_time(at)
    for i,x in panel.items():
        for s,r in evidence.items():
            required=("price","atr") if research else ("price","atr","fx")
            if not all(r[k] and isfinite(r[k]) and r[k]>0 for k in required):
                counts["market_missing"]+=1
                continue
            if x["session"] not in (-1,clock//28800%3):
                counts["session"]+=1
                continue
            if x["regime"] not in ("all",r["regime"]):
                counts["strategy_regime"]+=1
                continue
            if x["policy"]=="fixed" and s!="USDJPY":
                counts["fixed_pair"]+=1
                continue
            ratio=r["volume"].get(x.get("volume_tf","H1"))
            if "volume_tf" in x:
                if ratio is None:
                    counts["unobserved_volume"]+=1
                    continue
                if x["volume_filter"]=="above_median" and ratio<=1:
                    counts["volume_filter"]+=1
                    continue
            d=r["votes"].get(x["signal"])
            for side in (-1,1):
                relation=("missing" if d is None else "neutral" if not d else
                          "agree" if d==side else "oppose")
                align=mt.aligned(r["frames"],side,"aligned")
                rel=None if r["relative"] is None else t.sign(side*r["relative"])
                facts=dict(hour=clock//3600%24,weekday=(clock//86400+3)%7,
                           regime=int(r["regime"]=="trend"),session=clock//28800%3,
                           side=side,strength=rel,alignment=side*sum(r["frames"].values()),
                           volume=None if ratio is None else int(ratio>1.5)-int(ratio<.7))
                actions={rule["action"] for rule in rules if rule["id"]==i and
                         all(facts.get(k)==v for k,v in rule["when"].items())}
                if "stop" in actions:
                    counts["manual_stop"]+=1
                    continue
                # Strategy preferences are soft priors. Closed evidence can outweigh them.
                policy=x["policy"]
                directional=side*(d or 0)*(-1 if policy=="contrarian" else 1)
                consensus=sum((v or 0)*side for v in r["votes"].values())/len(r["votes"])
                prior=directional+.4*consensus+.2*(rel or 0)
                if x["frames"]=="aligned" and r["frames"]:
                    prior+=.4 if align else -.2
                if policy=="recent":
                    prior+=.3*side*(r["votes"].get("online") or 0)
                if policy=="regime":
                    prior+=.3*side*r["trend"]*(1 if r["regime"]=="trend" else -1)
                if policy=="aligned":
                    prior+=.4*(rel or 0)
                if policy=="random":
                    prior=random.Random(f"{seed}/{at}/{s}/{i}/{side}").uniform(-1,1)
                if "use" in actions:
                    prior+=.25
                counts[relation]+=1
                counts["unaligned"]+=int(not align)
                yield Offer(i,s,side,relation,align,r["regime"],prior,x["delay"],
                            .5 if "reduce" in actions else 1.)


class Memory:
    """Only completed, single-entry paired shadows contribute feedback."""
    def __init__(self):
        self.cells=defaultdict(lambda:deque(maxlen=72))
        self.unresolved=Counter()
        self.direction=defaultdict(lambda:deque(maxlen=72))

    def record(self,offer,arm,net,fee):
        self.cells[offer.cell(),arm].append(net)
        if arm=="ATR_BRACKET":
            self.direction[offer.symbol].append(offer.side*(net+fee))

    def learned(self):
        return {s:t.sign(sum(v)) for s,v in self.direction.items() if len(v)>=12}

    def lower(self,offer,arm,minimum):
        seq=self.cells.get((offer.cell(),arm),())
        if len(seq)<minimum or self.unresolved[offer.cell(),arm]:
            return None
        mean=fmean(seq)
        return mean-sqrt(sum((x-mean)**2 for x in seq)/(len(seq)*(len(seq)-1)))*2


def admission(account,offer,x,r,fee,arm):
    bp=x["stop"]*r["atr"]/r["price"]*10000
    if arm in law.MESH:
        bp=2*r["atr"]/r["price"]*10000
    elif arm=="wide":
        bp*=1.25
    elif arm=="UNIFIED":
        bp=25
    elif arm.startswith(("UNIVERSE_","VOLUME_")):
        bp=30
    if bp<=fee:
        return None
    p=allocation.allocate(offer.symbol,r["price"],r["fx"],bp,fee,
        account.equity,account.peak,account.opening,[],allocation.PAPER,
        mode=x["mode"],quality=min(1.,max(.25,abs(r["slow"])/bp)),complete=True)
    units=int(round(p["lots"]*100)*offer.scale)
    if arm=="V2/PARTIAL":
        units-=units%2
    return units/100 or None


class Study:
    """A single funded slot and independent matched shadow paths on the same clock."""
    def __init__(self,panel,arms,seed,cfg,fee):
        self.panel,self.arms,self.seed=panel,law.catalogue(arms),seed
        self.cfg=cfg
        self.fee=fee+cfg["slippage_bp"]
        self.memory=Memory()
        self.prior={}
        self.active=[]
        self.phase=None
        self.last=None
        self.phases={}
        self.account=t.Portfolio()
        self.previous=None
        self.blocked=False

    def boundary(self,phase):
        if phase==self.phase:
            return
        if self.phase:
            if self.phase=="training":
                for o,pos,funded,_ in self.active:
                    if not funded:
                        self.memory.unresolved[o.cell(),pos.arm]+=1
            self.phases[self.phase]=self.summary()
            if phase in self.phases:
                raise ValueError("phase_order")
        self.phase=phase
        self.counts=Counter()
        self.results=defaultdict(Counter)
        self.paired=defaultdict(Counter)
        self.gap_audit=defaultdict(Counter)
        self.cohorts={}
        self.mark_peak=t.INITIAL
        self.mark_dd=0.
        self.active=[]
        self.previous=None
        self.account=t.Portfolio()
        self.blocked=False

    def compare(self,entry,arm,value):
        # One sampled L2 entry per timestamp. Keep the same-entry control
        # until the last alternative resolves, even across calendar boundaries.
        group=self.cohorts.get(entry)
        if group is None:
            return
        group["remaining"]-=1
        if arm=="ATR_BRACKET":
            group["base"]=value
        else:
            group["other"][arm]=value
        if "base" in group:
            base=group["base"]
            for name,v in group["other"].items():
                if base is None or v is None:
                    self.paired[name]["unresolved"]+=1
                else:
                    self.paired[name].update(n=1,delta_bp=v-base,
                                             wins=int(v>base),losses=int(v<base))
            group["other"].clear()
        if not group["remaining"]:
            del self.cohorts[entry]

    def summary(self):
        live=[dict(id=o.i,symbol=o.symbol,side=o.side,arm=pos.arm,
                   funded=funded,opened=pos.opened,remaining=pos.remaining,
                   partial_bp=pos.realized,peak=pos.peak,mark_bp=pos.prev,
                   gap_minutes=pos.gap_minutes,entry_delay=pos.entry_delay,
                   window_gaps=pos.window_gaps,observed_until=pos.last)
              for o,pos,funded,gross in self.active]
        comparable=not self.blocked and not any(x["funded"] for x in live)
        return dict(account=self.account.report(),censored=live,counts=self.counts,
                    by_exit=dict(self.results),complete=comparable,gap_audit=dict(self.gap_audit),
                    vs_bracket=dict(self.paired),open_comparisons=len(self.cohorts),
                    marked_close_drawdown=self.mark_dd,
                    eligible_for_comparison=bool(comparable and self.counts["closed"]))

    def decide(self,at,fs,extra=None,explore=True):
        if self.last is not None and self.last>=at:
            raise ValueError("chronology")
        self.last=at
        evidence=observe(at,fs,self.memory.learned())
        contexts={s:context(r,(extra or {}).get(s),self.prior.get(s)) for s,r in evidence.items()}
        self.prior={s:r["volume"].get("H1") for s,r in evidence.items()}
        clock=mt.broker_time(at)
        book=self.account
        if book.day!=clock//86400:
            book.day=clock//86400
            book.opening=book.equity
        counts=Counter()
        offers=list(options(at,evidence,self.panel,self.seed,self.cfg["rules"],counts))
        occupied=self.blocked or any(b for _,_,b,_ in self.active)
        best=None
        shadows=[]
        # Rotate entry hypotheses, independent of observed profits. All available
        # exits receive identical side, order time and entry in the comparison.
        if offers and explore:
            rng=random.Random(f"probe/{self.seed}/{at}")
            probe=rng.choice(offers) if at//3600%2 else max(offers,key=lambda o:o.score)
            for name in self.arms:
                if any(contexts[probe.symbol].get(k) is None for k in law.required(name)):
                    self.results[name]["missing_evidence"]+=1
                else:
                    shadows.append((probe,name,False,self.fee,1.))
        ranked=[]
        if not occupied:
            # Equal context keys have the same exit history. Keep the best
            # admissible symbol in each, with fallback after a risk refusal.
            by_cell=defaultdict(list)
            for o in offers:
                by_cell[o.cell()].append(o)
            for cell,group in by_cell.items():
                group.sort(key=lambda o:(-o.score,o.symbol,o.side))
                for arm in self.arms:
                    lower=self.memory.lower(group[0],arm,self.cfg["minimum"])
                    if lower is None:
                        counts["untrained"]+=1
                        continue
                    switch=self.cfg["switch_bp"] if self.previous not in (None,(cell[0],arm)) else 0.
                    if lower<=switch:
                        counts["below_pass"]+=1
                        continue
                    for o in group:
                        if any(contexts[o.symbol].get(k) is None for k in law.required(arm)):
                            counts["evidence"]+=1
                            continue
                        fee=self.fee+switch
                        lots=admission(book,o,self.panel[o.i],evidence[o.symbol],fee,arm)
                        if lots is None:
                            counts["allocation"]+=1
                            continue
                        value=lower-switch+.1*o.score
                        if value>0:
                            ranked.append((value,o,arm,fee,lots))
                        break
            ranked.sort(key=lambda item:-item[0])
            if ranked:
                _,o,arm,fee,lots=ranked[0]
                best=(o,arm,True,fee,lots)
        self.counts.update(counts)
        self.counts["decisions"]+=1
        reason="unresolved" if self.blocked else "hold" if occupied else "enter" if best else "pass"
        self.counts[reason]+=1
        trace=dict(at=at,phase=self.phase,l1=evidence,counts=counts,reason=reason,
                   available=len(offers),eligible=len(ranked),
                   alternatives=[dict(score=v,offer=o.__dict__,exit=arm,fee=fee,lots=lots)
                                 for v,o,arm,fee,lots in ranked[:5]],
                   probe=shadows[0][0].__dict__ if shadows else None)
        return contexts,shadows+([best] if best else []),trace

    def missing(self,arm,funded):
        if funded:
            self.blocked=True
            self.counts["unresolved"]+=1
        else:
            self.results[arm]["missing"]+=1

    def audit_close(self,pos,funded,gross):
        # Frozen trades, not re-sized alternative accounts. Never train on scenarios.
        a=self.gap_audit["funded" if funded else pos.arm]
        touched=bool(pos.entry_delay or pos.gap_minutes or pos.window_gaps)
        adverse=pos.realized if pos.adverse_bp is None else min(pos.realized,pos.adverse_bp)
        a.update(closed=1,affected=int(touched),strict_n=int(not touched),
                 normal_bp=pos.realized,adverse_bp=adverse,
                 strict_bp=0. if touched else pos.realized)
        if funded:
            a.update(normal_jpy=pos.realized*gross/10000,adverse_jpy=adverse*gross/10000,
                     strict_jpy=0. if touched else pos.realized*gross/10000)

    def process(self,at,fs,rows,contexts,orders,learn=True,*,matched=True):
        events=[]
        queue=[]
        if matched and any(not b and name=="ATR_BRACKET" for _,name,b,_,_ in orders):
            self.cohorts[at]=dict(remaining=sum(not b for _,_,b,_,_ in orders),other={})
        for o,name,funded,fee,lots in orders:
            start=at+60*(o.delay+self.cfg["latency"])
            s=o.symbol
            planned=start
            fill=fill_bar(rows.get(s,()),at,planned,fs[s].get("last_lag",0))
            if fill is None:
                closed=market_feed.expected_session(planned)!="open"
                if closed and funded:
                    self.counts["closed_session"]+=1
                else:
                    self.missing(name,funded)
                if not funded:
                    self.compare(at,name,None)
                    if learn and not closed:
                        self.memory.unresolved[o.cell(),name]+=1
                events.append(dict(status="missing_entry",scheduled=planned,closed_session=closed,
                                   arm=name,id=o.i,symbol=s,side=o.side,funded=funded))
                continue
            start,entry=fill
            x=self.panel[o.i]
            f=fs[s]
            if funded:
                # Recheck size at actual fill price; do not increase committed lots.
                size=admission(self.account,o,x,dict(f,price=entry),fee,name)
                if not size:
                    self.counts["refused"]+=1
                    continue
                lots=min(lots,size)
                self.previous=(o.i,name)
            pos=law.Position(s,o.side,entry,start,f["atr"],x["stop"]*f["atr"],
                             x["target"]*f["atr"],fee,name,contexts[s],lots)
            pos.decision=at
            pos.entry_delay=(start-planned)//60
            pos.window_gaps=f.get("window_gaps",0)
            audit=self.gap_audit["funded" if funded else name]
            if pos.entry_delay:
                audit.update(delayed_entries=1,delay_minutes=pos.entry_delay)
            if pos.window_gaps:
                audit["partial_window"]+=1
            gross=lots*allocation.PAPER.size*entry*f["fx"] if funded else 0.
            if funded:
                self.account.max_lev=max(self.account.max_lev,gross/self.account.equity)
            self.active.append((o,pos,funded,gross))
            events.append(dict(status="entry",at=start,price=entry,arm=name,id=o.i,
                               scheduled=planned,entry_delay=pos.entry_delay,window_gaps=pos.window_gaps,
                               symbol=s,side=o.side,funded=funded,lots=lots,fee=fee))
        for o,pos,funded,gross in self.active:
            s=o.symbol
            try:
                for ms,op,hi,lo,cl in rows.get(s,()):
                    minute=ms//1000
                    if minute<max(at,pos.opened):
                        continue
                    if minute>=at+3600 or minute<pos.last:
                        raise ValueError("minute_order")
                    if ms%60000:
                        raise ValueError("minute_order")
                    gap=gap_minutes(pos.last,minute) if minute!=pos.last else 0
                    if gap:
                        self.gap_audit["funded" if funded else pos.arm].update(
                            resumed=1,missing_minutes=gap)
                    ev=pos.bar(minute+60,op,hi,lo,cl,contexts.get(s,{"at":at}),gap=gap)
                    if ev:
                        events.append(dict(ev,id=o.i,arm=pos.arm,funded=funded,
                                           gap_minutes=pos.gap_minutes,entry_delay=pos.entry_delay,
                                           window_gaps=pos.window_gaps,
                                           symbol=s,side=o.side,opened=pos.opened))
                        if funded:
                            b=self.account
                            gain=gross*ev["bp"]/10000
                            b.equity+=gain
                            b.peak=max(b.peak,b.equity)
                            b.max_dd=max(b.max_dd,1-b.equity/b.peak)
                            b.extra_cost+=gross*ev["fraction"]*pos.cost*2/10000
                            b.turnover+=pos.lots*ev["fraction"]
                            b.daily[b.day]+=gain
                            b.counts["filled"]+=1
                    if funded:
                        marked=self.account.equity+pos.remaining*pos.prev*gross/10000
                        self.mark_peak=max(self.mark_peak,marked)
                        self.mark_dd=max(self.mark_dd,1-marked/self.mark_peak)
                    if pos.reason:
                        break
                if not pos.reason and pos.last<at+3600:
                    # Do not advance pos.last: the next hour must count the entire gap.
                    gap_minutes(pos.last,at+3600)
            except ValueError as error:
                self.missing(pos.arm,funded)
                if not funded:
                    self.compare(pos.decision,pos.arm,None)
                    if learn:
                        self.memory.unresolved[o.cell(),pos.arm]+=1
                events.append(dict(status="unresolved",id=o.i,arm=pos.arm,
                                   symbol=s,side=o.side,funded=funded,reason=str(error),opened=pos.opened))
                continue
            if not pos.reason:
                queue.append((o,pos,funded,gross))
                continue
            self.audit_close(pos,funded,gross)
            if funded:
                self.counts["closed"]+=1
                self.counts["closed_"+pos.reason]+=1
            else:
                self.compare(pos.decision,pos.arm,pos.realized)
                self.results[pos.arm].update(n=1,net_bp=pos.realized,
                   stress_bp=pos.realized-2*pos.cost,seconds=pos.last-pos.opened)
                if learn:
                    self.memory.record(o,pos.arm,pos.realized,pos.cost)
        self.active=queue
        return events
