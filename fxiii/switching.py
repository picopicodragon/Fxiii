"""Chronological paper accounts. Only closed, previous hours may train L2."""
from collections import Counter, defaultdict, deque
from math import sqrt
import random

from . import coverage as c, mt4_bars as mt, opportunity as op

t=c.t
FEE=c.lab.FEE
POLICIES=("ensemble","legacy","challenger","recent","regime","context","learned","random","fixed","pass")
LOOKBACK=90*86400
WINDOW=72
MINIMUM=12


class Sample:
    """Bound both the age and the number of counterfactual observations."""
    def __init__(self):
        self.items=deque()
        self.n=self.gaps=0
        self.total=self.squares=0.

    def prune(self,at):
        while self.items and (len(self.items)>WINDOW or self.items[0][0]<at-LOOKBACK):
            _,v=self.items.popleft()
            if v is None:
                self.gaps-=1
            else:
                self.n-=1
                self.total-=v
                self.squares-=v*v

    def add(self,at,value):
        self.items.append((at,value))
        if value is None:
            self.gaps+=1
        else:
            self.n+=1
            self.total+=value
            self.squares+=value*value
        self.prune(at)

    def estimate(self,at):
        self.prune(at)
        if self.items and self.items[-1][0]+3600>at:
            raise ValueError("unsettled_sample")
        if self.n<MINIMUM or self.gaps:
            return None
        avg=self.total/self.n
        deviation=sqrt(max(0.,self.squares/self.n-avg*avg))
        return avg-deviation/sqrt(self.n)


def context(clock,order):
    # Context of the leading proposal, computed before allocating capital.
    _,f,d,_=order[0]
    rel=f["relative"]
    volume=f.get("tick_ratios",{}).get("H1")
    return (f["regime"],clock//28800%3,None if rel is None else t.sign(rel*d),
            None if volume is None else int(volume>1))


def vector(clock,order):
    """Bounded features from the current leading proposal and closed bars only."""
    _,f,d,_=order[0]
    regime,session,rel,volume=context(clock,order)
    return (int(regime=="trend"),session,rel,volume,
            max(-2.,min(2.,d*f["slow"]/f["stop"])),
            max(-2.,min(2.,d*f["fast"]/f["stop"])),
            min(2.,f["stop"]/10))


def distance(a,b):
    return sum(float(x!=y) if j<4 else (x-y)**2
               for j,(x,y) in enumerate(zip(a,b,strict=True)))


def nearest(rows,at,features):
    if rows and rows[-1][0]+3600>at:
        raise ValueError("unsettled_neighbours")
    while rows and rows[0][0]<at-LOOKBACK:
        rows.popleft()
    if len(rows)<MINIMUM:
        return None
    neighbours=sorted(rows,key=lambda r:distance(features,r[1]))[:MINIMUM]
    if any(y is None for _,_,y in neighbours):
        return None
    avg=sum(y for _,_,y in neighbours)/MINIMUM
    return avg-sqrt(sum((y-avg)**2 for _,_,y in neighbours))/MINIMUM


class Learner:
    def __init__(self):
        self.samples=defaultdict(Sample)
        self.neighbours=defaultdict(lambda:deque(maxlen=WINDOW))

    def groups(self,i,state):
        return (self.samples[i,()],self.samples[i,state[:1]],self.samples[i,state])

    def observe(self,at,i,state,value,features):
        self.neighbours[i].append((at,features,value))
        for group in self.groups(i,state):
            group.add(at,value)

    def predict(self,at,i,state,features):
        groups=self.groups(i,state)
        recent,regime,local=(g.estimate(at) for g in groups)
        # Partial pooling of the sparse exact state with its broader regime.
        model=None
        if local is not None:
            weight=groups[2].n/(groups[2].n+MINIMUM)
            model=weight*local+(1-weight)*(regime if regime is not None else 0.)
        learned=nearest(self.neighbours[i],at,features)
        votes=[v for v in (recent,regime,model,learned) if v is not None]
        # Missing votes abstain. Two positive votes are required.
        blend=(sum(votes)/len(votes) if sum(v>0 for v in votes)>=2 else None)
        return dict(recent=recent,regime=regime,context=model,learned=learned,legacy=blend,features=features,
                    evidence=[(g.n,g.gaps) for g in groups],state=state)


def decide(scores,fixed,seed,at):
    picks={"fixed":fixed if fixed in scores else None,"pass":None,
           "random":random.Random(f"{seed}/{at}").choice(sorted(scores)) if scores else None}
    for name in ("recent","regime","context","learned","legacy","challenger","ensemble"):
        eligible=[i for i,v in scores.items() if v[name] is not None and v[name]>0]
        picks[name]=min(eligible,key=lambda i:(-scores[i][name],i),default=None)
    return picks


def settle(p,clock,order,x,move):
    before=p.equity
    extra=p.extra_cost
    legs=p.reserve(clock,order,x["mode"] if x else "fixed",FEE)
    outcomes={}
    for leg in legs:
        key=leg["symbol"],leg["direction"],leg["book"]
        outcomes[key]=move(x,*key)
    p.settle(legs,outcomes,FEE)
    net=p.equity-before
    return dict(net=net,stress=net-(p.extra_cost-extra),gap=any(v is None for v in outcomes.values()),
                legs=legs,moves=list(outcomes.values()),equity=p.equity)


def reason(scores,pick,result):
    if not scores:
        return "no_candidate"
    if pick is None:
        if all(v["forecast"]["gate"] in ("sparse","coverage") for v in scores.values()):
            return "insufficient_or_missing"
        return "no_supported_edge"
    if not result["legs"]:
        return "allocation_refused"
    return "missing_path" if result["gap"] else "settled"


class Replay:
    """An account per policy, never one account per month or winning strategy."""
    def __init__(self,panel,fixed,seed):
        self.meta=None
        self.panel=panel
        self.fixed=fixed
        self.seed=seed
        self.last=None
        self.learner=Learner()
        self.evidence=op.Evidence()
        self.audit=op.Audit()
        self.probe_count=Counter()
        self.accounts={name:t.Portfolio() for name in POLICIES}
        self.controls={i:t.Portfolio() for i in panel}
        self.reasons=Counter()
        self.choices=Counter()
        self.switches=Counter()
        self.previous={}
        self.stats=Counter()
        self.by_month={}
        self.contrasts=defaultdict(Counter)
        self.examples=defaultdict(list)
        self.by_state=defaultdict(Counter)
        self.validating=False

    def step(self,at,fs,rows,period,validate):
        if at%3600 or self.last is not None and self.last+3600>at:
            raise ValueError("overlapping_hours")
        if self.validating and not validate:
            raise ValueError("training_after_validation")
        self.validating=validate
        self.last=at
        clock=mt.broker_time(at)
        orders={}
        families={}
        scores={}
        cache={}
        for i,x in self.panel.items():
            key=tuple((k,v) for k,v in x.items() if k not in ("mode","delay","target","end"))
            if key not in cache:
                cache[key]=c.choose(at,fs,dict(x,regime_filter=x["regime"]))
            if cache[key]:
                orders[i]=cache[key]
                state=context(clock,orders[i])
                row=self.learner.predict(at,i,state,vector(clock,orders[i]))
                families[i],terms=op.proposal(x,orders[i],state,FEE)
                forecast=self.evidence.forecast(at,i,families[i],terms)
                row.update(forecast=forecast,ensemble=forecast["score"],challenger=forecast["challenger"])
                scores[i]=row
        picks=decide(scores,self.fixed,self.seed,at)
        probe=None
        if validate and picks["ensemble"] is None and orders:
            # Rotate through neglected candidates even if none can be scored.
            # Neither this probe nor the challenger can change the main choice.
            pool=[i for i in orders if i!=picks["challenger"]]
            probe=min(pool,key=lambda i:(self.probe_count[i],i),default=None)
            if probe is not None:
                self.probe_count[probe]+=1
        if self.meta:
            prepared=self.meta.begin(at,fs,orders,scores,validate)
        # All policies have now committed. No rows or shadow returns above.
        moves={}
        path_status={}
        def move(x,s,d,b):
            side=-d if b.endswith("fade") else d
            delay=x["delay"]+5*int(b.startswith("wait"))
            k=(s,side,delay,x["stop"],x["target"],x["end"])
            if k not in moves:
                moves[k],why=t.path(rows.get(s,()),at,fs[s],side,False,delay=delay,
                                    loss=x["stop"],gain=x["target"],end=x["end"])
                path_status[k]=why or "observed"
                if validate:
                    self.audit.paths[path_status[k]]+=1
            return moves[k]

        shadows={}
        labels=[]
        for i,order in orders.items():
            # Common initial equity for every expert to avoid survivorship bias.
            r=settle(t.Portfolio(),clock,order,self.panel[i],move)
            if not r["legs"]:
                shadows[i]=dict(status="refused")
                continue
            value=None if r["gap"] else r["stress"]*10000/t.INITIAL
            self.learner.observe(at,i,scores[i]["state"],value,scores[i]["features"])
            labels.append((i,families[i],r["net"]*10000/t.INITIAL,r["stress"]*10000/t.INITIAL,r["gap"]))
            shadows[i]=dict(status="missing" if r["gap"] else "filled",
                            stress_bp=value,net=r["net"],symbols=[v["symbol"] for v in r["legs"]])
        if self.meta:
            detail=self.meta.finish(at,fs,rows,period,orders,picks,prepared,validate,
                                    at+3600<=self.meta.cutoff)
            self.record_meta(detail)
        self.evidence.observe(at,clock//86400,labels)
        if not validate:
            self.stats["training_hours"]+=1
            return
        self.stats["validation_hours"]+=1
        ledger=self.by_month.setdefault(period,{k:Counter() for k in POLICIES})
        for i,p in self.controls.items():
            settle(p,clock,orders.get(i,()),self.panel[i],move)
        # One-hour ablation. Start from exactly the primary account's capital
        # and risk limits, never from an independent successful trajectory.
        previous=self.previous.get("ensemble")
        base=self.accounts["ensemble"]
        def compare(i):
            clone=t.Portfolio()
            clone.equity,clone.peak=base.equity,base.peak
            clone.opening,clone.day=base.opening,base.day
            return settle(clone,clock,orders.get(i,()),self.panel.get(i),move)

        # Only the precommitted challenger is a feasible alternative to pass.
        # All other outcomes are hindsight diagnostics, never learning inputs.
        alternatives={i:compare(i) for i in orders if i!=picks["ensemble"]}
        hold=alternatives[previous] if previous in alternatives else compare(previous)
        settled={}
        for name,i in picks.items():
            p=self.accounts[name]
            r=settle(p,clock,orders.get(i,()),self.panel.get(i),move)
            settled[name]=r
            ledger[name].update(net=r["net"],stress=r["stress"],missing=int(r["gap"]),
                                selected=int(i is not None),hours=1)
            if i is not None and r["legs"]:
                if name in self.previous and self.previous[name]!=i:
                    self.switches[name]+=1
                self.previous[name]=i
        chosen=picks["ensemble"]
        actual=settled["ensemble"]
        why=reason(scores,chosen,actual)
        self.reasons[why]+=1
        self.audit.record(at,clock//86400,why,scores,actual,alternatives,picks["challenger"],probe,FEE)
        action=("pass" if chosen is None else "refused" if not actual["legs"] else
                "entry" if previous is None else "keep" if previous==chosen else "switch")
        contrast=self.contrasts[action]
        contrast["hours"]+=1
        if actual["gap"] or hold["gap"]:
            contrast["missing"]+=1
        else:
            delta=actual["net"]-hold["net"]
            contrast.update(delta=delta,stress_delta=actual["stress"]-hold["stress"],
                            better=int(delta>0),worse=int(delta<0))
            if delta:
                examples=self.examples[action+("_helped" if delta>0 else "_hurt")]
                examples.append(dict(at=at,previous=previous,chosen=chosen,delta=delta))
                examples.sort(key=lambda x:-abs(x["delta"]))
                del examples[5:]
        state="pass"
        if chosen is not None:
            self.choices[chosen]+=1
            state=scores[chosen]["state"][0]
        self.by_state[state].update(hours=1,net=actual["net"],stress=actual["stress"],
                                    missing=int(actual["gap"]))
        # Hindsight diagnostics are isolated from predictions and account P&L.
        best=max(((r["stress_bp"],i) for i,r in shadows.items()
                  if r["status"]=="filled"),default=(0,None))
        if chosen is None and best[0]>0:
            self.stats["passed_with_positive_shadow"]+=1
        self.stats["unavailable_config_hours"]+=len(self.panel)-len(orders)
        self.stats["shadow_gaps"]+=sum(r["status"]=="missing" for r in shadows.values())
        return dict(at=at,period=period,selection=picks,reason=why,scores=scores,
                    action=action,previous=previous,hold=hold,
                    accounts=settled,shadow=shadows,post_best_bp=max(0,best[0]),
                    probe=probe,path_status=[[*k,v] for k,v in path_status.items() if v!="observed"],
                    alternatives={i:dict(net=r["net"],stress=r["stress"],gap=r["gap"],
                                         allocated=bool(r["legs"])) for i,r in alternatives.items()},
                    post_best_id=best[1] if best[0]>0 else None)

    def report(self):
        if not self.validating:
            raise ValueError("no_validation")
        results={}
        for name,p in self.accounts.items():
            months=[m[name]["net"] for m in self.by_month.values()]
            results[name]=dict(p.report(),switches=self.switches[name],ending_jpy=p.equity,
                after_best_month=round(sum(months)-max(months),2),
                eligible_for_comparison=not p.counts["missing"])
        chosen=results["ensemble"]
        controls={i:p.report() for i,p in self.controls.items()}
        if controls[self.fixed]!=self.accounts["fixed"].report():
            raise ValueError("fixed_account_mismatch")
        complete=[i for i,p in self.controls.items() if p.counts["filled"] and not p.counts["missing"]]
        hindsight=max(complete,key=lambda i:controls[i]["modeled_jpy"],default=None)
        relative={name:dict(net=round(chosen["modeled_jpy"]-r["modeled_jpy"],2),
                            stress=round(chosen["stress3_jpy"]-r["stress3_jpy"],2))
                  for name,r in results.items() if r["eligible_for_comparison"]
                  and chosen["eligible_for_comparison"] and name!="ensemble"}
        return dict(primary="ensemble",accounts=results,advantage=relative,
                    opportunity=self.audit.report(),
                    contrasts=dict(self.contrasts),examples=dict(self.examples),
                    fixed_accounts=controls,post_best_complete_fixed=hindsight,
                    months=self.by_month,regimes=dict(self.by_state),choices=self.choices,
                    reasons=self.reasons,diagnostics=self.stats,execution=False,dispatch=False,
                    independent=False,total_net=None)
