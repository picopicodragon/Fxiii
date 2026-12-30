"""Past-only, cost-aware choice and separate ex-post diagnostics for paper replay."""
from collections import Counter, defaultdict, deque
from math import sqrt

WINDOW=72
AGE=90*86400
MINIMUM=12


def proposal(x,order,state,fee):
    symbol,f,d,book=order[0]
    delay=x["delay"]+5*int(book.startswith("wait"))
    atr=10000*f["atr"]/f["price"]
    # A volatility scale, not a prediction of the next high or low.
    room=min(atr*x["target"],atr*sqrt(x["end"]-delay+1))
    family=(x["signal"],x["policy"],x["frames"],state[0],d,book,
            x.get("volume_tf"),x.get("volume_filter"),state[1:])
    return family,dict(symbol=symbol,book=book,entry=delay,end=x["end"],
                       target=x["target"],room_bp=room,room_net_bp=room-fee)


def prune(history,at):
    if history and history[-1][0]+3600>at:
        raise ValueError("unsettled_history")
    while history and history[0][0]<at-AGE:
        history.popleft()


class Evidence:
    """Use each observation once, never count nested filters as independent votes."""
    def __init__(self):
        self.local=defaultdict(lambda:deque(maxlen=WINDOW))
        self.peers=defaultdict(lambda:deque(maxlen=WINDOW))

    def observe(self,at,day,items):
        # Commit all proposals together. Correlated siblings at one timestamp
        # contribute one equal-weight outcome, not one observation per grid cell.
        groups=defaultdict(list)
        for i,family,net,stress,gap in items:
            if gap:
                net,stress=min(0.,net),min(0.,stress)
            for scope in (family[3],family):
                self.local[i,scope].append((at,day,net,stress,gap))
            groups[family].append((net,stress,gap))
        for family,rows in groups.items():
            n=len(rows)
            self.peers[family].append((at,day,sum(x[0] for x in rows)/n,
                                       sum(x[1] for x in rows)/n,any(x[2] for x in rows)))

    def forecast(self,at,i,family,terms):
        own=self.local[i,family[3]]
        specific=self.local[i,family]
        prune(specific,at)
        # Prefer the most specific adequately observed scope before scoring.
        # Never shop among overlapping estimates for the highest profit.
        context=(sum(not r[4] for r in specific)>=MINIMUM
                 and len({r[1] for r in specific if not r[4]})>=4)
        if context:
            own=specific
        peers=self.peers[family]
        prune(own,at)
        prune(peers,at)
        valid=[r for r in own if not r[4]]
        seen={r[0] for r in own}
        # Borrow only for sparse candidates, never to overwrite a missing path.
        other=[r for r in peers if r[0] not in seen] if len(valid)<MINIMUM else []
        other=other[-(WINDOW-len(own)):] if len(own)<WINDOW else []
        sample=[*own,*other]
        clean=sum(not r[4] for r in sample)
        days={r[1] for r in sample if not r[4]}
        # A challenger can be studied from its first known observation.
        # It has no access to the primary account's capital.
        challenge=sum(r[2] for r in own)/len(own) if valid else None
        out=dict(scope="context" if context else "regime",observed=len(valid),borrowed=len(other),days=len(days),
                 gaps=len(sample)-clean,challenger=challenge,score=None,terms=terms)
        if other and valid and challenge>0:
            # Do not use a shared result to rescue a negative own history.
            out["challenger"]=(challenge+sum(r[2] for r in other)/len(other))/2
        if len(valid)<3 or len({r[1] for r in valid})<2 or clean<MINIMUM or len(days)<4:
            return dict(out,gate="sparse")
        if out["gaps"]*10>len(sample):
            return dict(out,gate="coverage")
        # Keep missing paths at modeled risk loss. Cap total peer weight at
        # own weight. Compute uncertainty across broker days, not hourly rows.
        w=min(1.,len(own)/max(1,len(other)))
        daily=defaultdict(lambda:[0.,0.,0.])
        direct=sum(r[2] for r in own)/len(own)
        for stamp,day,net,stress,_gap in sample:
            weight=1. if stamp in seen else w
            row=daily[day]
            row[0]+=weight*net
            row[1]+=weight*stress
            row[2]+=weight
        weight=sum(x[2] for x in daily.values())
        total=sum(x[0] for x in daily.values())
        mean=total/weight
        stress=sum(x[1] for x in daily.values())/weight
        residual=sum((x[0]-mean*x[2])**2 for x in daily.values())
        error=sqrt(residual*len(daily)/(len(daily)-1))/weight
        floor=mean-error
        best=max(daily.values(),key=lambda x:x[0])
        tail=total-best[0]
        out.update(normal=mean,stress=stress,lower=floor,without_best_day=tail/(weight-best[2]))
        if direct<=0 or floor<=0:
            return dict(out,gate="expectation")
        if tail<=0:
            return dict(out,gate="day_concentration")
        if terms["room_net_bp"]<=0:
            return dict(out,gate="cost_room")
        # Stress is a penalty, not the sole training label. Rank positive
        # edges after uncertainty and a discount for fragile execution.
        score=floor+min(0.,stress)*.5
        if score<=0:
            return dict(out,gate="cost_stress")
        return dict(out,gate="eligible",score=score)


class Audit:
    def __init__(self):
        self.gates=Counter()
        self.candidates=defaultdict(Counter)
        self.passes=defaultdict(Counter)
        self.paths=Counter()
        self.examples=defaultdict(list)
        self.day=Counter()
        self.currency=Counter()
        self.regimes=defaultdict(Counter)
        self.probes=defaultdict(Counter)

    def candidate(self,i,gate,reason,actual,alt,challenger,probe):
        # Each comparison starts at the primary account's pre-decision state.
        # Rows overlap across candidates and must never be summed as returns.
        counts=self.candidates[i]
        counts["offered"]+=1
        counts["gate_"+gate]+=1
        counts["challenger"]+=int(challenger==i)
        counts["probe"]+=int(probe==i)
        if alt is None:
            counts["chosen"]+=1
            counts[reason]+=1
            return
        if reason=="allocation_refused" or not alt["legs"]:
            counts["refused"]+=1
            return
        if actual["gap"] or alt["gap"]:
            counts["missing"]+=1
            return
        prefix="instead_" if actual["legs"] else "pass_"
        delta=alt["net"]-actual["net"]
        stress=alt["stress"]-actual["stress"]
        counts[prefix+"comparable"]+=1
        counts[prefix+"delta"]+=delta
        counts[prefix+"stress_delta"]+=stress
        counts[prefix+"better"]+=int(delta>0)
        counts[prefix+"worse"]+=int(delta<0)
        if delta>0 and stress>0:
            counts[prefix+"both_better"]+=1
            counts["blocked_by_"+gate]+=1

    def record(self,at,day,reason,scores,actual,alternatives,challenger,probe,fee):
        for i,row in scores.items():
            gate=row["forecast"]["gate"]
            self.gates[gate]+=1
            alt=alternatives.get(i)
            self.candidate(i,gate,reason,actual,alt,challenger,probe)
            if alt and alt["legs"] and not alt["gap"]:
                self.gates[gate+("_positive" if alt["stress"]>0 else "_nonpositive")]+=1
        for leg,move in zip(actual["legs"],actual["moves"],strict=True):
            if move is None:
                continue
            pnl=leg["gross"]*(move-fee)/10000
            self.day[day]+=pnl
            for cur in (leg["symbol"][:3],leg["symbol"][3:]):
                self.currency[cur]+=pnl
        if reason not in ("insufficient_or_missing","no_positive_consensus","no_supported_edge"):
            return
        group=self.passes[reason]
        group["hours"]+=1
        complete=[i for i,r in alternatives.items() if r["legs"] and not r["gap"]]
        positives=[i for i in complete if alternatives[i]["stress"]>0]
        if positives:
            group["hindsight_positive"]+=1
        elif len(complete)==len(scores):
            group["all_nonpositive"]+=1
        else:
            group["unresolved"]+=1
        if probe is not None:
            # Distinct, outcome-blind diagnostic for overlooked/rare candidates.
            trial=alternatives[probe]
            p=self.probes[scores[probe]["forecast"]["gate"]]
            if not trial["legs"] or trial["gap"]:
                p["unresolved"]+=1
            else:
                p.update(comparable=1,net=trial["net"],stress=trial["stress"],
                         missed=int(trial["net"]>0),avoided=int(trial["net"]<0),
                         robust_missed=int(trial["stress"]>0))
        if challenger is None:
            group["no_challenger"]+=1
            return
        alt=alternatives[challenger]
        if not alt["legs"] or alt["gap"]:
            group["missing" if alt["gap"] else "refused"]+=1
            return
        net,stress=alt["net"],alt["stress"]
        state=scores[challenger]["state"]
        bucket=self.regimes[str(state[0])+"/"+str(state[1])]
        for stats in (group,bucket):
            stats.update(comparable=1,net=net,stress=stress,
                         missed=int(net>0),avoided=int(net<0),flat=int(net==0),
                         missed_jpy=max(0.,net),avoided_jpy=max(0.,-net),
                         robust_missed=int(stress>0))
        if net:
            key="missed" if net>0 else "avoided"
            cases=self.examples[key]
            cases.append(dict(at=at,id=challenger,reason=reason,net=net,stress=stress,
                              gate=scores[challenger]["forecast"]["gate"]))
            cases.sort(key=lambda x:-abs(x["net"]))
            del cases[5:]

    def report(self):
        total=sum(self.day.values())
        return dict(gates=self.gates,paths=self.paths,passes=dict(self.passes),
                    candidates=dict(self.candidates),examples=dict(self.examples),
                    by_state=dict(self.regimes),probes=dict(self.probes),
                    observed_only=dict(days=len(self.day),net=total,
                        without_best_day=total-max(self.day.values(),default=0.),
                        without_currency={k:total-v for k,v in self.currency.items()}))
