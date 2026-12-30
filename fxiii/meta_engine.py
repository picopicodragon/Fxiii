"""Chronological strategy, suitability and management studies on a frozen panel."""
from collections import Counter, defaultdict, deque
from math import sqrt,log
from itertools import islice
from random import Random
from statistics import fmean
from . import meta_design, meta_models as m, meta_policy as mp, three_layer as t

DAY=m.DAY


def evidence(order,market,score,stat,fee):
    s,f,d,b=order[0]
    side=-d if b.endswith("fade") else d
    facts=market[s].copy()
    rel=facts["relative"]
    view=f.get("mt4",{})
    room=score["forecast"]["terms"]["room_bp"]-fee
    facts.update(side=side,alignment=sum(side*x for x in view.values()) if view else None,
                 strength=t.sign(rel*side) if rel is not None else None,
                 cost_room=t.sign(room),room=room)
    facts.update({k:stat.get(k) for k in m.NUMERIC+("streak",) if k not in facts})
    return facts


def paths(rows,fs,at,latency):
    cache={}
    def details(x,s,d,b,short=False):
        side=-d if b.endswith("fade") else d
        start=x["delay"]+5*int(b.startswith("wait"))+latency
        end=min(x["end"],start+9) if short else x["end"]
        key=s,side,start,x["stop"],x["target"],end
        if key not in cache:
            info={}
            if start>end:
                value,why=None,"late"
            else:
                value,why=t.path(rows.get(s,()),at,fs[s],side,False,delay=start,
                     loss=x["stop"],gain=x["target"],end=end,detail=info)
            cache[key]=(value,why,info)
        return cache[key]
    return details


def shadow(clock,x,order,detail,fee):
    p=t.Portfolio()
    legs=p.reserve(clock,order,x["mode"],fee)
    if not legs:
        return dict(status="refused",net=None),{}
    moves={}
    short={}
    trace=[]
    for leg in legs:
        k=leg["symbol"],leg["direction"],leg["book"]
        value,why,info=detail(x,*k)
        moves[k]=value
        short[k]=detail(x,*k,True)[0]
        trace.append(dict(symbol=k[0],side=-k[1] if k[2].endswith("fade") else k[1],
                          move=value,reason=why,**info))
    if None in moves.values():
        return dict(status="missing",net=None,legs=trace),{}
    p.settle(legs,moves,fee)
    alt=t.Portfolio()
    alt.settle(legs,short,fee)
    net=p.equity-t.INITIAL
    info={key:fmean(l[key] for l in trace) for key in ("mae","mfe","minutes")}
    return dict(status="filled",net=net,stress_bp=(net-p.extra_cost)*10000/t.INITIAL,
                legs=trace,short_exit_net=alt.equity-t.INITIAL),info


class Online:
    """Contextual UCB and tabular discounted control, delayed full feedback."""
    def __init__(self):
        self.arms=defaultdict(Counter)
        self.q=defaultdict(lambda:[0.,0.])
        self.pending={}

    def score(self,i,f):
        key=i,f["regime"],f["session"],f["strength"]
        arm=self.arms[key]
        # A switch between off and on is penalised in account bp.
        if i in self.pending:
            old,reward=self.pending.pop(i)
            future=[max(self.q[key,a]) for a in (0,1)]
            for prev in (0,1):
                for act in (0,1):
                    row=self.q[old,prev]
                    target=act*reward-.05*(act!=prev)+.9*future[act]
                    row[act]+=.15*(target-row[act])
        n=arm["n"]
        band=arm["sum"]/n+sqrt(2*log(2+n)/n) if n else 0.
        return key,band,tuple(self.q[key,prev][1]-self.q[key,prev][0] for prev in (0,1))

    def learn(self,i,key,value,played):
        if played:
            self.arms[key].update(n=1,sum=value)
        self.pending[i]=key,value


class Study:
    def __init__(self,cfg,panel,seed,fee):
        self.cfg=cfg
        self.panel=panel
        self.base_fee=fee
        self.fee=fee+cfg["slippage_bp"]
        self.seed=seed
        self.market=m.Market()
        self.history=defaultdict(lambda:deque(maxlen=72))
        self.windows=defaultdict(lambda:m.Windows(mp.DAYS))
        self.samples=defaultdict(list)
        self.rng=Random("meta/"+str(seed))
        self.seen=Counter()
        self.online=Online()
        self.tuning=None
        self.validation=self.tune=self.cutoff=float("inf")
        self.reset_accounts()
        self.rules=None
        self.model=None
        self.monitor=Counter()
        self.availability=defaultdict(Counter)
        self.last=None
        self.last_valid=Counter()
        self.q_played=None

    def reset_accounts(self):
        cfg=self.cfg
        self.bank={k:mp.Policy(v) for k,v in mp.policies(cfg).items()}
        self.bank["adaptive"].selector=meta_design.Selector(meta_design.BASE,cfg["switch_bp"])
        if "imported" in cfg:
            self.bank["discovered"].selector=meta_design.Selector(cfg["imported"]["program"],cfg["switch_bp"])
        self.effects=defaultdict(Counter)
        self.controls={k:mp.Policy(("control",20,5,1,1.,0))
                       for k in ("ensemble","fixed","random","pass","early_exit")}
        self.pairs=defaultdict(Counter)
        self.contexts=defaultdict(Counter)
        self.metrics=defaultdict(Counter)
        self.examples=defaultdict(list)

    def multiplicity(self):
        # Count every shard of this search, even when only one slice runs.
        return (self.trials+len(self.cfg["rules"])+len(self.bank)-self.cfg["grid"]+mp.GRID_SIZE
                +self.cfg.get("imported",{}).get("trials",0))

    def lock(self):
        # The tuning block is inside training. No validation P&L may select its winner.
        scores={}
        rejected={}
        for name,p in self.bank.items():
            r=p.report(self.multiplicity())
            failures=dict(sparse=r["counts"].get("filled",0)<self.cfg["minimum"],
                          missing=bool(r["counts"].get("missing")),
                          cost=r["stress3_jpy"]<=0, day=r["without_best_day"]<=0,
                          lower=(r["lower_daily"] or 0)<=0,
                          research_only=name=="discovered" and self.cfg["imported"]["challenger_only"])
            if any(failures.values()):
                rejected[name]=[k for k,v in failures.items() if v]
            else:
                scores[name]=r["lower_daily"]
        self.tuning=dict(selected=min(scores,key=lambda k:(-scores[k],k),default="pass"),
                         scores=scores,rejected=rejected)
        self.reset_accounts()

    def freeze(self):
        self.rules,self.trials=m.discover(self.samples,self.cfg["minimum"],self.cfg["depth"])
        if self.cfg["trees"]:
            model=m.Trees()
            if model.fit(self.samples,self.seed):
                self.model=model
        self.samples.clear()

    def begin(self,at,fs,orders,scores,validate):
        if self.last is not None and at<self.last+3600:
            raise ValueError("meta_overlap")
        self.last=at
        tuning=not validate and self.tune<=at and at+3600<=self.validation-3600*self.cfg["embargo"]
        if validate and self.tune<self.validation and self.tuning is None:
            if self.rules is None:
                raise ValueError("empty_tuning_period")
            self.lock()
            self.q_played=None
        if (validate or tuning) and self.rules is None:
            self.freeze()
        if self.tuning and not validate:
            raise ValueError("meta_train_after_validation")
        market=self.market.snapshot(at,fs)
        inputs={}
        families=defaultdict(list)
        features={}
        for i,order in orders.items():
            hist=self.history[i]
            while hist and hist[0]["at"]<at-90*DAY:
                hist.popleft()
            windows=self.windows[i].snapshot(at)
            w=windows[20]
            f=evidence(order,market,scores[i],w,self.fee)
            for name in ("mfe","mae","win_minutes","loss_minutes","win_rate","payoff","frequency"):
                recent=windows[5].get(name)
                base=windows[60].get(name)
                f[name+"_change"]=None if recent is None or base is None else t.sign(recent-base)
            f["reversal"]=None if not w["n"] else t.sign(w["ewma"]-w["mean"])
            features[i]=f
            key,band,q=self.online.score(i,f)
            family=self.panel[i]["signal"],f["regime"],f["side"]
            if w["n"]:
                families[family].append(w["mean"])
            actions=[r["action"] for r in self.cfg["rules"] if r["id"]==i and m.matches(r["when"],f)]
            manual=next((a for a in ("stop","reduce","use") if a in actions),None)
            found=[r["score"] for r in (self.rules or {}).get(i,[]) if m.matches(r["when"],f)]
            inputs[i]=dict(symbol=order[0][0],facts=f,windows=windows,key=key,
                bandit=band,q=q[int(self.q_played==i)],family=family,manual=manual,
                mined=fmean(found) if found else 0.,last_valid=self.last_valid[i],crowded=False)
        trees=self.model.predict(features) if self.model else {}
        for i,row in inputs.items():
            if i in trees:
                row["trees"]=trees[i]
            group=families[row["family"]]
            w=row["windows"][20]
            # Normal prior centred on the other experts, with five pseudo-observations.
            prior=(sum(group)-w["mean"])/(len(group)-1) if w["n"] and len(group)>1 else 0.
            row["pool"]=(w.get("mean",0.)*w["n"]+5*prior)/(w["n"]+5)
        # Compare only simultaneous observations. A rotating peer and the last
        # selected strategy bound correlation work even with a large panel.
        ids=sorted(inputs)
        if len(ids)>1:
            for j,i in enumerate(ids):
                peer=ids[(j+1+at//3600%(len(ids)-1))%len(ids)]
                for k in {peer,self.bank["combined"].last}:
                    if k is None or k==i or k not in inputs:
                        continue
                    a={r["at"]:r["net"] for r in list(islice(reversed(self.history[i]),72)) if r["net"] is not None}
                    paired=[(a[r["at"]],r["net"]) for r in islice(reversed(self.history[k]),72)
                            if r["at"] in a and r["net"] is not None]
                    corr=m.correlation([x for x,y in paired],[y for x,y in paired])
                    if corr is not None:
                        pair=self.pairs[str(min(i,k))+"/"+str(max(i,k))]
                        pair.update(n=1,correlation=corr,complement=int(corr<-.5),
                                    co_loss=sum(x<0 and y<0 for x,y in paired)/len(paired))
                        if corr>.8 and sum(x<0 and y<0 for x,y in paired)>=len(paired)/4:
                            inputs[i]["crowded"]=True
        decisions={}
        if validate or tuning:
            views=[]
            for i,sig in inputs.items():
                rules=self.rules.get(i,())
                sig["rule_evidence"]=meta_design.rule_evidence(rules,sig["facts"])
                views.append(meta_design.view(i,sig,self.cfg["minimum"],rules))
            decisions={name:p.choose(at,inputs,views) for name,p in self.bank.items()}
        return inputs,decisions,market

    def finish(self,at,fs,rows,period,orders,picks,prepared,validate,trainable):
        inputs,decisions,market=prepared
        tuning=bool(decisions) and not validate
        evaluate=validate or tuning
        clock=m.mt.broker_time(at)
        detail=paths(rows,fs,at,self.cfg["latency"])
        shadows={}
        immediate=paths(rows,fs,at,0) if validate and self.cfg["latency"] else detail
        for i,order in orders.items():
            result,info=shadow(clock,self.panel[i],order,detail,self.fee)
            if validate:
                self.attribute(clock,i,order,immediate,result)
            shadows[i]=result
            self.monitor[result["status"]]+=1
            y=result["net"]
            bp=None if y is None else y*10000/t.INITIAL
            if (evaluate or trainable) and result["status"]!="refused":
                item=dict(at=at,net=bp,**info)
                self.windows[i].append(item)
                self.history[i].append(item)
            if y is None or not (trainable or evaluate):
                continue
            self.last_valid[i]=at
            f=inputs[i]["facts"]
            if trainable and not validate:
                self.seen[i]+=1
                n=self.cfg["sample_hours"]
                sample=self.samples[i]
                if len(sample)<n:
                    sample.append((at,f,bp))
                else:
                    idx=self.rng.randrange(self.seen[i])
                    if idx<n:
                        sample[idx]=at,f,bp
            if evaluate or trainable:
                self.online.learn(i,inputs[i]["key"],bp,not evaluate or decisions["bandit"][0]==i)
            if evaluate:
                key=f'{i}/{f["regime"]}/{f["session"]}'
                self.contexts[key].update(n=1,net=y,wins=int(y>0),losses=int(y<0),
                    gross_gain=max(y,0),gross_loss=max(-y,0),short_exit_delta=result["short_exit_net"]-y)
                for field in ("mae","mfe","minutes"):
                    self.contexts[key][field]+=info[field]
                name=self.tuning["selected"] if self.tuning else "combined"
                row=decisions[name][1][i] if name!="pass" else dict(state="waiting",offered=False)
                self.diagnose(at,i,f,y,inputs[i],row)
        if validate:
            for i,x in self.panel.items():
                if i in orders:
                    status=shadows[i]["status"]
                elif x["session"] not in (-1,clock//28800%3):
                    status="session"
                elif not fs:
                    status="no_market"
                elif "volume_tf" in x and not any(
                        f.get("tick_ratios",{}).get(x["volume_tf"]) is not None for f in fs.values()):
                    status="volume_missing"
                elif not any(x["regime"] in ("all",f["regime"]) for f in fs.values()):
                    status="regime"
                else:
                    status="no_signal_or_rank"
                self.availability[i][status]+=1
        self.monitor["no_proposal"]+=len(self.panel)-len(orders)
        record=dict(at=at,period=period,unavailable=sorted(self.panel.keys()-orders.keys()),phase="validation" if validate else
                    "tuning" if tuning else "training" if trainable else "purge",market=market,inputs=inputs,shadows=shadows)
        if not evaluate:
            return record
        def move(x,s,d,b):
            return detail(x,s,d,b)[0]
        def early(x,s,d,b):
            return detail(x,s,d,b,True)[0]
        accounts={}
        for name,p in self.controls.items():
            i=picks["ensemble" if name=="early_exit" else name]
            accounts[name]=p.settle(at,period,i,{},orders,
                self.panel,early if name=="early_exit" else move,self.fee,self.cfg["switch_bp"],
                dict(gap=False,net=0.),shadows,inputs,control=True)
        for name,p in self.bank.items():
            pick,states=decisions[name]
            accounts[name]=p.settle(at,period,pick,states,orders,self.panel,move,
                self.fee,self.cfg["switch_bp"],accounts["ensemble"],shadows,inputs)
        self.q_played=accounts["q"]["chosen"] if accounts["q"]["legs"] else None
        name=self.tuning["selected"] if self.tuning else "combined"
        record.update(accounts=accounts,management=decisions["combined"][1],
                      selection={k:decisions[k][1] for k,p in self.bank.items() if p.selector},
                      locked=name,locked_states=decisions[name][1] if name not in ("combined","pass") else {},
                      changes={k:{i:s["state"] for i,s in d.items() if s["previous"]!=s["state"]}
                               for k,(_,d) in decisions.items()})
        return record

    def attribute(self,clock,i,order,immediate,result):
        # Paired fixed-notional paths. No counterfactual may affect the learner.
        totals=self.effects[i]
        totals[result["status"]]+=1
        for leg in result.get("legs",()):
            if leg["reason"]:
                totals["missing_"+leg["reason"]]+=1
        if result["status"]!="filled":
            return
        raw=result
        if self.cfg["latency"]:
            raw,_=shadow(clock,self.panel[i],order,immediate,self.fee)
        if raw["status"]!="filled":
            totals["unpaired"]+=1
            return
        gross=(raw["net"]-raw["stress_bp"]*t.INITIAL/10000)/(2*self.fee)
        slip=gross*(self.fee-self.base_fee)
        totals.update(paired=1,base=raw["net"]+slip,slippage=-slip,
                      latency=result["net"]-raw["net"],actual=result["net"])

    def diagnose(self,at,i,f,y,row,decision):
        # Cases are post-outcome evidence for the next hypothesis, never labels at decision time.
        kind="unexpected_loss" if y<0 and decision["offered"] else (
            "missed_gain" if y>0 and not decision["offered"] else
            "unclassified" if not row["mined"] and not row["manual"] else "matched")
        self.metrics[kind].update(n=1,net=y)
        examples=self.examples[kind]
        if len(examples)<8 or abs(y)>abs(examples[-1]["net"]):
            examples.append(dict(at=at,id=i,net=y,facts=f,state=decision["state"]))
            examples.sort(key=lambda x:-abs(x["net"]))
            del examples[8:]

    def report(self):
        if self.rules is None:
            raise ValueError("meta_not_validated")
        tests=self.multiplicity()
        accounts={k:p.report(tests) for k,p in {**self.controls,**self.bank}.items()}
        primary=self.tuning["selected"] if self.tuning else "combined"
        main=accounts[primary]
        comparisons={}
        for k,r in accounts.items():
            if k!=primary and not (main["counts"].get("missing") or r["counts"].get("missing")):
                comparisons[k]=dict(net=round(main["modeled_jpy"]-r["modeled_jpy"],6),
                    stress=round(main["stress3_jpy"]-r["stress3_jpy"],6))
        return dict(primary=primary,tuning=self.tuning,accounts=accounts,advantage=comparisons,
            rules=self.rules,tests=tests,rule_tests=self.trials,training=self.seen,
            trees="fitted" if self.model else "insufficient" if self.cfg["trees"] else "disabled",
            importance=self.model.importance if self.model else {},
            support=self.monitor,availability=dict(self.availability),relationships=dict(self.pairs),suitability=dict(self.contexts),
            attribution=dict(self.effects),anomalies=dict(self.metrics),cases=dict(self.examples),
            execution=False,dispatch=False,
            independent=False,total_net=None)
