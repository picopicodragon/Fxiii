"""Stateful, research-only allocation policies. No external clients."""
from collections import Counter, defaultdict
from itertools import product
from math import floor, log, sqrt
from statistics import fmean

from . import meta_models as m, three_layer as t

METHODS=("combined","manual","mined","rolling","ewma","cusum","bayes","hmm","three_losses",
         "pool","bandit","q","blend","adaptive")
TREES=("lightgbm","catboost","label","rank")
STATES=("research","waiting","trial","normal","alert","stopped","review")
DAYS=(5,10,20,60,90)
MINIMUM=(5,10,20,50)
PAUSE=(1,6,24,72,168)
SIZES=(0,.25,.5,.75,1.)
MARGINS=(0,.1,.5)
GRID_SIZE=len(DAYS)*len(MINIMUM)*len(PAUSE)*len(SIZES)*len(MARGINS)


def options(raw,panel):
    defaults=dict(depth=2,sample_hours=512,minimum=10,trees=False,grid=10,offset=0,
                  switch_bp=.2,slippage_bp=.1,latency=1,embargo=1,rules=[],forward_after=None,tune=None,discovery=None)
    if not isinstance(raw,dict) or set(raw)-defaults.keys():
        raise ValueError("meta_options")
    cfg={**defaults,**raw}
    for k,low,high in (("depth",1,2),("sample_hours",40,4096),("minimum",5,50),
                       ("grid",0,GRID_SIZE),("offset",0,GRID_SIZE-1),("latency",0,5),("embargo",1,168)):
        if type(cfg[k]) is not int or not low<=cfg[k]<=high:
            raise ValueError("meta_"+k)
    for k in ("switch_bp","slippage_bp"):
        if type(cfg[k]) not in (int,float) or not 0<=cfg[k]<=100:
            raise ValueError("meta_cost")
    if cfg["offset"]+cfg["grid"]>GRID_SIZE:
        raise ValueError("meta_shard")
    if type(cfg["trees"]) is not bool or not isinstance(cfg["rules"],list) or len(cfg["rules"])>128:
        raise ValueError("meta_fields")
    for r in cfg["rules"]:
        if (not isinstance(r,dict) or set(r)!={"id","when","action"} or type(r["id"]) is not int
                or r["id"] not in panel or r["action"] not in ("use","stop","reduce")
                or not isinstance(r["when"],dict) or not r["when"] or set(r["when"])-set(m.AXES)
                or any(type(v) is not int for v in r["when"].values())):
            raise ValueError("meta_rule")
    if cfg["forward_after"] is not None and (type(cfg["forward_after"]) is not int
            or cfg["forward_after"]<=0 or cfg["forward_after"]%3600):
        raise ValueError("meta_forward")
    if cfg["tune"] is not None and not isinstance(cfg["tune"],str):
        raise ValueError("meta_tune")
    if cfg["trees"]:
        cfg["versions"]=m.versions()
    return cfg


def policies(cfg):
    base=(20,cfg["minimum"],24,1.,.1)
    plans={k:(k,*base) for k in METHODS+(TREES if cfg["trees"] else ())}
    if "imported" in cfg:
        plans["discovered"]=("discovered",*base)
    grid=list(product(DAYS,MINIMUM,PAUSE,SIZES,MARGINS))
    for j in range(cfg["offset"],cfg["offset"]+cfg["grid"]):
        # Coprime stride: prefixes span different axes and shards never repeat.
        idx=j*757%GRID_SIZE
        plans["grid_"+str(idx)]=("combined",*grid[idx])
    return plans


def transition(state,since,at,ready,edge,halt,pause):
    if state=="stopped":
        return "review" if at-since>=pause*3600 else state
    if halt:
        return "stopped"
    if not ready:
        return "research" if state=="research" else "waiting"
    if edge<=0:
        return {"normal":"alert","alert":"stopped","trial":"stopped"}.get(state,"waiting")
    if state=="research":
        return "waiting"
    return "normal" if state in ("trial","normal") else "trial"


def estimate(method,f,stat,signal):
    own=stat.get("lower",0.)
    score=own
    alarm=False
    if method=="manual":
        score=own if signal["manual"]=="use" else 0.
    elif method=="mined":
        score=signal["mined"]
    elif method in ("pool","bandit","q"):
        score=signal[method]
    elif method in TREES:
        pred=signal.get("trees")
        if not pred:
            return 0.,True
        score=pred.get(method,own)
        alarm=pred["risk"]>=.5
    elif method=="ewma":
        score=stat.get("ewma",0.)
    elif method in ("combined","blend"):
        # Equal weights fixed before validation. A missing model has no vote.
        votes=[own,signal["pool"],signal["mined"],stat.get("ewma",0.)]
        if method=="blend":
            votes.extend([signal["q"],signal["bandit"]])
            if "trees" in signal:
                pred=signal["trees"]
                votes.extend([pred["lightgbm"],pred["catboost"]])
                alarm=pred["risk"]>=.65
        score=fmean(votes)
        if signal["manual"]=="use":
            score=max(score,own)
        if signal["mined"]>0:
            score=max(score,signal["mined"])
    alarms=dict(cusum=stat.get("cusum",0)>=4,hmm=stat.get("p_bad",0)>.85,
                bayes=stat.get("p_change",0)>.8 and stat.get("ewma",0)<0,
                three_losses=stat.get("streak",0)>=3)
    if method in ("combined","blend"):
        alarm=alarm or sum(alarms.values())>=2 or signal["mined"]<0
    alarm=alarm or alarms.get(method,False) or f["cost_room"]<=0
    if method in ("manual","combined","blend"):
        alarm=alarm or signal["manual"]=="stop"
    return score,alarm


def scaled(account,clock,order,config,scale,fee):
    peak=account.max_lev
    legs=account.reserve(clock,order,config["mode"],fee)
    account.max_lev=peak
    accepted=[]
    for p in legs:
        lots=round(floor(p["lots"]*scale/t.cap.PAPER.step+1e-9)*t.cap.PAPER.step,10)
        if lots<t.cap.PAPER.minimum:
            account.counts["size_refused"]+=1
            continue
        for key in ("risk","margin","gross"):
            p[key]*=lots/p["lots"]
        p["lots"]=lots
        accepted.append(p)
    if legs and not accepted:
        account.counts["allocated"]-=1
        account.counts["pass"]+=1
    if accepted:
        account.max_lev=max(peak,sum(p["gross"] for p in accepted)/account.equity)
    return accepted


class Policy:
    def __init__(self,params):
        self.method,self.days,self.minimum,self.pause,self.scale,self.margin=params
        self.states={}
        self.transitions=Counter()
        self.times=Counter()
        self.life=defaultdict(Counter)
        self.stops={}
        self.last=self.switched=None
        self.book=t.Portfolio()
        self.audit=Counter()
        self.currency=Counter()
        self.months=Counter()
        self.windows=defaultdict(Counter)
        self.cases=defaultdict(list)
        self.selector=None

    def choose(self,at,inputs,views=None):
        if self.selector is not None:
            pick,rows=self.selector.choose(at,views,self.last)
            for i,row in rows.items():
                old,state=row["previous"],row["state"]
                self.times[state]+=1
                if state!=old:
                    self.transitions[old+"->"+state]+=1
                    if state=="stopped":
                        self.stops.setdefault(i,at)
                    if state=="trial" and i in self.stops:
                        self.life[i]["restarts"]+=1
                        self.life[i]["restart_hours"]+=(at-self.stops.pop(i))/3600
            return pick,rows
        ranks={}
        decision={}
        for i,signal in inputs.items():
            f=signal["facts"]
            stat=signal["windows"][self.days]
            edge,alarm=estimate(self.method,f,stat,signal)
            prev,since=self.states.get(i,("research",at))
            ready=(stat["n"]>=self.minimum and stat["days"]>=2 and
                   stat["gaps"]*9<=stat["n"])
            if i in self.stops and prev not in ('normal','trial'):
                ready=ready and signal["last_valid"]>self.stops[i]
            state=transition(prev,since,at,ready,edge,alarm,self.pause)
            if state!=prev:
                if state in ("trial","normal") and prev not in ("trial","normal"):
                    self.life[i]["start"]=at
                    if i in self.stops:
                        self.life[i]["restart_hours"]+=(at-self.stops[i])/3600
                        self.life[i]["restarts"]+=1
                self.transitions[prev+"->"+state]+=1
                if prev in ("trial","normal") and state not in ("trial","normal"):
                    duration=(at-self.life[i]["start"])/3600
                    self.life[i]["active_hours"]+=duration
                    self.life[i]["longest_hours"]=max(duration,self.life[i]["longest_hours"])
                    self.life[i]["episodes"]+=1
                if state=="normal":
                    self.stops.pop(i,None)
                if state=="stopped":
                    self.stops[i]=at
                since=at
            self.states[i]=state,since
            self.times[state]+=1
            weight=dict(trial=.5,normal=1.,alert=.25).get(state,0.)*self.scale
            if signal["manual"]=="reduce" and self.method in ("combined","manual","blend"):
                weight*=.5
            if signal["crowded"] and self.method in ("combined","blend"):
                weight*=.5
            if weight and (edge>0 or state=="alert"):
                ranks[i]=edge
            decision[i]=dict(state=state,previous=prev,score=edge,scale=weight,
                alarm=alarm,ready=ready,offered=i in ranks,restart=i in self.stops)
        chosen=min(ranks,key=lambda i:(-ranks[i],i),default=None)
        if self.last in ranks and ranks[chosen]-ranks[self.last]<=self.margin:
            chosen=self.last
        return chosen,decision

    def settle(self,at,period,pick,states,orders,panel,move,fee,switch_bp,base,shadows,inputs,control=False):
        old=self.last
        changed=old is not None and pick is not None and old!=pick
        price=fee+(switch_bp if changed else 0)
        def fill(p,i,weight,charge):
            if i is None or i not in orders:
                p.reserve(m.mt.broker_time(at),(),"fixed",charge)
                return [],{}
            legs=scaled(p,m.mt.broker_time(at),orders[i],panel[i],weight,charge)
            outcomes={}
            for leg in legs:
                key=leg["symbol"],leg["direction"],leg["book"]
                outcomes[key]=move(panel[i],*key)
            return legs,outcomes
        p=self.book
        before=p.equity
        extra=p.extra_cost
        if changed and old in orders:
            clone=t.Portfolio()
            clone.equity,clone.peak,clone.day,clone.opening=p.equity,p.peak,p.day,p.opening
            hold,obs=fill(clone,old,1.,fee)
            clone.settle(hold,obs,fee)
        weight=0. if pick is None else 1. if control else states[pick]["scale"]
        legs,outcomes=fill(p,pick,weight,price)
        p.settle(legs,outcomes,price)
        net=p.equity-before
        gap=any(x is None for x in outcomes.values())
        self.months[period]+=net
        self.windows[period[:4]]["net"]+=net
        if pick is not None:
            self.windows["session_"+str(inputs[pick]["facts"]["session"])]["net"]+=net
        if pick is not None and not legs:
            self.audit["refused"]+=1
        if legs:
            if changed:
                self.audit["switches"]+=1
                self.audit["switch_cost"]+=sum(l["gross"] for l in legs)*switch_bp/10000
                if self.switched and at-self.switched<=3600:
                    self.audit["rapid_switch"]+=1
                self.switched=at
                if old in orders and hold and not gap and None not in obs.values():
                    delta=p.equity-clone.equity
                    self.audit["switch_delta"]+=delta
                    self.audit["switch_loss"]+=max(0.,-delta)
            self.last=pick
        for leg in legs:
            s=leg["symbol"]
            y=outcomes[s,leg["direction"],leg["book"]]
            if y is not None:
                for cur in (s[:3],s[3:]):
                    self.currency[cur]+=leg["gross"]*(y-price)/10000
        if control:
            return dict(chosen=pick,scale=weight,net=net,stress=net-(p.extra_cost-extra),
                        equity=p.equity,gap=gap,legs=legs)
        if gap or base["gap"]:
            self.audit["unpaired"]+=1
        else:
            self.audit["paired_delta"]+=net-base["net"]
        for i,row in states.items():
            trial=shadows[i]
            if trial["status"]!="filled":
                self.audit["unresolved"]+=1
                continue
            value=trial["net"]
            state=row["state"]
            used=i==pick and bool(legs)
            good=trial["stress_bp"]>0
            self.audit["robust"]+=int(good)
            if good and not row["offered"]:
                blocked="alarm" if row["alarm"] else "sample" if not row["ready"] else state
                self.audit["missed_by_"+blocked]+=1
            self.audit["offered"]+=int(good and row["offered"])
            self.audit["selected"]+=int(good and used)
            if used and value<0 and row["previous"] in ("alert","normal"):
                event="late_stop"
            elif not used and not row["offered"]:
                if value<=0:
                    event="avoided"
                elif state=="stopped":
                    event="early_stop"
                elif row["restart"]:
                    event="late_restart"
                else:
                    event="late_start"
            elif good and not used:
                event="allocation" if pick==i else "ranking"
            else:
                continue
            self.audit[event]+=1
            self.audit[event+"_shadow_jpy"]+=abs(value)
            bucket=self.cases[event]
            if len(bucket)<4 or abs(value)>abs(bucket[-1]["shadow"]):
                bucket.append(dict(at=at,id=i,state=state,shadow=value,chosen=pick))
                bucket.sort(key=lambda r:-abs(r["shadow"]))
                del bucket[4:]
        return dict(chosen=pick,scale=weight,net=net,stress=net-(p.extra_cost-extra),
                    equity=p.equity,gap=gap,legs=legs)

    def report(self,tests):
        p=self.book
        daily=list(p.daily.values())
        gain=p.equity-t.INITIAL
        a=self.audit
        for name,num,den in (("offer_rate","offered","robust"),("selection_rate","selected","offered"),
                             ("rapid_rate","rapid_switch","switches")):
            a[name]=a[num]/a[den] if a[den] else None
        lower=None
        if len(daily)>=4 and not p.counts["missing"]:
            avg=fmean(daily)
            error=sqrt(sum((x-avg)**2 for x in daily)/(len(daily)*(len(daily)-1)))
            lower=fmean(daily)-sqrt(2*log(40*tests))*error
        return dict(p.report(),selection=dict(self.selector.stats) if self.selector else None,
                    lower_daily=lower,months=self.months,segments=dict(self.windows),diagnostics=a,
                    transitions=self.transitions,states=self.times,completed_lifetimes=dict(self.life),
                    without_best_day=gain-max(daily,default=0.),
                    without_currency={cur:round(gain-v,6) for cur,v in self.currency.items()},
                    examples=dict(self.cases))
