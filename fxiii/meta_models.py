"""Offline discovery. Fit rule and tree models on closed training hours only."""
from collections import Counter, defaultdict, deque
from itertools import combinations
from math import exp, log, sqrt
from statistics import fmean, median
from importlib.metadata import version
from . import three_layer as t, mt4_bars as mt

DAY=86400
AXES=("regime","session","weekday","alignment","strength","volume","volatility",
      "change","divergence","breakout","shock","compression","breadth","turn","momentum",
      "strength_change","volume_change","correlation","hour","cost_room","side","streak",
      "mfe_change","mae_change","win_minutes_change","loss_minutes_change","payoff_change",
      "frequency_change","win_rate_change","reversal","strength_rank","rank_change","correlation_change")
NUMERIC=("atr_bp","fast","slow","relative","volume_ratio","room","win_rate","ewma","mae","mfe",
         "win_minutes","loss_minutes","frequency","payoff","drawdown","p_change","p_bad")


def versions():
    return {k:version(k) for k in ("lightgbm","catboost","numpy")}


def correlation(xs,ys):
    if len(xs)<5:
        return None
    x,y=fmean(xs),fmean(ys)
    xx=[a-x for a in xs]
    yy=[b-y for b in ys]
    scale=sqrt(sum(a*a for a in xx)*sum(b*b for b in yy))
    return sum(a*b for a,b in zip(xx,yy))/scale if scale else None


class Market:
    def __init__(self):
        self.past=defaultdict(lambda:deque(maxlen=72))

    def snapshot(self,at,fs):
        clock=mt.broker_time(at)
        out={}
        ranks=sorted((f["relative"] for f in fs.values() if f.get("relative") is not None))
        for s,f in fs.items():
            series=self.past[s]
            if series and at-series[-1][0]>3600:
                series.clear()
            v=f.get("tick_ratios",{}).get("H1")
            rel=f.get("relative")
            atr=f["atr"]*10000/f["price"]
            prev=series[-1] if series else None
            peers=[(1 if s[:3]==p[:3] or s[3:]==p[3:] else -1)*g["slow"]
                   for p,g in fs.items() if p!=s and {s[:3],s[3:]} & {p[:3],p[3:]}]
            breadth=fmean(peers) if peers else None
            pairs=[(r[1],r[6]) for r in series if r[6] is not None]
            corr=correlation([a for a,b in pairs],[b for a,b in pairs])
            rank=None if rel is None else min(3,4*ranks.index(rel)//len(ranks))
            base=median(r[2] for r in series) if len(series)>=5 else None
            def delta(a,k):
                return t.sign(a-prev[k]) if prev and prev[k] is not None and a is not None else None
            side=t.sign(f["slow"])
            out[s]=dict(frames=f.get("mt4"),tick_ratios=f.get("tick_ratios"),
                price=f["price"],regime=int(f["regime"]=="trend"),session=clock//28800%3,
                weekday=(clock//DAY+3)%7,hour=clock//3600%24,
                atr_bp=atr,fast=f["fast"],slow=f["slow"],relative=rel,volume_ratio=v,
                volume=None if v is None else int(v>1.5)-int(v<.7),
                volatility=None if not base else int(atr>base*1.4)-int(atr<.7*base),
                change=delta(atr,2),strength_change=delta(rel,3),volume_change=delta(v,4),
                divergence=None if v is None else int(abs(f["slow"])>2*atr and v<1),
                breakout=f.get("breakout"),shock=int(abs(f["slow"])>=4*atr),
                compression=None if not base else int(max(r[2] for r in list(series)[-3:])<base),
                breadth=None if breadth is None else t.sign(breadth),
                turn=None if not prev else int(side*prev[1]<0),
                momentum=t.sign(f["fast"]*side),
                strength_rank=rank,rank_change=delta(rank,7),
                correlation_change=None if corr is None or not prev or prev[8] is None else
                    int(corr-prev[8]>.3)-int(corr-prev[8]<-.3),
                correlation=None if corr is None else int(corr>.5)-int(corr<-.5))
            series.append((at,f["slow"],atr,rel,v,side,breadth,rank,corr))
        return out


def changes(values):
    # Bernoulli change-point mixture over all splits vs no break (Beta(1,1)).
    from math import lgamma
    def evidence(n,k):
        return lgamma(k+1)+lgamma(n-k+1)-lgamma(n+2)
    n=len(values)
    k=sum(x>0 for x in values)
    base=evidence(n,k)
    odds=0.
    left=0
    # Two-state forward filter, symmetric persistence and fixed emission rates.
    bad=.5
    ewma=values[0]
    down=peak=dd=pnl=0.
    scale=max(.01,fmean(abs(x) for x in values))
    for j,x in enumerate(values,1):
        ewma=.8*ewma+.2*x
        down=max(0.,down-x/scale-.25)
        peak=max(peak,pnl+x)
        pnl+=x
        dd=max(dd,peak-pnl)
        prior=.05+.9*bad
        likelihood=.35 if x>0 else .65
        bad=prior*likelihood/(prior*likelihood+(1-prior)*(1-likelihood))
        left+=int(x>0)
        if j<n:
            odds+=exp(evidence(j,left)+evidence(n-j,k-left)-base)/(n-1)
    return dict(p_change=odds/(1+odds),p_bad=bad,cusum=down,ewma=ewma,drawdown=dd)


class Windows:
    """Share observations between trailing windows and age them out incrementally."""
    def __init__(self,periods):
        self.queues={d:deque() for d in periods}
        self.totals={d:Counter() for d in periods}
        self.methods=deque(maxlen=72)
        self.streak=0

    def append(self,row):
        y=row["net"]
        contribution=Counter()
        if y is not None:
            self.methods.append((row["at"],y))
            self.streak=self.streak+1 if y<0 else 0
            contribution.update(n=1,total=y,squares=y*y,wins=int(y>0),losses=int(y<0),
                positive=max(y,0),negative=max(-y,0),mae=row["mae"],mfe=row["mfe"],
                win_time=row["minutes"] if y>0 else 0,loss_time=row["minutes"] if y<0 else 0)
        for days,q in self.queues.items():
            total=self.totals[days]
            if y is not None:
                day=mt.broker_time(row["at"])//DAY
                total["days"]+=int(not total[day])
                total[day]+=1
            total.update(contribution)
            q.append((row["at"],contribution))

    def snapshot(self,at):
        out={}
        cache={}
        for days,q in self.queues.items():
            start=at-days*DAY
            r=self.totals[days]
            while q and q[0][0]<start:
                stamp,x=q.popleft()
                if x["n"]:
                    day=mt.broker_time(stamp)//DAY
                    r[day]-=1
                    if not r[day]:
                        del r[day]
                        r["days"]-=1
                r.subtract(x)
            n=r["n"]
            if not n:
                out[days]=dict(n=0,gaps=len(q))
                continue
            count=min(n,72)
            if count not in cache:
                cache[count]=changes([v for _,v in list(self.methods)[-count:]])
            mean=r["total"]/n
            lower=mean-sqrt(max(0.,r["squares"]-mean*mean*n))/n
            wins,losses=r["wins"],r["losses"]
            out[days]=dict(n=n,gaps=len(q)-n,mean=mean,lower=lower,days=r["days"],
                win_rate=wins/n,payoff=(r["positive"]/wins)/(r["negative"]/losses)
                if wins and losses and r["negative"]>0 else None,
                frequency=len(q)/days,mae=r["mae"]/n,mfe=r["mfe"]/n,
                win_minutes=r["win_time"]/wins if wins else None,
                loss_minutes=r["loss_time"]/losses if losses else None,
                streak=min(n,self.streak),**cache[count])
        return out


def matches(rule,f):
    return all(f.get(k)==v for k,v in rule.items())


def mine(rows,depth):
    # One result per candidate per hour. Never multiply support by siblings.
    buckets=defaultdict(Counter)
    for at,f,y in rows:
        atoms=[(k,f[k]) for k in AXES if f.get(k) is not None]
        for size in range(1,depth+1):
            for terms in combinations(atoms,size):
                day=buckets[terms]
                day[mt.broker_time(at)//DAY]+=y
                day[-1]+=1
    return buckets


def discover(samples,minimum,depth):
    found=defaultdict(list)
    trials=0
    # Keep only daily aggregates for one strategy at a time.
    for i,rows in samples.items():
        buckets=mine(rows,depth)
        trials+=len(buckets)
        for terms,day in buckets.items():
            n=day.pop(-1)
            if n<minimum or len(day)<4:
                continue
            total=sum(day.values())
            avg=total/len(day)
            se=sqrt(sum((x-avg)**2 for x in day.values())/(len(day)*(len(day)-1)))
            found[i].append(dict(when=dict(terms),n=n,days=len(day),mean=total/n,
                error=se*len(day)/n,tail=(total-(max if total>0 else min)(day.values()))/n))
    penalty=sqrt(2*log(max(2,40*trials)))
    rules={}
    for i,items in found.items():
        for r in items:
            r["score"]=t.sign(r["mean"])*max(0.,min(abs(r["mean"])-penalty*r["error"],
                                                    t.sign(r["mean"])*r["tail"]))
        rules[i]=[]
        for sign in (1,-1):
            ranked=sorted((r for r in items if sign*r["score"]>0),key=lambda r:-abs(r["score"]))
            rules[i].extend(ranked[:8])
    return rules,trials


def vector(i,f):
    return [i]+[float(f[k]) if f.get(k) is not None else -999. for k in AXES+NUMERIC]


class Trees:
    def fit(self,samples,seed):
        import lightgbm as lg
        import catboost as cb
        import numpy as np
        records=sorted((at,i,f,y) for i,rows in samples.items() for at,f,y in rows)
        if len(records)<40 or len({y>0 for _,_,_,y in records})<2:
            return False
        x=np.asarray([vector(i,f) for _,i,f,y in records])
        y=np.asarray([y for _,i,f,y in records])
        options=dict(num_threads=1,verbosity=-1,deterministic=True,force_col_wise=True,
                     seed=seed%2147483647,min_data_in_leaf=5)
        def train(target,objective,groups=None):
            return lg.train(dict(options,objective=objective),lg.Dataset(x,label=target,group=groups),
                            num_boost_round=32)
        self.profit=train(y,"regression")
        self.loss=train((y<=0).astype(int),"binary")
        groups=list(Counter(at for at,*_ in records).values())
        self.rank=train((y>0).astype(int),"lambdarank",groups) if max(groups)>1 else None
        self.cat=cb.CatBoostRegressor(iterations=32,depth=5,thread_count=1,random_seed=seed%2147483647,
                                      verbose=False,allow_writing_files=False)
        self.cat.fit(x,y)
        self.importance=dict(zip(("id",)+AXES+NUMERIC,map(int,self.profit.feature_importance())))
        return True

    def predict(self,features):
        import numpy as np
        if not features:
            return {}
        x=np.asarray([vector(i,f) for i,f in features.items()])
        a=self.profit.predict(x,num_threads=1)
        b=self.cat.predict(x,thread_count=1)
        risk=self.loss.predict(x,num_threads=1)
        rank=self.rank.predict(x,num_threads=1) if self.rank else [0.]*len(x)
        return {i:dict(lightgbm=float(u),catboost=float(v),risk=float(w),rank=float(z))
                for i,u,v,w,z in zip(features,a,b,risk,rank,strict=True)}
