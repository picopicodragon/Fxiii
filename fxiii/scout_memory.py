"""Per-fold proposal memory. Validation outcomes never enter this module."""
from collections import Counter
from math import sqrt
from .research_rank import Archive

from . import coverage as c


def evidence(series):
    active=[r for r in series if r[3] and not r[4]]
    clean=len(active)/len(series)
    gaps=sum(bool(r[4]) for r in series)/len(series)
    profile=[r[1] if r[3] and not r[4] else None for r in series]
    if not active:
        return None,profile,dict(clean=0.,gaps=gaps,recent=None,reward=0.)

    def rank(rows):
        if not rows:
            return None
        raw=sum(r[1]-r[2] for r in rows)/sqrt(len(rows)+2)
        # Lower reliability must never improve a negative score.
        return raw-abs(raw)*(1-clean+gaps)

    last=[r for r in series[len(series)//2:] if r[3] and not r[4]]
    profitable=sum(r[1] for r in active)>0 and sum(r[0] for r in active)>0
    reward=clean*(1-gaps)*(.25+.75*profitable)
    return rank(active),profile,dict(clean=clean,gaps=gaps,recent=rank(last),reward=reward)


def stratum(x):
    return x["regime"],x.get("session"),x["signal"],x["policy"]


class Memory:
    def __init__(self):
        self.tried=set()
        self.control=set()
        self.counts=Counter()
        self.reward=Counter()
        self.cells=Counter()
        self.leaders={}
        self.previous=None
        self.archive=Archive()

    def advance(self,grid,lock,checksum):
        rows=lock["proposals"]
        ids=set(map(int,rows))
        control=set(lock["control"])
        if (ids & self.tried or control & self.control or len(ids)!=len(rows)
                or len(control)!=len(ids)):
            raise ValueError("duplicate_search")
        self.tried.update(ids)
        self.control.update(control)
        self.previous=checksum
        # Stable ID order on fresh runs and JSON reloads.
        for i in sorted(ids):
            row=rows[str(i)]
            method=row["method"]
            self.counts[method]+=1
            self.reward[method]+=row["reward"]
            x=c.config(grid,i)
            self.archive.observe(i,x,row)
            self.cells[stratum(x)]+=1
            for key,score in (("long",row["score"]),("recent",row["recent"])):
                if score is None:
                    continue
                cell=(key,x["regime"],x.get("session"))
                if cell not in self.leaders or (score,-i)>self.leaders[cell]:
                    self.leaders[cell]=(score,-i)

    def allocation(self,quota,n):
        # After calibration keep every method alive and protect a uniform arm.
        if not self.tried:
            weights=quota
        else:
            floor=dict(cover=10,random=35,genetic=6,bayes=5,revisit=3,
                       regime=6,diversity=4,hypothesis=3)
            if "predict" in quota:
                floor.update(cover=5,genetic=5,revisit=2,predict=10,uncertain=5,archive=5)
            rates={k:(self.reward[k]+1)/(self.counts[k]+20) for k in quota}
            weights={k:floor[k]+(100-sum(floor.values()))*rates[k]/sum(rates.values())
                     for k in quota}
        raw={k:n*w/100 for k,w in weights.items()}
        counts={k:int(v) for k,v in raw.items()}
        for k in sorted(quota,key=lambda k:counts[k]-raw[k])[:n-sum(counts.values())]:
            counts[k]+=1
        return counts

    def neighbourhood(self,grid,rng):
        # Interleave all one-axis changes across long and recent local leaders.
        parents=sorted({-i for _,i in self.leaders.values()})
        rng.shuffle(parents)
        axes=list(grid)
        rng.shuffle(axes)
        for k in axes:
            for i in parents:
                x=c.config(grid,i)
                for v in grid[k]:
                    if v!=x[k]:
                        yield c.index(grid,dict(x,**{k:v})),i
