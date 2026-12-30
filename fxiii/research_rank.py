"""Fold-local categorical reward model and behavioural archive."""
from collections import defaultdict
from math import sqrt
from . import coverage as c


def features(x):
    for k,v in x.items():
        yield ((k,v),)
    for axis in ("stop","target","end","exit","direction","mode","delay"):
        if axis in x:
            yield (("signal",x["signal"]),("policy",x["policy"]),(axis,x[axis]))
    yield tuple((k,x[k]) for k in ("signal","policy","regime"))


class Archive:
    def __init__(self):
        self.data=defaultdict(lambda:[0.,0])
        self.elites={}

    def observe(self,i,x,row):
        for key in features(x):
            cell=self.data[key]
            cell[0]+=row["reward"]
            cell[1]+=1
        if row["score"] is None:
            return
        cell=(x["regime"],x.get("session"),int(row.get("clean",0)*4),
              row.get("gaps",0)>0,(row["recent"] or 0)>0)
        value=(row["score"],-i)
        if cell not in self.elites or value>self.elites[cell]:
            self.elites[cell]=value

    def estimate(self,x):
        # Smoothed reward and support bonus, not calibrated profit probabilities.
        rows=[self.data.get(k,(0.,0)) for k in features(x)]
        return (sum((s+1)/(n+20) for s,n in rows)/len(rows),
                sum(1/sqrt(n+1) for _,n in rows)/len(rows))

    def proposals(self,grid,ids):
        pool=[(i,*self.estimate(c.config(grid,i))) for i in ids]
        def ranked(bonus):
            return [(i,dict(expected=r,uncertainty=u))
                    for i,r,u in sorted(pool,key=lambda v:v[1]+bonus*v[2],reverse=True)]
        return ranked(0),ranked(.5)

    def mutate(self,grid,rng,n):
        parents=sorted(-v[1] for v in self.elites.values())
        if not parents:
            return
        axes=[k for k in grid if len(grid[k])>1]
        rng.shuffle(parents)
        for j in range(n):
            i=parents[j%len(parents)]
            x=c.config(grid,i)
            k=rng.choice(axes)
            x[k]=rng.choice([v for v in grid[k] if v!=x[k]])
            yield c.index(grid,x),i
