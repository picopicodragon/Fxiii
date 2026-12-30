"""Bounded multi-method search. Evaluators expose only training windows."""
from collections import Counter, defaultdict
from itertools import combinations, islice, chain
from .scout_memory import Memory, stratum
from math import sqrt
import random
from statistics import mean

from . import batches, coverage as c, strategy_lab as lab

# Integer quotas per hundred unique configurations. Never eliminate a value.
QUOTA=dict(cover=30,random=15,genetic=13,bayes=12,revisit=10,regime=10,
           diversity=5,hypothesis=5)
VERSION="scout-4"
ADAPTIVE=dict(QUOTA,predict=0,uncertain=0,archive=0)


def random_ids(rng,size,exclude,n):
    if n==0:
        return []
    if n>size-len(exclude):
        raise ValueError("sample_size")
    # Independent uniform sample without replacement, even on very large grids.
    if size<2*(len(exclude)+n):
        return rng.sample([i for i in range(size) if i not in exclude],n)
    taken=set()
    result=[]
    while len(result)<n:
        i=rng.randrange(size)
        if i not in exclude and i not in taken:
            result.append(i)
            taken.add(i)
    return result


def inverse(x):
    # Only paired rules with an actual opposite, not an arbitrary sign flip of P&L.
    other={"strength":"contrarian","contrarian":"strength"}
    if x["policy"] in other:
        return dict(x,policy=other[x["policy"]])
    if x["signal"] in ("trend","reverse"):
        return dict(x,signal="trend" if x["signal"]=="reverse" else "reverse")
    return None


def contrast(a,b):
    """Training-only dissimilarity of paired stress contributions."""
    pairs=[(x,y) for x,y in zip(a,b,strict=True) if x is not None and y is not None]
    if len(pairs)<3:
        return 0.
    x,y=zip(*pairs)
    mx,my=mean(x),mean(y)
    scale=sqrt(sum((v-mx)**2 for v in x)*sum((v-my)**2 for v in y))
    return (1-sum((v-mx)*(w-my) for v,w in pairs)/scale) if scale else 0.


def learn_rules(ranked,configs):
    """Learn two-feature rules from top-quartile membership, with shrinkage."""
    if len(ranked)<8:
        return []
    counts=Counter()
    hits=Counter()
    for rank,i in enumerate(ranked):
        for pair in combinations(configs[i].items(),2):
            counts[pair]+=1
            hits[pair]+=rank*4<len(ranked)
    rules=[p for p,n in counts.items() if n>=3 and hits[p]*4>n]
    return sorted(rules,key=lambda p:-(hits[p]+1)/(counts[p]+4))[:32]


def explore(grid,evaluate,budget,seed,priors=(),memory=None):
    """Evaluate only new IDs. Proposal provenance survives overlap and fallback."""
    space=c.size(grid)
    if (budget%100 or not 200<=budget<=100000
            or not {"signal","policy","regime"}<=grid.keys()
            or any(type(i)!=int or not 0<=i<space for i in priors)):
        raise ValueError("search_bounds")
    memory=memory or Memory()
    seen=memory.tried
    budget=min(budget,space-len(seen))
    if not budget:
        raise ValueError("exhausted")
    allocation=memory.allocation(ADAPTIVE if seen else QUOTA,budget)
    rng=random.Random(seed)
    names=list(grid)
    design=batches.schedule(grid,3)["configurations"]
    scores={}
    profiles={}
    trace={}
    nominations=defaultdict(set)
    offsets=Counter()
    waves=[]
    # Start with the nested design. Later rounds favour sparse cells.
    batch=max(1,budget//100)
    cap=min(design,allocation["cover"])
    single=batches.schedule(grid,1)["configurations"]
    double=batches.schedule(grid,2)["configurations"]
    if seen:
        pool=random_ids(rng,space,seen,min(space-len(seen),4*allocation["cover"]))
        # Balance the sample inside the batch as well as across repetitions.
        cells=defaultdict(list)
        for i in pool:
            cells[stratum(c.config(grid,i))].append(i)
        ordered=sorted(((memory.cells[cell]+j,i) for cell,ids in cells.items()
                        for j,i in enumerate(ids)),key=lambda pair:pair[0])
        reserved=[i for _,i in ordered[:allocation["cover"]]]
    elif cap==design:
        reserved=list(batches.indices(grid,3,0,design))
    else:
        # Preserve single-axis changes when possible. Avoid always taking the
        # first columns of a very large mesh when full three-way cover won't fit.
        ranks=set(rng.sample(range(single),min(cap,single)))
        left=cap-len(ranks)
        pairs=min(double-single,max(left//2,left-(design-double)))
        ranks.update(rng.sample(range(single,double),pairs))
        ranks.update(rng.sample(range(double,design),left-pairs))
        reserved=[i for pos,i in enumerate(batches.indices(grid,3,0,design)) if pos in ranks]

    def commit(proposals,wave):
        # All methods in a wave see exactly the same earlier observations.
        new={}
        for method,(limit,options) in proposals.items():
            accepted=0
            for i,parent in options:
                if accepted>=limit:
                    break
                nominations[method].add(i)
                if i in seen or i in trace or i in new:
                    continue
                new[i]=(method,parent)
                accepted+=1
            if accepted<limit:
                fill=random_ids(rng,space,seen|trace.keys()|new.keys(),limit-accepted)
                offsets[method]+=len(fill)
                for i in fill:
                    new[i]=("fallback",None)
        observed=evaluate(sorted(new)) if new else {}
        if new.keys()!=observed.keys():
            raise ValueError("incomplete_training")
        for i,(method,parent) in new.items():
            score,profile,*extra=observed[i]
            info=extra[0] if extra else dict(recent=None,reward=0.)
            if score is not None:
                scores[i]=score
                profiles[i]=profile
            trace[i]=dict(method=method,parent=parent,wave=wave,score=score,**info)
        waves.append(len(trace))

    commit(dict(random=(allocation["random"],((i,None) for i in
                        random_ids(rng,space,seen|set(reserved),allocation["random"]))),
                cover=(allocation["cover"],((i,None) for i in reserved))),0)
    neighbours=memory.neighbourhood(grid,rng)
    if seen:
        remaining=space-len(seen)-len(trace)
        size=min(remaining,5*(allocation["predict"]+allocation["uncertain"]))
        pool=random_ids(rng,space,seen|trace.keys(),size)
        predictions,uncertain=memory.archive.proposals(grid,pool)
        predictions=iter(predictions)
        uncertain=iter(uncertain)
    rounds=min(5,batch)
    for wave in range(1,rounds+1):
        ranked=sorted(scores,key=lambda i:(-scores[i],i))
        configs={i:c.config(grid,i) for i in scores}
        elite=ranked[:max(2,min(64,len(ranked)//5))]
        bottom=ranked[-max(1,len(ranked)//4):]
        proposals={}

        def candidate():
            return c.config(grid,rng.randrange(space))

        def mutate(x,k):
            return dict(x,**{k:rng.choice(grid[k])})

        def add(method,items):
            count=allocation[method]
            limit=count*wave//rounds-count*(wave-1)//rounds
            proposals[method]=(limit,items)

        def quota(k):
            return 3*(allocation[k]//rounds+1)

        if seen:
            def fresh(options):
                for i,parent in options:
                    if i not in trace:
                        yield i,parent
            add("predict",fresh(predictions))
            add("uncertain",fresh(uncertain))
            add("archive",memory.archive.mutate(grid,rng,quota("archive")))
        genetic=[]
        if len(elite)>=2:
            for _ in range(quota("genetic")):
                a,b=rng.sample(elite,2)
                x=mutate(
                    {k:configs[rng.choice((a,b))][k] for k in names},rng.choice(names))
                genetic.append((c.index(grid,x),[a,b]))
        # Reserve half the genetic proposals for exhaustive local steps.
        local=list(islice(((i,p) for i,p in neighbours if i not in seen and i not in trace),
                          (allocation["genetic"]//rounds+1)//2))
        add("genetic",chain(local,genetic))

        bayes=[]
        if len(ranked)>=2:
            # Bound cubic GP cost, retain both leaders and random observations.
            train=ranked[:12]+rng.sample(ranked[12:],min(12,max(0,len(ranked)-12)))
            acquisition=lab.posterior({tuple(configs[i].values()):scores[i] for i in train})
            pool=[candidate() for _ in range(quota("bayes"))]
            pool.sort(key=lambda x:acquisition(tuple(x.values())),reverse=True)
            bayes=[(c.index(grid,x),None) for x in pool]
        add("bayes",bayes)

        low=[]
        if bottom:
            for _ in range(quota("revisit")):
                i=rng.choice(bottom)
                rev=inverse(configs[i])
                if rev and all(v in grid[k] for k,v in rev.items()):
                    low.append((c.index(grid,rev),i))
                k=rng.choice([name for name in ("entry","delay","exit","end","stop","target") if name in grid] or names)
                low.append((c.index(grid,mutate(configs[i],k)),i))
        add("revisit",low)

        special=[]
        strata=[v for v in grid["regime"] if str(v).lower()!="all"]
        for j in range(quota("regime")):
            x=candidate()
            if strata:
                x["regime"]=strata[j%len(strata)]
            if "session" in grid:
                x["session"]=rng.choice(grid["session"])
            special.append((c.index(grid,x),None))
        add("regime",special)

        diverse=[]
        if ranked:
            pool=rng.sample(ranked,min(512,len(ranked)))
            leaders=elite[:4]
            def distinct(i):
                return min(contrast(profiles[i],profiles[j])+
                    sum(configs[i][k]!=configs[j][k] for k in names)/len(names) for j in leaders)
            varied=sorted(pool,key=distinct,reverse=True)[:32]
            for _ in range(quota("diversity")):
                i=rng.choice(varied)
                diverse.append((c.index(grid,mutate(configs[i],rng.choice(names))),i))
        add("diversity",diverse)

        rules=learn_rules(ranked,configs)
        hypotheses=[(i,"prior") for i in priors]
        if rules:
            for _ in range(quota("hypothesis")):
                rule=rng.choice(rules)
                hypotheses.append((c.index(grid,dict(candidate(),**dict(rule))),dict(rule)))
        add("hypothesis",hypotheses)
        commit(proposals,wave)

    if len(trace)!=budget:
        raise ValueError("quota")
    return trace,dict(waves=waves,design_size=design,design_attempted=len(reserved),
                      allocation=allocation,sparse=bool(seen),fallback=dict(offsets)),nominations
