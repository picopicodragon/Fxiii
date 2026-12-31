"""Retrospective evidence only. This module never changes decisions or promotes a model."""
from collections import Counter, defaultdict
from random import Random
from statistics import median


def contrast(data,left,right):
    weeks,anchors = Counter(),Counter()
    z = Counter()
    for meta,books in data:
        a,b = books[left],books[right]
        if a["net"] is None or b["net"] is None:
            z["excluded"] += 1
            continue
        x,y = a["net"],b["net"]
        v = x-y
        z.update(n=1,left=x,right=y,delta=v,higher=int(v>0),lower=int(v<0),
                 missed=y if not a["entries"] and y>0 else 0.,
                 avoided=-y if not a["entries"] and y<0 else 0.)
        weeks[meta["week"]] += v
        anchors[meta["anchor"][0]] += v
    # Cluster by MT4 inception week. Not an independent validation or a multiplicity correction.
    rng = Random(519)
    if weeks:
        values = list(weeks.values())
        draws = sorted(sum(rng.choices(values,k=len(values))) for _ in range(1000))
        z.update(low=draws[24],high=draws[974],weeks=len(weeks),
                 ex_best=z["delta"]-max(values),ex_anchor=z["delta"]-max(anchors.values()))
    return z


def shortlist(tuning,names):
    eligible = [row for _,row in tuning if all(row[k]["net"] is not None for k in names)]
    if not eligible:
        return None
    return max(names,key=lambda k:sum(row[k]["net"] for row in eligible))


def compare(tuning,validation,names):
    search = [k for k in names if k.startswith("search")]
    prefixes = {}
    for size in sorted({min(36,len(search)),len(search)}):
        subset = search[:size]
        best = shortlist(tuning,subset)
        if best:
            prefixes[str(size)] = dict(chosen=best,
                vs_full=contrast(validation,best,"full"),vs_cash=contrast(validation,best,"cash"))
    # Always compare prefixes on identical evaluation episodes, including cash outcomes.
    selected = [r["chosen"] for r in prefixes.values()]
    extended = contrast(validation,selected[-1],selected[0]) if len(selected)>1 else None
    controls = {k:contrast(validation,"full",k) for k in names if k!="full" and k not in search}
    common = [(m,b) for m,b in validation if all(b[k]["net"] is not None for k in search)]
    totals = [sum(b[k]["net"] for _,b in common) for k in search]
    paths = {tuple(round(b[k]["net"],6) for _,b in common) for k in search}
    return dict(controls=controls,prefixes=prefixes,extension=extended,search_common=len(common),
                positive=sum(x>0 for x in totals),median=median(totals) if common else None,
                distinct_returns=len(paths) if common else 0)


def autopsy(data):
    groups = defaultdict(Counter)
    examples = defaultdict(list)
    for meta,books in data:
        b = books["full"]
        value = b["net"]
        if value is None:
            groups["incomplete"][b["censor"]] += 1
            continue
        x = meta["excursion"]
        labels = [meta["regime"],"active" if b["entries"] else "skipped"]
        if x is not None and x>=2:
            labels.append("large")
        for field in ("stronger_peer","stopped_loss","reentry","adds","reductions","transitions"):
            if b["counts"].get(field):
                labels.append(field)
        for name in labels:
            groups[name].update(n=1,net=value,positive=int(value>0),
                                participation=int(b["entries"]>0),peak=b["peak"],
                                gave_back=b["peak"]-value)
        for _,_,reason,pnl,_,_,_,_,origin,*_ in b["exits"]:
            groups["trade/"+origin].update(n=1,net=pnl,positive=int(pnl>0))
            groups["exit/"+reason].update(n=1,net=pnl,positive=int(pnl>0))
        for _,_,reason,pnl,*_,best,end,source in b.get("after",[]):
            groups["post/"+reason].update(n=1,recovered=int(best>=0),
                ended_ahead=int(end>0),lost_then_ahead=int(pnl<0 and end>0))
        control = books["freeze"]["net"]
        for kind,amount in (("loss",-value),("giveback",b["peak"]-value),
                            ("gain",value),("miss",x if not b["entries"] else None),
                            ("intervention",value-control if control is not None else None)):
            if amount and amount>0:
                examples[kind].append([amount,meta["start"],list(meta["anchor"])])
    return dict(groups=groups,examples={k:sorted(v,reverse=True)[:10] for k,v in examples.items()})
