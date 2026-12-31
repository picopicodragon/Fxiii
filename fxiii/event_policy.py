"""Factorial comparisons of schedules and selection rules with identical inputs and exits."""
from collections import Counter, defaultdict, namedtuple
import gzip
from heapq import merge
from itertools import groupby
from math import sqrt

from . import event_clock as clock, linked_policy as lp, linked_study as prev
from . import mt4_bars as mt, opportunity_replay as op

METHODS = ("structure","opposite","global","local","lower","relative","strict")
Option = namedtuple("Option","symbol side key width mark fx regime relative cluster")
WEEK = 7*mt.DAY


def panels(folder,symbols):
    def stream(s):
        for r in op.records(folder/(s+".gz")):
            yield r[0],s,r
    for at,group in groupby(merge(*(stream(s) for s in sorted(symbols))), key=lambda x:x[0]):
        yield at,{s:r for _,s,r in group}


def relative(rows):
    # Signed 60-bar peer returns, excluding the target pair from both legs.
    total, n = Counter(), Counter()
    for s,r in rows.items():
        total[s[:3]] += r[2]
        total[s[3:]] -= r[2]
        n[s[:3]] += 1
        n[s[3:]] += 1
    return {s: ((total[s[:3]]-r[2])/(n[s[:3]]-1)-(total[s[3:]]+r[2])/(n[s[3:]]-1)
                if min(n[s[:3]],n[s[3:]]) >= 3 else None) for s,r in rows.items()}


def project(rows,strength):
    sides = Counter()
    for s,r in rows.items():
        for side in {x[1] for x in r[6]}:
            sides[s[:3],side] += 1
            sides[s[3:],-side] += 1
    options,labels = {},{}
    for s,r in rows.items():
        if not r[6]:
            continue
        q = s[3:]
        fx = 1. if q=="JPY" else rows[q+"JPY"][1] if q+"JPY" in rows else None
        if q=="MXN" and "USDJPY" in rows and "USDMXN" in rows:
            fx = rows["USDJPY"][1]/rows["USDMXN"][1]
        for key,side,width,state,path,other in r[6]:
            regime = key+"/"+"/".join(map(str,state))
            crowd = max(sides[s[:3],side],sides[s[3:],-side])
            value = strength.get(s)
            edge = (value-r[2])*side if value is not None else None
            o = Option(s,side,key,width,r[1],fx,regime,edge,crowd)
            options.setdefault(s,[]).append(o)
            labels[o] = ((r[0]+60,r[5]) if r[5] is not None else None,path,other)
    return options,labels


def bounds(samples, prior=None):
    """Week-level observations. Partial pooling uses only training weeks."""
    ys = sorted((k,v[1]/v[0],v[2]/v[0]) for k,v in samples.items())
    if len(ys)<12:
        return None
    out = {}
    for i,field in ((1,"net"),(2,"contrast")):
        values = [row[i] for row in ys]
        n = len(values)
        mean = sum(values)/n
        shrink = (mean*n+12*prior[field])/(n+12) if prior else mean
        se = sqrt(sum((v-mean)**2 for v in values)/n/(n-1))
        halves = (values[:n//2],values[n//2:])
        out[field] = shrink
        out[field+"_lower"] = min(shrink-2*se,*(sum(h)/len(h) for h in halves))
    return dict(out,weeks=len(ys))


def fit(folder,symbols):
    grouped = defaultdict(lambda:defaultdict(lambda:[0,0.,0.]))
    for s in symbols:
        for at,_,_,_,_,_,items in op.records(folder/(s+".gz")):
            week = mt.bucket(mt.broker_time(at),WEEK)
            for k,side,_,state,a,b in items:
                if not a or a[1] is None or b[1] is None:
                    continue
                for field in (k,k+"/"+"/".join(map(str,state))):
                    z = grouped[field][week]
                    z[0] += 1
                    z[1] += a[1]
                    z[2] += a[1]-b[1]
    model = {}
    for field,samples in sorted(grouped.items()):
        model[field] = bounds(samples,model.get(field.split("/")[0]))
    return model


def rankings(options, model, switch):
    """The same ranking inputs must give the same decisions under any outcome permutation."""
    scores = defaultdict(list)
    for o in options:
        level = {"swing":6,"daily":4,"day":2,"H4":5,"D1":3,"H1":1}[o.key.split("/")[0]]
        global_est = model.get(o.key)
        estimate = model.get(o.regime) or global_est
        scores["structure"].append((level,o))
        scores["opposite"].append((level,o))
        if o.relative is not None:
            scores["relative"].append((o.relative/o.cluster,o))
        if global_est:
            scores["global"].append((global_est["net"],o))
        if estimate:
            scores["local"].append((estimate["net"],o))
            edge = min(estimate["net_lower"],estimate["contrast_lower"])
            scores["lower"].append((edge,o))
            if edge>switch:
                scores["strict"].append((level+edge/(1+edge),o))
    return {k:[o for _,o in sorted(v,key=lambda x:(-x[0],x[1].symbol,x[1].key))]
            for k,v in scores.items()}


def group_clocks(rows,strength,server,last,recent):
    result = defaultdict(set)
    for s,r in rows.items():
        value = strength[s]
        old = last.get(s)
        flip = bool(old and value is not None and old[0]+300==server and old[1]*value<0)
        if value is not None:
            last[s] = (server,value)
        signal = any("/" in item[0] for item in r[6])
        for name in clock.clocks(server,r[3],r[4],flip,recent.get(s),signal):
            result[name].add(s)
            if name=="debounced":
                recent[s] = server
    return result


def basket(options):
    result, used = [],set()
    for o in options:
        if o.symbol[:3] not in used and o.symbol[3:] not in used:
            used.update((o.symbol[:3],o.symbol[3:]))
            result.append(o)
            if len(result)==3:
                break
    return result


def score(folder,symbols,cfg,phase,model):
    fee,switch = cfg["fee"],cfg["switch"]
    methods = [c+"/"+r for c in clock.CLOCKS for r in METHODS]
    accounts = {k:lp.Account(cfg["initial"],fee,switch) for k in methods}
    stats = {k:Counter() for k in methods}
    weekly = defaultdict(Counter)
    pairs = defaultdict(Counter)
    missed = defaultdict(Counter)
    by_year = defaultdict(Counter)
    mix = defaultdict(Counter)
    last, recent, previous = {}, {}, {}
    with gzip.open(folder/"decisions.gz","wb",1) as log:
        for at,rows in panels(folder,symbols):
            server = mt.broker_time(at)
            week = mt.bucket(server,WEEK)
            year = mt.datetime.fromtimestamp(server,mt.timezone.utc).year
            strength = relative(rows)
            clocks = group_clocks(rows,strength,server,last,recent)
            options,labels = project(rows,strength)
            ranks = rankings((o for group in options.values() for o in group),model,switch)
            trace, values = {},{}
            for c,allowed in clocks.items():
                picks = {k:next((o for o in group if o.symbol in allowed),None) for k,group in ranks.items()}
                candidates = [o for o in ranks.get("relative",[]) if o.symbol in allowed]
                if candidates:
                    for j,group in (("single",candidates[:1]),("diverse",basket(candidates))):
                        # Same unit risk, no assumption that three full lots can coexist.
                        if all(labels[o][1] and labels[o][1][1] is not None for o in group):
                            gain = sum(labels[o][1][1]*o.mark/(10000*o.width) for o in group)/len(group)
                            pairs[c+"/"+j].update(n=1,risk_units=gain,legs=len(group))
                decisions = []
                for rule in METHODS:
                    key = c+"/"+rule
                    z = stats[key]
                    z["checks"] += 1
                    candidate = picks.get(rule)
                    o = candidate
                    fill = path = None
                    if candidate:
                        fill,path,other = labels[candidate]
                        if rule=="opposite":
                            o = o._replace(side=-o.side,key="reverse_"+o.key)
                            path,other = other,path
                        extra = switch if previous.get(key) not in (None,o.key) else 0.
                        previous[key] = o.key
                        mix[key][o.key] += 1
                        if path and path[1] is not None:
                            y = path[1]-extra
                            z.update(n=1,net=y,wins=int(y>0),stress=y-2*(fee+extra),
                                     minutes=(path[0]-fill[0])/60,positive=max(0,y),negative=min(0,y))
                            if other[1] is not None:
                                z.update(common=1,vs_reverse=y-other[1])
                            estimate = model.get(o.regime) or model.get(candidate.key)
                            if estimate and rule in ("local","lower","strict"):
                                z.update(calibrated=1,absolute_error=abs(y-estimate["net"]))
                            values[key] = y
                            weekly[key][week] += y
                            by_year[key+"/"+str(year)].update(n=1,net=y)
                        else:
                            z["missing"] += 1
                    else:
                        z["pass"] += 1
                    status = accounts[key].step(at,o,fill,path)
                    decisions.append((o.symbol,o.key,o.side,status) if o else status)
                trace[c] = decisions
                if not picks.get("strict") and c+"/local" in values:
                    y = values[c+"/local"]
                    missed[c].update(n=1,avoided=max(0,-y),forgone=max(0,y),wins=int(y>0))
            for k,y in values.items():
                c,r = k.split("/")
                for control in {"hour/"+r,c+"/structure"}-{k}:
                    if control in values:
                        lp.difference(pairs[k+" vs "+control],y,values[control])
                if server%3600:
                    stats[k].update(off_hour=1,off_net=y)
            prev.write(log,(at,trace))
    end = mt.utc_time(mt.period_range(cfg["months"][phase][-1])[1])
    for k,z in stats.items():
        if weekly[k]:
            z.update(weeks=len(weekly[k]),ex_best=z["net"]-max(weekly[k].values()))
    return dict(stats=stats,accounts={k:a.report(end) for k,a in accounts.items()},
                mix=mix,missed=missed,years=by_year,pairs=pairs)
