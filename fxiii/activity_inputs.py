"""As-of activity and training labels for sealed, offline episodes."""
from collections import Counter, defaultdict
from math import log, log1p
from statistics import median
from typing import NamedTuple

from . import mt4_bars as mt, opportunity_replay as op

H4 = 14400
WEEK = 604800


class Bar(NamedTuple):
    start: int
    v: float | None
    w: float | None
    mid: float
    bid: float
    ask: float
    spread: float
    n: int
    width: float


class Context(NamedTuple):
    w: float
    v: float
    multi: int
    late: float
    turn: int
    peers: float
    prior: int
    quiet: bool
    mid: float
    spread: float
    hour: int
    ready: bool
    age: int
    depth: int
    bid: float
    ask: float


def normalize(series, at, current):
    values = [series[k] for k in (at-j*WEEK for j in range(1,9)) if k in series]
    return current-sum(values)/len(values) if len(values)>=4 else None


def group(rows,server,seconds):
    import numpy as np
    base = 3*mt.DAY if seconds==WEEK else 0
    bucket = (server-base)//seconds*seconds+base
    j = np.r_[0,np.flatnonzero(bucket[1:]!=bucket[:-1])+1]
    k = np.r_[j[1:],len(rows)]-1
    counts = np.add.reduceat(rows['n'],j)
    widths = 10000*np.log(np.maximum.reduceat(rows['bh'],j)/np.minimum.reduceat(rows['bl'],j))
    vhist,whist,bars = {},{},{}
    for i,end,num,width in zip(j,k,counts,widths):
        start = int(bucket[i])
        duration = int(end-i+1)
        required = {WEEK:6480,86400:1296}.get(seconds,seconds//60-5)
        if duration<required:
            continue
        a,b = rows[i],rows[end]
        v,w = log1p(num),log1p(width)
        bars[start] = Bar(start,normalize(vhist,start,v),normalize(whist,start,w),
                         10000*log((b['bc']+b['ac'])/(a['bo']+a['ao'])),
                         10000*log(b['bc']/a['bo']),10000*log(b['ac']/a['ao']),
                         10000*log(b['ac']/b['bc']),duration,float(width))
        vhist[start],whist[start] = v,w
    return bars


def build_symbol(job):
    import numpy as np
    home,folder,s,refs = job
    parts = []
    for name,key in refs:
        f = home/(name+".npy")
        op.verify(f,key)
        parts.append(np.load(f,allow_pickle=False))
    x = np.concatenate(parts)
    if np.any(np.diff(x['t'])<=0):
        raise ValueError("duplicate or reversed minute")
    np.save(folder/(s+".npy"),x,allow_pickle=False)
    hours,ix = np.unique(x['t']//3600,return_inverse=True)
    server = np.array([mt.broker_time(int(h)*3600) for h in hours])[ix]+x['t']%3600
    if np.any(np.diff(server)<=0):
        raise ValueError("server collision")
    return s,{f:group(x,server,mt.SECONDS[f]) for f in ('H1','H4','D1','W1')},len(x)


def activity(history,start):
    z = history.get(start)
    return z.v if z else None


def last(table,f,at):
    sec = mt.SECONDS[f]
    start = mt.bucket(at,sec)-sec
    z = table[f].get(start)
    if f=="D1" and (start//86400+3)%7==6:
        z = table[f].get(start-2*sec)
    return z


def context(table,at,other):
    z = last(table,"H4",at)
    if not z or z.w is None:
        return None
    h = table['H4']
    u,p = h.get(z.start-2*H4),h.get(z.start-H4)
    seen = bool(p and p.v is not None)
    v = z.v
    levels = [last(table,f,at) for f in ('H1','D1','W1')]
    vals = [b.v for b in levels if b and b.v is not None]
    up = len(vals)==3 and min(vals)>0
    down = len(vals)==3 and max(vals)<0
    hour = levels[0]
    late = hour.v-v if hour and hour.v is not None else 0.
    turn = 0
    if seen and u and u.v is not None:
        turn = int(p.v>max(u.v,v))-int(p.v<min(u.v,v))
    prior = (1 if max(p.w,p.v)>=.2 else -1) if seen else 0
    age = 0
    for j in range(1,43):
        b = h.get(z.start-(j-1)*H4)
        if not b or b.w is None or b.w<.2:
            break
        age = j
    return Context(z.w,v,int(up)-int(down),late,turn,other if other is not None else 0.,
                   prior,bool(seen and z.w<.2 and p.w<.2),z.mid,z.spread,
                   at//3600%24,other is not None,age,len(vals),z.bid,z.ask)


def group_key(c,volume=True,frames=True,network=True,life=True):
    width = 1 if c.w>.5 else -1 if c.w<-.2 else 0
    activity_bin = (1 if c.v>.5 else -1 if c.v<-.2 else 0) if volume else 0
    multi = c.multi if frames and volume else 0
    extra = (int(c.peers>.2)-int(c.peers<-.2)) if network and volume and c.ready else 0
    stage = (c.prior if volume and width>0 else int(c.quiet)) if life else 0
    return width,activity_bin,multi,extra,stage


def forecasts(c,model,flags):
    key = group_key(c,*flags)
    base = model.get(str(key[0]),[.16,.5,.5,.5,30.,0.])
    return model.get(str(key),base)


def estimate(samples):
    """Only adjacent training bars enter these conditional distributions."""
    sums = defaultdict(Counter)
    for c,b in samples:
        outcomes = (b.w>=log(1.5),b.mid>0,b.bid>0,b.ask>0,min(b.width,300.))
        for key in {str(group_key(c)[0]),*(str(group_key(c,*flags)) for flags in MASKS.values())}:
            sums[key].update({i:float(x) for i,x in enumerate(outcomes)})
            sums[key]["n"] += 1
    def rate(row,prior,k):
        return [(row[i]+prior[i]*k)/(row["n"]+k) for i in range(5)]+[row["n"]]
    data = {k:rate(row,[.16,.5,.5,.5,30.],40) for k,row in sums.items() if not k.startswith("(")}
    for key,row in sums.items():
        if key.startswith("("):
            data[key] = rate(row,data[key[1:].split(",")[0]],80)
    return data


MASKS = {"price":(False,False,False,False),"own":(True,False,False,False),
         "frames":(True,True,False,False),"network":(True,True,True,False),
         "full":(True,True,True,True),"no_frames":(True,False,True,True),
         "no_network":(True,True,False,True),"no_activity":(False,False,False,True)}


def prepare(tables,cfg):
    # The market-wide aggregate omits both legs. Only bars already closed at t count.
    all_v = defaultdict(dict)
    for s,table in tables.items():
        for t,b in table['H4'].items():
            if b.v is not None:
                all_v[t][s] = b.v
    samples = defaultdict(list)
    contexts = {}
    for phase,months in cfg["months"].items():
        start = mt.period_range(months[0])[0]
        end = mt.period_range(months[-1])[1]-(cfg['embargo']*3600 if phase!="validation" else 0)
        for s in cfg["symbols"][phase]:
            table = tables[s]
            for t,b in table["H4"].items():
                if b.w is None or not start<=t+H4<end:
                    continue
                other = [v for k,v in all_v[t].items() if s[:3] not in (k[:3],k[3:])
                         and s[3:] not in (k[:3],k[3:]) and k in cfg["symbols"][phase]]
                level = median(other) if len(other)>=8 else None
                for i in range(4):
                    at = t+H4+i*3600
                    if at<end:
                        contexts[s,at] = context(table,at,level)
                target = table["H4"].get(t+H4)
                if target and target.w is not None and t+2*H4<=end:
                    samples[phase].append((contexts[s,t+H4],target))
    model = estimate(samples['training'])
    diagnostics = {}
    for phase,rows in samples.items():
        if phase=="training":
            continue
        groups = defaultdict(Counter)
        for c,b in rows:
            for label,flags in MASKS.items():
                pred = forecasts(c,model,flags)
                actual = (b.w>=log(1.5),b.mid>0,b.bid>0,b.ask>0)
                for zone in ("all","boundary" if c.hour in (0,20) else "inside"):
                    count = groups[label+"/"+zone]
                    count["n"] += 1
                    for j,key in enumerate(("range","mid","bid","ask")):
                        count[key] += (pred[j]-actual[j])**2
                    count["absolute_bp"] += abs(pred[4]-b.width)
        diagnostics[phase] = groups
    return contexts,model,diagnostics
