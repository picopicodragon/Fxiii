"""Aligned M15 observations for research, without selecting on candidates or future availability."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from . import joint_catalog as cat, mt4_bars as mt, linked_market as linked
from .joint_study import load, save, adjacent, table, references

MISSING = -2


def snapshot(a, sec, at):
    # All times here are MT4 server seconds. No carry over a missing expected close.
    ix = a["t"].searchsorted(at-sec,side="right")-1
    valid = (ix>=2)&(at-a["t"][ix]<2*sec)
    links = np.r_[False,adjacent(a["t"],sec)]
    valid &= links[ix]&links[np.maximum(0,ix-1)]
    j,k = np.maximum(0,ix-1),np.maximum(0,ix-2)
    c,v = a["c"],a["v"]
    def move(x):
        return np.sign(x).astype("i1")
    now,prev = c[ix]-c[j],c[j]-c[k]
    return valid,linked.Frame(move(now),move(v[ix]-v[j]),move(prev),move(v[j]-v[k]),
                               abs(now)>abs(prev),v[ix]>1.5*v[j],None)


def flags(lower,middle,upper):
    """Vector form of linked_market.signals. Signed bit mask is relative to center move."""
    lo,m,hi = lower,middle,upper
    p = m.p
    same,turn = hi.p==p,lo.p==-p
    up,down = m.v>0,m.v<0
    tests = (same & up & (hi.v>0) & (lo.p==p) & (lo.v>0),
             same & m.surge & turn & (lo.v>0),
             down & turn & (hi.v<0),
             (hi.p==-p) & down & turn & (lo.v>0),
             (m.prev_v>0) & down & turn & (hi.v<=0),
             (m.prev_v<0) & up & (lo.p==p) & same,
             same & up & turn & (lo.v<0),
             (hi.p==-p) & up & (lo.p==p) & (lo.v>0),
             (hi.p==-p) & (hi.v>0) & down & (lo.v<0),
             same & (m.prev_p==-p) & (lo.p==p) & (lo.prev_v<0) & (lo.v>0),
             same & m.faster & up & lo.faster & (lo.p==p) & (hi.v>=0),
             same & ~m.faster & down & (lo.prev_p==p) & turn)
    return p*sum(x.astype("i2")<<j for j,x in enumerate(tests))


def decode(code):
    if code == -32768:
        return None
    return {name:(1 if code>0 else -1)*(1 if j in (0,5,6,7,9,10) else -1)
            for j,name in enumerate(linked.FAMILIES) if abs(int(code)) & (1<<j)}


def strengths(paths):
    """Contemporaneous H4 cross-sectional returns. Each pair contributes exactly once."""
    totals = defaultdict(lambda:defaultdict(lambda:[0.,0]))
    for pair,series in paths.items():
        if "H4" not in series:
            continue
        a = load(series["H4"])
        for t,x in zip(a["t"],10000*np.log(a["c"]/a["o"])):
            for currency,sign in ((pair[:3],1),(pair[3:],-1)):
                row = totals[int(t)+14400][currency]
                row[0] += sign*x
                row[1] += 1
    return totals


def peer(totals,pair,at,a):
    times = at//14400*14400
    end,idx = np.unique(times,return_inverse=True)
    out = np.full(len(end),np.nan)
    if a is None:
        return out[idx]
    own = dict(zip(a["t"]+14400,10000*np.log(a["c"]/a["o"])))
    for i,t in enumerate(end):
        if t in own:
            b,q = totals[t][pair[:3]],totals[t][pair[3:]]
            if min(b[1],q[1])>=2:
                out[i] = (b[0]-own[t])/(b[1]-1)-(q[0]+own[t])/(q[1]-1)
    return out[idx]


def outcomes(a,at,sec,only=None):
    """Separate, retrospective close-to-close labels at exact endpoints. No trading fills."""
    y = np.full((len(at),len(cat.HORIZONS)),np.nan,dtype="f4")
    end = a["t"]+sec
    ix = end.searchsorted(at).clip(max=len(a)-1)
    for j,h in enumerate(cat.HORIZONS):
        if h*60%sec or (only is not None and h not in only):
            continue
        # Elapsed UTC minutes even when MT4 changes its offset.
        target = at+60*h
        adj = np.zeros(len(at),dtype="i4")
        for year in np.unique(target.astype("datetime64[s]").astype("datetime64[Y]")).astype(int)+1970:
            for bound,delta in zip(mt.offsets(mt.period_range(f"{year}06")[0]//86400),(3600,-3600)):
                edge = mt.broker_time(bound)-delta
                adj[(at<edge)&(target>=edge)] += delta
        target = target+adj
        k = end.searchsorted(target).clip(max=len(a)-1)
        good = (end[ix]==at)&(end[k]==target)
        y[good,j] = 10000*np.log(a["c"][k[good]]/a["c"][ix[good]])
    return y


def panel(dest,src,pair,paths,totals):
    frames = {k:load(v) for k,v in paths.items()}
    a = frames["M15"]
    at = a["t"]+900
    n = len(at)
    features = np.zeros(n,dtype=[("at","i8"),("peer_bp","f4"),
                                  ("price","i1",7),("ticks","i1",7),("signals","i2",5)])
    features["at"] = at
    features["peer_bp"] = peer(totals,pair,at,frames.get("H4"))
    features["price"] = features["ticks"] = MISSING
    features["signals"] = -32768
    values = {}
    for i,(f,sec) in enumerate(mt.SECONDS.items()):
        if f in frames:
            ok,bar = snapshot(frames[f],sec,at)
            values[i] = ok,bar
            features["price"][ok,i] = bar.p[ok]
            features["ticks"][ok,i] = bar.v[ok]
    for i in range(1,6):
        if all(j in values for j in (i-1,i,i+1)):
            lo,m,hi = [values[j] for j in (i-1,i,i+1)]
            ok = lo[0]&m[0]&hi[0]
            features["signals"][ok,i-1] = flags(lo[1],m[1],hi[1])[ok]
    prefix = src+"_"+pair
    save(dest/(prefix+".panel.npy"),features)
    y = outcomes(a,at,900)
    for j,f in enumerate(("M1","M5")):
        if f in frames:
            y[:,j] = outcomes(frames[f],at,mt.SECONDS[f],{cat.HORIZONS[j]})[:,j]
    save(dest/(prefix+".future.npy"),y)
    signals = features["signals"]
    known = signals!=-32768
    any_hit = np.any(known & (signals!=0),axis=1)
    return dict(source=src,symbol=pair,n=n,hit=int(any_hit.sum()),
                no_signal=int((~any_hit & known.all(axis=1)).sum()),
                incomplete_no_hit=int((~any_hit & ~known.all(axis=1)).sum()),
                peers=int(np.isfinite(features["peer_bp"]).sum()),
                **{f"future_{m}":int(np.isfinite(y[:,j]).sum()) for j,m in enumerate(cat.HORIZONS)})


def build(dest,workers=1):
    from concurrent.futures import ThreadPoolExecutor
    sources = defaultdict(lambda:defaultdict(dict))
    for p in sorted(dest.glob("*.bars.npy")):
        src,s,f = p.name.split(".")[0].split("_")
        sources[src][s][f] = p
    rows,network = [],[]
    for src,pairs in sources.items():
        totals = strengths(pairs)
        for t,cc in sorted(totals.items()):
            network.append(dict(source=src,at=t,**{s:cc[s][0]/cc[s][1] if s in cc else None
                                                    for s in cat.AREAS.values()}))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(panel,dest,src,pair,paths,totals) for pair,paths in pairs.items()
                     if "M15" in paths]
            for task in tasks:
                row = task.result()
                rows.append(row)
                print("panel",len(rows),src,row["symbol"],flush=True)
    table(dest/"panels.csv",rows)
    table(dest/"currencies.csv",network)

def observation(dest,source,symbol,index,mesh_id,macro_id):
    """Read one logical cross without touching future labels or substituting for actual L1."""
    from . import timeframes, fundamentals, macro_lab
    key = source+"_"+symbol
    require_key = key+"_M15"
    if require_key not in json.loads((dest/"sources.json").read_bytes())["files"]:
        raise KeyError(key)
    rows = load(dest/(key+".panel.npy"))
    if type(index) is not int or not 0<=index<len(rows):
        raise IndexError(index)
    config,levels = cat.coordinates(mesh_id,macro_id)
    row = rows[index]
    utc = mt.utc_time(int(row["at"]))
    sim = macro_lab.synthetic("grid_"+str(macro_id),symbol,utc,0)
    features = fundamentals.evaluate(sim,symbol,utc,offline=True)
    def unpack(name):
        return {k:None if v==MISSING else int(v) for k,v in zip(mt.SECONDS,row[name])}
    move,vol = unpack("price"),unpack("ticks")
    tm = timeframes.Timing(move["M15"],move["M5"],move["M1"],vol["M15"])
    return dict(utc=utc,symbol=symbol,price=move,ticks=vol,
                peer_bp=float(row["peer_bp"]) if np.isfinite(row["peer_bp"]) else None,
                timing=tm._asdict(),phase=tm.phase(move["W1"],move["D1"],move["H4"],move["H1"]),
                signals={k:decode(int(v)) for k,v in zip(linked.CENTERS,row["signals"])},
                mesh=config,simulated=dict(levels=levels,features=features,
                    center=timeframes.center(move,features and features["pressure"],features and features["risk"])),
                observed=cat.actual(references(dest)[1],symbol,utc),execution=False,dispatch=False)
