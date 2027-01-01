"""NumPy implementation of the local-only, all-observation research dataset."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import json
import re

import numpy as np

from . import joint_catalog as cat, mt4_bars as mt, macro_replay
from .contracts import require
from .dynamic_l2 import digest_file

EMPTY = 255
CHUNK = 300_000
KEYS = ("source","symbol","frame","period")
D = mt.DAY


def save(path, a):
    with path.open("xb") as f:
        np.save(f,a,allow_pickle=False)


def table(path, records):
    rows = iter(records)
    head = next(rows,None)
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        if head is not None:
            writer = csv.DictWriter(f,fieldnames=list(head))
            writer.writeheader()
            writer.writerow(head)
            writer.writerows(rows)


def load(p):
    return np.load(p,allow_pickle=False,mmap_mode="r")


def adjacent(t,sec):
    dt = np.diff(t)
    ok = dt==sec
    if sec==D:
        ok |= (dt==3*D)&((t[1:]//D+3)%7==0)
    return ok


def turns(a,sec):
    """Index by confirmation close. Pivot is row j-1, not known until j."""
    t,h,l,v = (a[k] for k in ("t","h","l","v"))
    ok = adjacent(t,sec)
    valid = ok[:-1]&ok[1:]
    out = np.full((len(t),2),EMPTY,dtype="u1")
    for j,(hi,lo) in enumerate(((h,l),(v,v))):
        peak = (hi[1:-1]>hi[:-2]) & (hi[1:-1]>hi[2:])
        bottom = (lo[1:-1]<lo[:-2]) & (lo[1:-1]<lo[2:])
        out[2:,j] = np.where(valid,peak+2*bottom,EMPTY)
    return out


def prior(history,days):
    dates = np.array(sorted(history),dtype="i8")
    index = dates.searchsorted(days,side="left")-1
    age = days-dates[index]
    return np.where((index>=0)&(age<=7),np.array([history[d] for d in dates],dtype=float)[index],np.nan)


@lru_cache(maxsize=1)
def references(dest):
    rates = json.loads((dest/"policy.json").read_bytes())
    timeline = macro_replay.Timeline(json.loads((dest/"actual.json").read_bytes()))
    return {k:{int(d):v for d,v in hist.items()} for k,hist in rates.items()},timeline


def rate_map(dest,symbol):
    rates,_ = references(dest)
    start = min(min(r) for r in rates.values())
    stop = max(max(r) for r in rates.values())+8
    days = np.arange(start,stop)
    a,b = (prior(rates[c],days) for c in (symbol[:3],symbol[3:]))
    delta = a-b
    change = delta-np.roll(delta,30)
    change[:30] = np.nan
    band = np.where(np.isfinite(change),np.sign(np.round(change,8))+1,3).astype("u1")
    rows = np.rec.fromarrays([days,a,b,delta,change,band],names="day,base,quote,gap,change30,band")
    return rows


def actual_rows(a,sec,pair,timeline):
    # Sparse join, including no-turn controls and decisions with insufficient evidence.
    t = a["t"]
    for i,rec in enumerate(timeline.rows):
        stop = min(rec["valid_until"],timeline.times[i+1] if i+1<len(timeline.rows) else float("inf"))
        first = t.searchsorted(mt.broker_time(rec["at"])-sec)
        last = t.searchsorted(mt.broker_time(stop)-sec)
        for j in range(first,last):
            close = mt.utc_time(int(t[j])+sec)
            event = cat.actual(timeline,pair,close)
            if event and event["record"]==rec["id"]:
                yield dict(index=j,close_utc=close,**event)


def validate(a,sec):
    require(len(a)>0 and np.all(np.diff(a["t"])>0),"ordering")
    base = 3*D if sec==7*D else 0
    require(np.all((a["t"]-base)%sec==0),"alignment")
    for k in ("o","h","l","c","v"):
        require(np.all(np.isfinite(a[k]) & (a[k]>0)),"bar_domain")
    require(np.all((a["h"]>=np.maximum(a["o"],a["c"])) &
                   (a["l"]<=np.minimum(a["o"],a["c"]))),"bar_range")


def series(job):
    dest,name,path,digest = job
    src,s,f = name.split("_")
    sec = mt.SECONDS[f]
    require(digest_file(Path(path))==digest,"price_volume_changed")
    a = load(path)
    validate(a,sec)
    # Materialize raw paired observations separately from confirmation flags.
    save(dest/(name+".bars.npy"),a)
    rates = load(dest/(s+".rates.npy"))
    _,timeline = references(dest)
    out = np.lib.format.open_memmap(dest/(name+".events.npy"),mode="w+",dtype="u1",shape=(len(a),3))
    for start in range(0,len(a),CHUNK):
        end = min(len(a),start+CHUNK)
        left = max(0,start-2)
        out[start:end,:2] = turns(a[left:end],sec)[start-left:]
        # Retrospective only. Prior calendar day at the pivot bar's close.
        day = a["t"][start:end]//D
        if sec==D:
            day = day-2*((day+3)%7==0)
        k = day-rates["day"][0]
        out[start:end,2] = np.where((k>=0)&(k<len(rates)),rates["band"][k.clip(0,len(rates)-1)],3)
    out.flush()
    real = []
    for item in actual_rows(a,sec,s,timeline):
        j = item["index"]
        item.update(source=src,symbol=s,frame=f,
                    confirmed=out[j,:2].tolist(),at_pivot=out[j+1,:2].tolist() if j+1<len(a) else None)
        real.append(item)
    keys = np.searchsorted(a["t"],cat.BOUNDARIES)
    summaries = []
    cells = []
    for phase,(lo,hi) in enumerate(zip([0,*keys],[*keys,len(a)])):
        if lo==hi:
            continue
        n = int(hi-lo)
        # Both sides of lagged comparisons stay inside the same period and continuous run.
        block = out[lo:hi]
        t = a["t"][lo:hi]
        gap = (~adjacent(t,sec)).cumsum(dtype="i4")
        run = np.r_[np.int32(0),gap]
        for lag in range(-3,4):
            m = n-abs(lag)
            if m<1:
                continue
            v,p = max(0,-lag),max(0,lag)
            x,y = block[v:v+m,1],block[p:p+m,0]
            good = (x<4)&(y<4)&(run[v:v+m]==run[p:p+m])
            # Condition on the rate regime at the earlier pivot, for both lag signs.
            code = 16*block[:m,2]+4*x+y
            hist = np.bincount(code[good],minlength=64).reshape(4,4,4)
            for band,g in enumerate(hist):
                if g.sum():
                    cells.append((phase,lag,band,g.tolist()))
        summaries.append(dict(period=phase,n=n,start=int(t[0]),last=int(t[-1]),
                              invalid=int((block[:,0]==EMPTY).sum()),
                              thin=int((a["n"][lo:hi]<max(1,(7200 if sec==7*D else sec//60)-5)).sum())
                              if src!="R" else None))
    return name,summaries,cells,real

def generate(root,dest,workers):
    src = json.loads((root/"input.json").read_bytes())
    dest.mkdir()
    cat.catalog_files(root,dest,src["meta"])
    jobs = []
    for name,(path,digest) in src["files"].items():
        require(re.fullmatch(r"(H|R|P[0-9]{4,6})_[A-Z]{6}_(M1|M5|M15|H1|H4|D1|W1)",name),"source")
        jobs.append((dest,name,path,digest))
    for s in sorted({j[1].split("_")[1] for j in jobs}):
        save(dest/(s+".rates.npy"),rate_map(dest,s))
    cat.write(dest/"sources.json",src)
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(series,j) for j in jobs]
        for item in as_completed(futures):
            name,*values = item.result()
            results[name] = values
            if len(results)%10==0 or len(results)==len(jobs):
                print("series",len(results),len(jobs),flush=True)
    summaries,cells,actual = [],[],[]
    for name,(summary,groups,observations) in sorted(results.items()):
        key = dict(zip(KEYS,name.split("_")))
        summaries.extend(dict(**key,**v) for v in summary)
        actual.extend(observations)
        for period,lag,band,hist in groups:
            cells.append(dict(**key,period=period,lag=lag,band=band,
                              **{f"v{i}p{j}":n for i,row in enumerate(hist) for j,n in enumerate(row)}))
    table(dest/"coverage.csv",summaries)
    table(dest/"joint.csv",cells)
    cat.write(dest/"observed.json",actual)
    print("paired",len(summaries),len(cells),len(actual),flush=True)

def association(cells):
    """Descriptive binary associations. Outside bars can count as either price event."""
    groups = defaultdict(lambda:np.zeros((4,4),dtype="i8"))
    for r in cells:
        key = (r["source"],r["frame"],int(r["period"]),int(r["lag"]))
        m = np.array([[int(r[f"v{i}p{j}"]) for j in range(4)] for i in range(4)])
        for band in (int(r["band"]),-1):
            groups[(*key,band)] += m
    for (src,f,period,lag,band),m in sorted(groups.items()):
        for v in (1,2):
            for p in (1,2):
                n = int(m.sum())
                a = int(m[v].sum())
                b = int(m[:,[p,3]].sum())
                both = int(m[v,p]+m[v,3])
                yield dict(source=src,frame=f,period=period,lag=lag,band=band,
                           volume=v,price=p,n=n,n_volume=a,n_price=b,both=both,
                           rate=both/a if a else None,base=b/n,
                           phi=cat.phi(n-a-b+both,b-both,a-both,both))


def read_table(dest,name):
    with (dest/name).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def seal(dest):
    manifest = json.loads((dest/"sources.json").read_bytes())
    keys = set(manifest["files"])
    require(keys=={p.name.split(".")[0] for p in dest.glob("*.bars.npy")},"bar_set")
    valid = Counter()
    size = Counter()
    for r in read_table(dest,"coverage.csv"):
        name = "_".join(r[k] for k in KEYS[:3])
        size[name] += int(r["n"])
        valid[name,int(r["period"])] += int(r["n"])-int(r["invalid"])
    for name in keys:
        bars = dest/(name+".bars.npy")
        require(len(load(bars))==size[name] and load(dest/(name+".events.npy")).shape==(size[name],3),
                "length")
    cells = list(read_table(dest,"joint.csv"))
    for r in cells:
        if not int(r["lag"]):
            name = "_".join(r[k] for k in KEYS[:3])
            valid[name,int(r["period"])] -= sum(int(r[f"v{i}p{j}"]) for i in range(4) for j in range(4))
    require(not any(valid.values()),"unbalanced")
    panels = list(read_table(dest,"panels.csv"))
    require({r["source"]+"_"+r["symbol"]+"_M15" for r in panels}==
            {k for k in keys if k.endswith("_M15")},"missing_panel")
    for row in panels:
        key = row["source"]+"_"+row["symbol"]
        a = load(dest/(key+".panel.npy"))
        y = load(dest/(key+".future.npy"))
        require(len(a)==size[key+"_M15"]==int(row["n"])==sum(int(row[k]) for k in
                ("hit","no_signal","incomplete_no_hit")) and y.shape==(len(a),len(cat.HORIZONS)) and
                np.array_equal(a["at"],load(dest/(key+"_M15.bars.npy"))["t"]+900),"panel")
    grid = load(dest/"simulated.npy")
    ids = np.zeros(cat.macro_lab.TOTAL,dtype="i8")
    for j,n in reversed(list(enumerate(cat.macro_lab.AXES.values()))):
        require(np.all(grid[:,j]<n),"grid_level")
        ids = ids*n+grid[:,j]
    require(np.array_equal(ids,np.arange(len(ids))),"grid_identity")
    actual = json.loads((dest/"observed.json").read_bytes())
    require(all(r["issued"]<=r["close_utc"]<r["expires"] for r in actual),"macro_time")
    table(dest/"association.csv",association(cells))
    outputs = {p.name:digest_file(p) for p in sorted(dest.iterdir()) if p.is_file()}
    code = {p.name:digest_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    state = dict(version="joint-1",inputs=manifest["meta"],outputs=outputs,code=code,
                 series=len(keys),bars=sum(size.values()),observations=sum(int(r["n"]) for r in panels),
                 known=sum(r["known"] for r in actual),issued=len({r["record"] for r in actual if r["known"]}),
                 execution=False,dispatch=False,promotable=False)
    cat.write(dest/"manifest.json",state)
    print("sealed",len(outputs),state["bars"],state["observations"],state["known"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    generate(args.root,args.dest,args.workers)
    from . import joint_panel
    joint_panel.build(args.dest,args.workers)
    seal(args.dest)
    cat.verify(args.dest)
