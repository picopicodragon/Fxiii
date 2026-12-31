"""Prepare only checked HistData bid/ask observations. No bar or volume substitution."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import calendar
import io
import json
import zipfile

from . import dynamic_l2 as d, history_volume as hv, mt4_bars as mt
from . import opportunity_replay as op, hypothesis_lab as lab

FIELDS = ("t", "bo", "bh", "bl", "bc", "ao", "ah", "al", "ac", "n")


def minutes(frame, period):
    import numpy as np
    stamp = frame[0].to_numpy()
    if len(stamp)==0 or np.any(stamp[1:]<stamp[:-1]) or np.any(stamp//10**11!=int(period)):
        raise ValueError("timestamp")
    minute = stamp//100000
    j = np.r_[0,np.flatnonzero(minute[1:]!=minute[:-1])+1]
    k = np.r_[j[1:],len(stamp)]-1
    starts = minute[j]
    day,hour,m = starts//10000%100,starts//100%100,starts%100
    y,mo = int(period[:4]),int(period[4:])
    if (day<1).any() or (day>calendar.monthrange(y,mo)[1]).any() or (hour>23).any() or (m>59).any():
        raise ValueError("date")
    base = calendar.timegm((y,mo,1,5,0,0))
    clock = np.array([mt.source_utc(base+i*3600) for i in range(31*24)])
    t = clock[(day-1)*24+hour]+m*60
    bid,ask = frame[1].to_numpy(),frame[2].to_numpy()
    if not ((bid>0)&(bid<=ask)&np.isfinite(ask)).all() or (np.diff(t)<=0).any():
        raise ValueError("quote")
    def bars(x):
        return x[j],np.maximum.reduceat(x,j),np.minimum.reduceat(x,j),x[k]
    return np.rec.fromarrays([t,*bars(bid),*bars(ask),k-j+1],names=FIELDS)


def prepare(item):
    import numpy as np
    import pandas as pd
    out,record = item
    s,p,status,key,count = record
    if status!="checked" or s not in mt.PAIRS:
        raise ValueError("unchecked")
    name = hv.identity([record,mt.VERSION,d.digest_file(Path(__file__))])
    path = out/(name+".npy")
    if not path.exists():
        body = (mt.ROOT/(hv.valid_key(key)+".zip")).read_bytes()
        if sha256(body).hexdigest()!=key:
            raise ValueError("source")
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            member = f"DAT_ASCII_{s}_T_{p}.csv"
            if z.namelist().count(member)!=1 or z.getinfo(member).file_size>1024**3:
                raise ValueError("archive")
            with z.open(member) as f:
                frame = pd.read_csv(f,header=None,usecols=[0,1,2],thousands=" ",
                                    dtype={0:"int64",1:"float64",2:"float64"},engine="c")
        data = minutes(frame,p)
        if len(frame)!=count:
            raise ValueError("count")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,data,allow_pickle=False)
        tmp.replace(path)
    return s,p,name,d.digest_file(path)


def sources(cfg):
    volume = hv.manifest(cfg["volume"],cfg["dataset"])
    months = sorted(m for phase in cfg["months"].values() for m in phase)
    year,month = int(months[0][:4]),int(months[0][4:])
    prior = f"{year-int(month==1)}{month-1 if month>1 else 12:02d}"
    return [r for s in sorted(volume["sources"]) for r in volume["sources"][s]
            if r[2]=="checked" and prior<=r[1]<=months[-1]]


def build(home,parent,workers):
    cfg = home/"episodes"/lab.key(parent)/"plan.json"
    op.verify(cfg,parent)
    rows = sources(json.loads(cfg.read_text(encoding="utf8")))
    out = home/"activity-quotes"
    out.mkdir(exist_ok=True)
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(prepare,((out,r) for r in rows)),1):
            results.append(row)
            if i%40==0 or i==1:
                print("quotes",i,len(rows),flush=True)
    obj = dict(parent=parent,files=results,source=d.digest_file(Path(__file__)))
    raw = d.encode(obj)
    key = sha256(raw).hexdigest()
    path = out/(key+".json")
    if not path.exists():
        path.write_bytes(raw)
    op.verify(path,key)
    return key


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent")
    cli.add_argument("--workers",type=int,default=4,choices=range(1,11))
    args = cli.parse_args()
    print("prepared",build(d.c.HOME,args.parent,args.workers),flush=True)
