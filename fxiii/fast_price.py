"""Explicit offline price-only replay of existing frozen monthly plans."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from . import coverage as c, history_periods as periods, mt4_bars as mt

GRID=dict(c.M1,frames=("aligned","control"))
TOTAL=466560
RECORD=struct.Struct("<6d4I")
VERSION="price-full-2"
READABLE=("price-full-1",VERSION)


def check_contract():
    expected=dict(target=(1.5,3,5),end=(20,30,50),delay=(1,6,12),
        mode=("fixed","risk","adaptive"),stop=(1,2,3),
        policy=c.POLICIES,signal=c.SIGNALS,regime=("all","range","trend"),
        session=(-1,0,1,2),frames=("aligned","control"))
    cap=c.t.cap
    if (list(GRID.items())!=list(expected.items()) or len(c.SIGNALS)!=10 or len(c.POLICIES)!=8
            or c.lab.FEE!=2 or c.t.INITIAL!=1000000 or c.size(GRID)!=TOTAL
            or cap.PAPER!=cap.Contract(100000,.01,1.,.01,.10)
            or cap.LIMITS!=dict(risk=.0025,combined=.005,currency=.75,gross=1.5,margin=.20,
                                daily_loss=.02,drawdown=.08,positions=3)):
        raise ValueError("price_contract_changed")


def orders(at,fs,numbers):
    """Same ranking and tie breaks as coverage.choose. No future path data here."""
    for signal in c.SIGNALS:
        choices=[]
        history={}
        for s in numbers:
            f=fs[s]
            d=f[signal] if signal in ("wick","breakout","acceleration") else c.t.outlook(signal,f,f["learned"])
            if not mt.aligned(f.get("mt4"),d,"control"):
                continue
            choices.append((s,f,d))
            for scope in ("all",f["regime"]):
                for book,seq in f["scores"][d,scope].items():
                    history[s,d,scope,book]=seq
        for frames in GRID["frames"]:
            filtered=choices if frames=="control" else [
                r for r in choices if mt.aligned(r[1]["mt4"],r[2],frames)]
            for regime in GRID["regime"]:
                pool=filtered if regime=="all" else [r for r in filtered if r[1]["regime"]==regime]
                if not pool:
                    continue
                for policy in c.POLICIES:
                    if policy=="pass":
                        continue
                    selected=pool
                    if policy=="aligned":
                        selected=[r for r in pool if r[1]["relative"] is not None and r[1]["relative"]*r[2]>0]
                    if not selected:
                        continue
                    ranked=c.t.rank("strength" if policy=="aligned" else policy,selected,history,at)
                    if not ranked:
                        continue
                    for stop in GRID["stop"]:
                        # Re-sort at the precise scaled stop, including floating point ties.
                        order=ranked
                        if stop==3 and policy in ("strength","aligned","contrarian"):
                            order=sorted(ranked,key=lambda r:(-abs(r[1]["slow"])/(r[1]["stop"]*stop/2),r[0]))
                        codes=bytes(numbers[s]*4+int((d<0)!=book.endswith("fade"))
                                    +2*int(book.startswith("wait")) for s,_,d,book in order)
                        yield (stop,policy,signal,regime,frames),codes


def pack(frames,out):
    check_contract()
    if not frames or len(frames)>750:
        raise ValueError("one_month_required")
    out.write(struct.pack("<IH",0x46584732,len(frames)))
    currencies={}
    keys=("stop","policy","signal","regime","frames")
    sequences={k:bytearray() for k in product(*(GRID[name] for name in keys))}
    previous=-1
    for j,(at,fs,rows) in enumerate(frames):
        if at<=previous:
            raise ValueError("time_order")
        previous=at
        clock=mt.broker_time(at)
        names=sorted(s for s,f in fs.items() if f["fx"])
        numbers={s:i for i,s in enumerate(names)}
        if len(names)>64:
            raise ValueError("universe")
        out.write(struct.pack("<IBB",clock//86400,clock//28800%3,len(names)))
        for s in names:
            f=fs[s]
            a,b=(currencies.setdefault(k,len(currencies)) for k in (s[:3],s[3:]))
            prices=[]
            present=0
            for r in rows.get(s,()):
                minute,rest=divmod(r[0]-at*1000,60000)
                if rest or not present.bit_length()<=minute<60:
                    raise ValueError("minute_order")
                present|=1<<minute
                if minute<=50:
                    prices.extend(r[1:5])
            data=(f["price"],100000*f["price"]*f["fx"],f["stop"],f["slow"],f["atr"])
            if not all(map(math.isfinite,data)) or min(data[:3])<=0 or data[4]<=0:
                raise ValueError("features")
            out.write(struct.pack("<BB5dQ",a,b,*data,present))
            out.write(struct.pack(f"<{len(prices)}d",*prices))
        for k,codes in orders(at,fs,numbers):
            sequences[k].extend(struct.pack("<HB",j,len(codes)))
            sequences[k].extend(codes)
    # Full byte equality includes hour, symbol, priority, side and waiting rule.
    groups=defaultdict(list)
    base={k:v[0] for k,v in GRID.items()}
    for k,seq in sequences.items():
        cfg=dict(base,**dict(zip(keys,k)))
        groups[k[0],bytes(seq)].append(c.index(GRID,cfg))
    out.write(struct.pack("<H",len(groups)))
    for (stop,seq),ids in groups.items():
        n=pos=0
        while pos<len(seq):
            n+=1
            pos+=3+seq[pos+2]
        out.write(struct.pack(f"<BH{len(ids)}IH",stop-1,len(ids),*ids,n))
        out.write(seq)
    return len(groups)


def decode(raw,i):
    if not 0<=i<TOTAL or len(raw)!=TOTAL*RECORD.size:
        raise ValueError("output_size_or_index")
    net,stress,dd,lev,lots,observed,filled,empty,entry,exit_gap=RECORD.unpack_from(raw,i*RECORD.size)
    missing=empty+entry+exit_gap
    status=("missing" if missing else "filled") if filled else (
        "pass" if c.config(GRID,i)["policy"]=="pass" else "no_matching_evidence")
    return dict(modeled_jpy=round(net,2),stress3_jpy=round(stress,2),
        max_drawdown=dd,peak_leverage=lev,lots=round(lots,4),observed_jpy=round(observed,2),
        filled=filled,missing=missing,empty_hour=empty,entry_gap=entry,exit_gap=exit_gap,
        status=status,total_net=None)


def reconcile(raw,i,prior):
    r=decode(raw,i)
    if (r["status"]!=prior["status"]
            or any(r[k]!=prior["counts"].get(k,0) for k in ("filled","missing"))
            or any(abs(r[k]-prior[k])>1e-9 for k in
                   ("modeled_jpy","stress3_jpy","max_drawdown","peak_leverage","lots"))):
        raise ValueError(f"legacy_mismatch_{i}")


def replay(frames,executable,folder):
    source=folder/"prices.bin"
    dest=folder/"results.bin"
    with source.open("xb") as f:
        groups=pack(frames,f)
    subprocess.run([str(executable),str(source),str(dest)],check=True)
    raw=dest.read_bytes()
    if len(raw)!=TOTAL*RECORD.size:
        raise ValueError("incomplete")
    return raw,groups


def verify_plan(label,name,key):
    plan=c.load_plan(name)
    src=plan["source"]
    if (plan["kind"]!="mt4" or src.get("volume") or src["period"]!=label
            or src["dataset"]!=key or plan["execution"] is not False
            or plan["cost"]!=c.lab.FEE or plan["limits"]!=c.t.cap.LIMITS
            or plan["axes"]!=json.loads(json.dumps(list(GRID.items())))):
        raise ValueError("different_experiment")
    mt.guard_window(key,*mt.period_range(label))


def verified(target,name,n,version=VERSION):
    summary=json.loads((target/"summary.json").read_text())
    raw=(target/"results.bin").read_bytes()
    if (version not in READABLE or summary["version"]!=version or summary["plan"]!=name or summary["checked"]!=n
            or summary["logical"]!=TOTAL or summary["execution"] is not False
            or len(raw)!=TOTAL*RECORD.size or sha256(raw).hexdigest()!=summary["sha256"]):
        raise ValueError("checksum")
    return summary


def month(job):
    label,name,key,prior_ids,exe,folder=job
    verify_plan(label,name,key)
    target=folder/label
    if target.exists():
        verified(target,name,len(prior_ids))
        return label,"reused"
    if (folder/"pause").exists() or shutil.disk_usage(folder).free<125*1024**3:
        return label,"paused"
    c.inputs.cache_clear()
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp=Path(tmp)
        frames=c.inputs(name)[0]
        raw,groups=replay(frames,exe,tmp)
        # Frozen v1 ledgers used positional fills. Recompute references on the
        # same frozen input with the timestamp-based Python implementation.
        cache={}
        for i in sorted(prior_ids):
            reconcile(raw,i,c.evaluate_m1(frames,c.config(GRID,i),cache))
        refs=prior_ids
        summary=dict(version=VERSION,plan=name,logical=TOTAL,unique_schedules=groups,
                     checked=len(refs),sha256=sha256(raw).hexdigest(),execution=False)
        publish=tmp/"verified"
        publish.mkdir()
        (tmp/"results.bin").rename(publish/"results.bin")
        (publish/"summary.json").write_text(json.dumps(summary),encoding="ascii")
        publish.rename(target)
    return label,"verified"


def run(snapshot,executable,workers):
    """Compute only. No discovery or repeated evaluation of saved months."""
    check_contract()
    frozen=snapshot.read_bytes()
    snap=json.loads(frozen)
    from . import batches
    ids=set(batches.page(GRID,3,1))
    if set(snap["ids"])!=ids or list(snap["plans"])!=periods.range_of("201001","201512"):
        raise ValueError("phase_one_required")
    for label,name in snap["plans"].items():
        verify_plan(label,name,snap["key"])
    code=sha256()
    for module in (c,c.lab,c.t,c.t.cap,mt,batches):
        code.update(Path(module.__file__).read_bytes())
    identity=sha256(frozen+executable.read_bytes()+Path(__file__).read_bytes()+code.digest()).hexdigest()
    folder=snapshot.parent/("full-"+identity)
    folder.mkdir(exist_ok=True)
    jobs=[(p,n,snap["key"],ids,executable,folder) for p,n in snap["plans"].items()]
    completed=0
    print(folder,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(month,job) for job in jobs]
        try:
            for future in as_completed(tasks):
                label,status=future.result()
                completed+=status!="paused"
                print(label,status,completed,len(jobs),round(completed*100/len(jobs),2),flush=True)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    if completed==len(jobs):
        from . import price_report
        price_report.write(folder,snap)
        manifest=dict(version=VERSION,snapshot=snap,axes=list(GRID.items()),
                      checksums={label:verified(folder/label,name,len(ids))["sha256"]
                                 for label,name in snap["plans"].items()})
        dest=folder/"complete.json"
        data=c.core.encode(manifest)
        if dest.exists():
            if dest.read_text(encoding="utf-8")!=data:
                raise ValueError("changed_manifest")
        else:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                path=Path(tmp)/"complete.json"
                path.write_text(data,encoding="utf-8")
                path.rename(dest)
        return folder
    return None


def main():
    from . import search_audit, repetitions
    cli=argparse.ArgumentParser()
    cli.add_argument("executable",type=Path)
    cli.add_argument("--workers",type=int,choices=range(1,5),default=2)
    cli.add_argument("--priors",type=Path)
    cli.add_argument("--runs",type=int)
    cli.add_argument("--seed",type=int,default=509)
    args=cli.parse_args()
    runs=repetitions.choose_runs(args.runs)
    priors=search_audit.prior_ids(args.priors,GRID) if runs else []
    folder=run(mt.ROOT/"phase1-2010-15"/"frozen.json",args.executable.resolve(strict=True),args.workers)
    if folder is not None and runs:
        print(search_audit.saved_price(folder,runs,seed=args.seed,priors=priors))


if __name__=="__main__":
    main()
