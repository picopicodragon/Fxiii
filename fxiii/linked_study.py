"""Sealed, local-only linked-frame extension of an archived dynamic-4 experiment."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import gzip
from hashlib import sha256
from heapq import merge
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import allocation, codex_research as book, dynamic_l2 as d, history_volume as hv
from . import linked_market as market, linked_policy as policy, opportunity_replay as op
from . import mt4_bars as mt, hypothesis_lab as lab

VERSION = "linked-1"
PHASES = ("training", "tuning", "validation")


def proposal_names():
    return [tf + "/" + rule for tf in market.CENTERS for rule in market.FAMILIES]


def locked(home, source, batch, note):
    lab.key(source)
    proposals = lab.event(home, lab.key(batch), "batch")
    if proposals["source"] != source or len(proposals["items"]) != len(proposal_names()):
        raise ValueError("lineage")
    for name, item in zip(proposal_names(), proposals["items"]):
        if not item["design"]["claim"].startswith(name + " "):
            raise ValueError("proposal_order")
    folder = home/"dynamic"/source
    report = book.dynamic_review(folder/"result")
    plan = book.read(folder/"plan.json")
    summary = report["summary"]
    if (summary["version"] != "dynamic-4" or set(summary["scan"]) != set(PHASES)
            or plan["limits"] != allocation.LIMITS or plan["max_gap_minutes"] != mt.SHORT_GAP_MINUTES
            or {(x["delay"],x["stop"],x["target"]) for _,x in plan["candidates"]} != {(1,1,1.5)}
            or op.BASE not in plan["exits"]):
        raise ValueError("different_base")
    if lab.digest(lab.brief_packet(plan, report)) != proposals["fingerprint"]:
        raise ValueError("changed_evidence")
    if not any(n["id"] == note and n["kind"] == "hypothesis" and
               n["parent"] == summary["hypothesis"] for n in book.notebook(home/"codex")):
        raise ValueError("hypothesis")
    inputs = [d.c.load_plan(x)["source"] for x in plan["spec"]["plans"].values()]
    price, ticks = inputs[0]["dataset"], inputs[0]["volume"]
    if any((v["dataset"], v.get("volume"), v.get("volume_scope", "exact")) !=
           (price, ticks, "exact") for v in inputs):
        raise ValueError("paired_history")
    mt.manifest(price)
    hv.manifest(ticks, price)
    code = sha256(Path(__file__).read_bytes() + b"".join(Path(m.__file__).read_bytes() for m in
                  (market, policy, policy.decision_research, allocation, op, market.continuous, mt, hv)))
    months = {k: summary["scan"][k]["months"] for k in PHASES}
    flat = [m for phase in PHASES for m in months[phase]]
    if any(mt.period_range(a)[1] != mt.period_range(b)[0] for a,b in zip(flat,flat[1:])):
        raise ValueError("nonconsecutive")
    meta = plan["spec"]["meta"]
    return dict(version=VERSION, code=code.hexdigest(), note=note, source=source, batch=batch,
                summary=report["sha256"], months=months, dataset=price, volume=ticks,
                fee=plan["fee"]+meta["slippage_bp"], switch=meta["switch_bp"],
                initial=plan["initial"], embargo=meta["embargo"], hypotheses=proposal_names(),
                horizons=market.HORIZONS, execution=False, dispatch=False, independent=False)


def seal(home, source, batch, note):
    raw = d.encode(locked(home, source, batch, note))
    key = sha256(raw).hexdigest()
    root = home/"linked"/key
    root.mkdir(parents=True, exist_ok=True)
    dest = root/"plan.json"
    if not dest.exists():
        with dest.open("xb") as stream:
            stream.write(raw)
    op.verify(dest, key)
    return key


def write(stream, item):
    stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")).encode()+b"\n")


def split(source, root, phase, fee):
    """Only the archived decision clock, observed inputs and actual paper fills are shared."""
    folder = root/phase
    folder.mkdir()
    streams = {}
    with ExitStack() as stack:
        for r in op.records(source/phase/"ledger.gz"):
            if "censored" in r or not r["valid"]:
                continue
            at = r["at"]
            fills = {}
            for e in r["events"]:
                if e["arm"] == op.BASE and e.get("status") == "entry":
                    if e["fee"] != fee or not at <= e["at"] < at+3600:
                        raise ValueError("changed_fill")
                    fill = (e["at"], e["price"], e["entry_delay"])
                    if fills.setdefault(e["symbol"], fill) != fill:
                        raise ValueError("directional_fill")
            for sym, f in r["fs"].items():
                if sym not in mt.PAIRS:
                    raise ValueError("symbol")
                if sym not in streams:
                    streams[sym] = stack.enter_context(gzip.open(folder/(sym+".gz"),"wb",compresslevel=1))
                write(streams[sym], (at, f["price"], f.get("fx"), f["atr"],
                                     f.get("window_gaps",0), fills.get(sym)))
    return phase, sorted(streams)


def post(audit, tape, index, result, side, atr, fee, frames, linked):
    """Distinct M1 control decisions only. Report survival and coverage at each horizon."""
    elapsed = (result.end-tape.times[index])//60
    if elapsed > 15:
        return
    prefix = result.reason + ("/1-5" if elapsed <= 5 else "/6-15")
    groups = [prefix]
    if result.reason == "stop":
        groups.append("stop/all")
        groups.append("stop/linked" if linked else "stop/outside")
        for i, name in enumerate(market.CENTERS, 1):
            lo, mid, hi = (frames[f] for f in market.FRAMES[i-1:i+2])
            if lo and mid and hi and None not in (lo.v, mid.v, hi.v):
                mode = {(1,1):"rise", (1,-1):"peak", (-1,1):"bottom", (-1,-1):"fall"}
                phase = mode.get((mid.prev_v,mid.v), "flat")
                groups.append(f"stop/{name}/{phase}/{mid.p*side}/{lo.p*side}/{hi.p*side}")
    for k in groups:
        audit[k]["base"] += 1
    for h, y, best, worst, hits in tape.follow(index,result,side,atr,fee):
        for k in groups if h in (15,60) else groups[:3]:
            z = audit[k+"/"+str(h)]
            z.update(n=1, net=y, delta=y-result.bp, wins=int(y>0),
                     back=int(hits[0] is not None), minutes=hits[0] or 0,
                     paid=int(hits[1] is not None), target=int(hits[2] is not None),
                     best=best, worst=worst)


def paths(tape, history, at, info, fee, validate, audit):
    mark, fx, atr, gaps, fill = info
    frames = {name: history.frame(name,at) for name in market.FRAMES}
    features = market.offers(frames,atr)
    row = dict(at=at, inputs=(mark,fx,atr,features), frames=frames, fill=fill, outcomes={})
    if not fill:
        return row
    opened, price, delay = fill
    index = bisect_left(tape.times, opened)
    if (index == len(tape.times) or tape.times[index] != opened or
            tape.rows[index][1] != price or not at <= opened < at+3600):
        raise ValueError("price_alignment")
    cache = {}

    def run(side, width, center=None):
        key = (side, width, center)
        if key not in cache:
            context = None
            if center:
                lower = market.FRAMES[market.FRAMES.index(center)-1]
                def context(end):
                    return history.frame(lower,end), history.frame(center,end)
            outcome = tape.replay(index,side,width,fee,context)
            if gaps or delay:
                outcome = outcome._replace(gap=outcome.gap+gaps+delay)
            cache[key] = outcome
        return cache[key]

    for side in (-1,1):
        base = run(side,atr)
        row["outcomes"][str(side)] = base
        if validate and base.end:
            linked = any(f[1] == side and not f[0].endswith(("/price","/solo")) for f in features)
            post(audit,tape,index,base,side,atr,fee,frames,linked)
    for key,side,scaled in policy.cells(features):
        arm = key.split(":")[1]
        width = scaled or atr*(2 if arm == "double" else 1)
        row["outcomes"][key] = run(side,width,key.split("/")[0] if arm=="flow" else None)
    return row


def replay_symbol(root, phase, symbol, cfg):
    folder = root/phase
    volume = hv.manifest(cfg["volume"],cfg["dataset"])
    months = cfg["months"][phase]
    finish = mt.period_range(months[-1])[1]
    cutoff = mt.utc_time(finish)-(0 if phase=="validation" else cfg["embargo"]*3600)
    audit = defaultdict(Counter)
    dest = folder/(symbol+".paths.gz")
    count = 0
    with mt.reader(cfg["dataset"],symbol) as db, gzip.open(dest,"wb",compresslevel=1) as out:
        hv.attach(db,volume,symbol)
        anchors = iter(op.records(folder/(symbol+".gz")))
        current = next(anchors,None)
        for month in months:
            start,stop = mt.period_range(month)
            if current is None or mt.broker_time(current[0]) >= stop:
                continue
            # Extend the read buffer for any path still alive. Never impose a holding deadline.
            limit = min(finish,stop+9*mt.DAY)
            while True:
                history = market.History(db,start,limit)
                bars = [(closed-60,o,h,l,c) for closed,o,h,l,c in db.execute(
                    "SELECT closed,o,h,l,c FROM M1 WHERE t>=? AND t<? AND closed<=? ORDER BY t",
                    (start,limit,cutoff))]
                tape = market.Tape(bars)
                while current and mt.broker_time(current[0]) < stop:
                    at,*info = current
                    if mt.broker_time(at)<start or at>=cutoff:
                        raise ValueError("split_clock")
                    pending = defaultdict(Counter)
                    row = paths(tape,history,at,info,cfg["fee"],phase=="validation",pending)
                    if limit<finish and any(o.reason=="boundary" for o in row["outcomes"].values()):
                        break
                    for k,v in pending.items():
                        audit[k].update(v)
                    write(out,row)
                    count += 1
                    current = next(anchors,None)
                history.read.cache_clear()
                del history.read, tape, bars, history
                if not current or mt.broker_time(current[0])>=stop:
                    break
                limit = min(finish,limit+30*mt.DAY)
        if current:
            raise ValueError("outside_split")
    with gzip.open(folder/(symbol+".audit.gz"),"wb",compresslevel=1) as out:
        write(out,audit)
    return phase,symbol,count

def score(root, phase, symbols, cfg, model):
    folder = root/phase
    end = mt.utc_time(mt.period_range(cfg["months"][phase][-1])[1])
    stats = defaultdict(lambda: policy.Results(cfg["fee"]))
    paired = defaultdict(Counter)
    availability = Counter()
    paired_stops = defaultdict(Counter)
    audit = defaultdict(Counter)
    years = defaultdict(Counter)
    for sym in symbols:
        for k,v in next(op.records(folder/(sym+".audit.gz"))).items():
            audit[k].update(v)
    with gzip.open(folder/"post.gz","wb",compresslevel=2) as out:
        write(out,audit)

    def records(sym):
        for r in op.records(folder/(sym+".paths.gz")):
            yield r["at"],sym,r

    def hours():
        stream = merge(*(records(sym) for sym in symbols), key=lambda x:x[0])
        for at,group in groupby(stream,key=lambda x:x[0]):
            day = mt.broker_time(at)//mt.DAY
            year = mt.datetime.fromtimestamp(day*mt.DAY,mt.timezone.utc).year
            rows = {}
            for _,sym,r in group:
                if sym in rows:
                    raise ValueError("duplicate_observation")
                rows[sym] = r
                availability["observations"] += 1
                for name,f in r["frames"].items():
                    if f and f[1] is not None:
                        availability[name] += 1
                opened = r["fill"][0] if r["fill"] else None
                paths = r["outcomes"]
                for side in ("1","-1"):
                    stats["anchor"].add(day,sym,paths.get(side),opened)
                for name,side,_,_ in r["inputs"][3]:
                    control = paths.get(str(side))
                    for arm in ("base",) if name.endswith(("/solo","/price")) else market.ARMS:
                        key = name+":"+arm
                        path = paths.get(key)
                        stats[key].add(day,sym,path,opened)
                        if path and path[1] is not None:
                            years[key+"/"+str(year)].update(n=1,net=path[1])
                        if arm != "base":
                            policy.difference(paired[key],path[1] if path else None,
                                              control[1] if control else None)
                            if control and control[2]=="stop" and control[0]-opened<=900:
                                policy.difference(paired_stops[key],path[1],control[1])
            yield at,rows

    decision = None
    if model is None:
        for _ in hours():
            pass
    else:
        with gzip.open(folder/"decisions.gz","wb",compresslevel=2) as out:
            decision = policy.evaluate(hours(),model,cfg,end,lambda x:write(out,x))
    return dict(cells={k:v.report() for k,v in stats.items()}, paired=paired,
                early_stop=paired_stops, years=years, inputs=availability, decision=decision)


def run(home, key, workers):
    if type(workers) is not int or not 1 <= workers <= 10:
        raise ValueError("workers")
    root = home/"linked"/lab.key(key)
    op.verify(root/"plan.json",key)
    cfg = book.read(root/"plan.json")
    if d.encode(locked(home,cfg["source"],cfg["batch"],cfg["note"])) != d.encode(cfg):
        raise ValueError("changed_inputs")
    dest = root/"result"
    if dest.exists():
        raise FileExistsError(dest)
    source = home/"dynamic"/cfg["source"]
    archive = book.read(source/"result/summary.json")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        inputs = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(split,source,stage,p,cfg["fee"]) for p in PHASES]
            for job in as_completed(jobs):
                p,symbols = job.result()
                inputs[p] = symbols
                print("archive",p,len(inputs),3,flush=True)
            jobs = [pool.submit(replay_symbol,stage,p,s,cfg) for p in reversed(PHASES) for s in inputs[p]]
            for i,job in enumerate(as_completed(jobs),1):
                p,s,n = job.result()
                if n != archive["scan"][p]["symbol_hours"][s]:
                    raise ValueError("input_balance")
                print("replay",p,i,len(jobs),flush=True)
        data = {}
        model = None
        for p in PHASES:
            data[p] = score(stage,p,inputs[p],cfg,model)
            if p=="training":
                model = {k:v["estimate"] for k,v in data[p]["cells"].items() if v["estimate"]}
                (stage/"model.json").write_bytes(d.encode(model))
            print("score",p,len(data),len(PHASES),flush=True)
        anchor = data["validation"]["cells"]["anchor"]
        original = archive["phases"]["validation"]["by_exit"][op.BASE]
        if (anchor["n"] != original["closed"] or anchor["wins"] != original["wins"]
                or abs(anchor["net"]-original["net_bp"]) > 1e-4):
            raise ValueError("anchor_mismatch")
        files = {x.relative_to(stage).as_posix():d.digest_file(x)
                 for x in sorted(stage.rglob("*")) if x.is_file()}
        (stage/"summary.json").write_bytes(d.encode(dict(plan=key,files=files,phases=data,
            execution=False,dispatch=False,independent=False)))
        stage.rename(dest)
    return dest


def review(home,key):
    folder = home/"linked"/lab.key(key)
    op.verify(folder/"plan.json",key)
    cfg = book.read(folder/"plan.json")
    result = folder/"result"
    data = book.read(result/"summary.json")
    if (data["plan"]!=key or set(data["phases"])!=set(PHASES) or
            any(x[k] is not False for x in (data,cfg) for k in ("execution","dispatch","independent"))):
        raise ValueError("invalid_report")
    paths = {x.relative_to(result).as_posix():x for x in result.rglob("*")
             if x.is_file() and x!=result/"summary.json"}
    if set(paths)!=set(data["files"]) or "model.json" not in paths:
        raise ValueError("incomplete_report")
    for name,path in paths.items():
        op.verify(path,data["files"][name])
    return data


def main():
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal",nargs=3,metavar=("SOURCE","BATCH","NOTE"))
    group.add_argument("--run")
    group.add_argument("--review")
    cli.add_argument("--workers",type=int,default=3)
    args = cli.parse_args()
    if args.seal:
        print(seal(d.c.HOME,*args.seal))
    elif args.run:
        print(run(d.c.HOME,args.run,args.workers))
    else:
        print(review(d.c.HOME,args.review)["phases"]["validation"]["decision"]["decisions"])


if __name__ == "__main__":
    main()
