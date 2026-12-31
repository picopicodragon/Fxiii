"""One sealed, offline follow-up to event-1. No order adapter or network."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict
import gzip
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import episode_market as market, episode_policy as policy, episode_replay as replay
from . import event_study, event_policy, mt4_bars as mt, linked_study as prev
from . import dynamic_l2 as d, hypothesis_lab as lab, opportunity_replay as op, codex_research as book
from . import allocation, history_volume as hv, episode_review as research

VERSION = "episode-1"
SHARDS = 12


def plan(home,parent,note,rounds):
    source = home/"event"/lab.key(parent)
    op.verify(source/"plan.json",parent)
    cfg = book.read(source/"plan.json")
    notes = {n["id"]:n for n in book.notebook(home/"codex")}
    evidence = notes[lab.key(note)]
    dates = evidence["fields"]
    if (cfg["version"]!=event_study.VERSION or any(cfg[k] is not False for k in lab.SAFE)
            or evidence["kind"]!="hypothesis" or parent not in dates["reason"]):
        raise ValueError("lineage")
    months = cfg["months"]
    for phase in ("training","validation"):
        datespan = [mt.period_range(months[phase][0])[0], mt.period_range(months[phase][-1])[1]]
        labels = [mt.datetime.fromtimestamp(t,mt.timezone.utc).date().isoformat() for t in datespan]
        if dates["train" if phase=="training" else phase]!="/".join(labels):
            raise ValueError("research calendar")
    flat = [m for p in prev.PHASES for m in months[p]]
    if any(mt.period_range(a)[1]!=mt.period_range(b)[0] for a,b in zip(flat,flat[1:])):
        raise ValueError("calendar")
    mt.manifest(cfg["dataset"])
    hv.manifest(cfg["volume"],cfg["dataset"])
    src = {p.name:d.digest_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    copy = {k:cfg[k] for k in ("dataset","volume","months","symbols","fee","switch","embargo","initial")}
    return dict(**copy,version=VERSION,parent=parent,note=note,code=src,rounds=rounds,
                rules=[asdict(r) for r in policy.designs(rounds)],primary="full",
                questions=policy.QUESTIONS,limits=allocation.LIMITS,**lab.SAFE)


def episodes(panels,counts,fee):
    anchor = bucket = meta = None
    steps = []
    for at,rows in panels:
        views = {s:market.View(*v) for s,(_,v,_) in rows.items() if v}
        counts.update(slots=1,observations=len(views))
        server = mt.broker_time(at)
        now = mt.bucket(server,mt.SECONDS["H4"])
        terminal = False
        if now!=bucket and len(views)>=3:
            bucket = now
            chosen = policy.theme(views,anchor)
            if anchor:
                terminal = chosen!=anchor
            elif chosen:
                anchor = chosen
                meta = dict(start=at,anchor=anchor,week=mt.bucket(server,7*mt.DAY),
                            year=str(mt.datetime.fromtimestamp(server,mt.timezone.utc).year))
        if not anchor:
            counts["no_theme"] += 1
            continue
        options = policy.routes(views,anchor)
        if not steps:
            # Classify at inception without subsequent returns or rule choices.
            lead = max(options,key=lambda r:r.side*r.view.breadth+r.peer)
            meta["regime"] = policy.outlook(lead,fee).regime
        counts.update(routes=len(options),empty=int(not options),
                      no_signal=sum(not any(p[2] for p in r.view.probes) for r in options))
        paths = {s:bars for s,(_,_,bars) in rows.items() if anchor[0] in (s[:3],s[3:])}
        # Keep observation payloads including losing, rejected and no-signal probes.
        projected = [(r.symbol,r.side,r.fx,r.peer,rows[r.symbol][1]) for r in options]
        steps.append((at,terminal,projected,paths))
        if terminal:
            yield meta,steps
            anchor,steps = None,[]
    if steps:
        yield meta,steps


def split(stage,inputs,cfg,phase):
    counts = Counter()
    streams = event_policy.panels(inputs/phase,cfg["symbols"][phase])
    with ExitStack() as stack:
        files = [stack.enter_context(gzip.open(stage/phase/f"{i}.paths.gz","wb",1))
                 for i in range(SHARDS)]
        for i,(meta,steps) in enumerate(episodes(streams,counts,cfg["fee"])):
            counts["episodes"] += 1
            prev.write(files[i%SHARDS],(meta,steps))
    if not counts["episodes"]:
        raise ValueError("no currency episodes")
    return phase,counts


def diagnosis(steps,result):
    """Ex-post evidence only, isolated from both model and decisions."""
    moves = []
    for t,s,why,gain,peak,trough,minutes,style,source,price,side,width in result["exits"]:
        bars = (b for at,_,_,paths in steps if at+market.STEP>t for b in paths.get(s,()) if b[0]>=t)
        first = next(bars,None)
        if not first or first[5]<0:
            continue
        high,low = first[2:4]
        last = first
        for bar in bars:
            if bar[5]<0:
                break
            high,low,last = max(high,bar[2]),min(low,bar[3]),bar
        best = side*((high if side>0 else low)-price)/width
        end = side*(last[4]-price)/width
        moves.append((t,s,why,gain,first[1],high,low,last[4],last[0]+60,best,end,source))
    return moves


def opportunity(steps):
    """Retrospective upper bound. Never a feature, selection rule or achievable return."""
    high = {}
    for _,_,menus,paths in steps:
        for e in menus[0]:
            r = e.route
            if r.symbol not in high:
                high[r.symbol] = [r.side,r.view.mark,r.view.width,0.]
        for s,bars in paths.items():
            if s not in high:
                continue
            side,price,width,best = high[s]
            for bar in bars:
                if bar[5]<0:
                    high[s][3] = None
                    break
                if best is not None:
                    best = max(best,side*(bar[2 if side>0 else 3]-price)/width)
                    high[s][3] = best
    return max((x[3] for x in high.values() if x[3] is not None),default=None)


def score(folder,shard,cfg,model):
    rules = [policy.Rule(**r) for r in cfg["rules"]]
    with gzip.open(folder/f"{shard}.books.gz","wb",1) as report:
        for meta,record in op.records(folder/f"{shard}.paths.gz"):
            steps = replay.decode(record,cfg)
            books = {r.name:replay.play(steps,r,model,cfg,r.name=="full") for r in rules}
            books["full"]["after"] = diagnosis(steps,books["full"])
            meta["excursion"] = opportunity(steps)
            prev.write(report,(meta,books))
    return shard


def collect(folder):
    data = []
    for k in range(SHARDS):
        for meta,books in op.records(folder/f"{k}.books.gz"):
            for b in books.values():
                b.pop("actions",None)
                if b is not books["full"]:
                    b["exits"] = [t[:4] for t in b["exits"]]
            data.append((meta,books))
    return sorted(data,key=lambda item:item[0]["start"])


def run(home,parent,note,rounds,workers):
    if not 1<=workers<=10:
        raise ValueError("workers")
    cfg = plan(home,parent,note,rounds)
    raw = d.encode(cfg)
    key = sha256(raw).hexdigest()
    root = home/"episodes"/key
    root.mkdir(parents=True,exist_ok=True)
    if not (root/"plan.json").exists():
        with (root/"plan.json").open("xb") as seal:
            seal.write(raw)
    op.verify(root/"plan.json",key)
    if (root/"result").exists():
        raise FileExistsError(key)
    print("sealed",key,flush=True)
    phases = {p:dict(sensors={}) for p in prev.PHASES}
    names = [r["name"] for r in cfg["rules"]]
    with TemporaryDirectory(dir=root) as tmp, ProcessPoolExecutor(max_workers=workers) as pool:
        work,stage = Path(tmp)/"local",Path(tmp)/"stage"
        for phase in phases:
            (work/phase).mkdir(parents=True)
            (stage/phase).mkdir(parents=True)
        jobs = [pool.submit(market.prepare,work/p,cfg,p,s)
                for p in reversed(prev.PHASES) for s in cfg["symbols"][p]]
        for i,f in enumerate(as_completed(jobs),1):
            p,s,stats = f.result()
            phases[p]["sensors"][s] = stats
            print("sensors",i,len(jobs),p,s,flush=True)
        jobs = [pool.submit(split,stage,work,cfg,p) for p in phases]
        for f in as_completed(jobs):
            p,stats = f.result()
            phases[p]["counts"] = stats
            print("episodes",p,stats["episodes"],flush=True)
        model = {}
        for phase in phases:
            jobs = [pool.submit(score,stage/phase,k,cfg,model) for k in range(SHARDS)]
            for i,f in enumerate(as_completed(jobs),1):
                print("replay",phase,i,SHARDS,f.result(),flush=True)
            data = collect(stage/phase)
            if len(data)!=phases[phase]["counts"]["episodes"]:
                raise ValueError("episode balance")
            if phase=="training":
                model = replay.fit(data)
            if phase=="tuning":
                tuning = data
            if phase=="validation":
                research_result = research.compare(tuning,data,names)
                research_result["diagnosis"] = research.autopsy(data)
            phases[phase]["books"] = replay.summarize(data,names)
            del data
        files = {f.relative_to(stage).as_posix():d.digest_file(f)
                 for f in sorted(stage.rglob("*.gz"))}
        summary = dict(plan=key,files=files,phases=phases,model=model,research=research_result,**lab.SAFE)
        (stage/"summary.json").write_bytes(d.encode(summary))
        stage.rename(root/"result")
    return key


def review(home,key):
    root = home/"episodes"/lab.key(key)
    op.verify(root/"plan.json",key)
    cfg = book.read(root/"plan.json")
    folder = root/"result"
    data = book.read(folder/"summary.json")
    files = {f"{p}/{k}.{kind}.gz" for p in prev.PHASES for k in range(SHARDS)
             for kind in ("books","paths")}
    if (cfg["version"]!=VERSION or data["plan"]!=key or files!=set(data["files"])
            or set(data["phases"])!=set(prev.PHASES)
            or any(obj[k] is not False for obj in (cfg,data) for k in lab.SAFE)):
        raise ValueError("manifest")
    for name in files:
        op.verify(folder/name,data["files"][name])
    for p,obj in data["phases"].items():
        names = [r["name"] for r in cfg["rules"]]
        rows = collect(folder/p)
        if p=="tuning":
            tuning = rows
        if p=="validation":
            validation = rows
        if replay.summarize(rows,names)!=obj["books"]:
            raise ValueError("totals")
    check = research.compare(tuning,validation,names)
    check["diagnosis"] = research.autopsy(validation)
    if check!=data["research"]:
        raise ValueError("comparison")
    return data


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent")
    cli.add_argument("note")
    cli.add_argument("--rounds",type=int,default=36)
    cli.add_argument("--workers",type=int,default=4)
    a = cli.parse_args()
    ident = run(d.c.HOME,a.parent,a.note,a.rounds,a.workers)
    review(d.c.HOME,ident)
    print("verified",ident,flush=True)
