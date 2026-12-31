"""One offline event-clock study of an archived swing generation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import event_clock, event_rules, event_paths, event_replay, event_policy
from . import swing_study as swing, linked_study as prev, dynamic_l2 as d
from . import hypothesis_lab as lab, codex_research as book, opportunity_replay as op

VERSION = "event-1"
PRIORITIES = ("日足過熱","H4利益","二度目","初回","保有継続","見送り","相関","出来高","欠測","H4尺度")


def bindings(proposals, parents):
    items = proposals["items"]
    if len(items)!=70 or len(parents)!=65:
        raise ValueError("count")
    keys = prev.proposal_names()
    for i,item in enumerate(items):
        p = item["design"]
        if not p["claim"].startswith(f"{i+1:02d}　"):
            raise ValueError("order")
        if not set(p["parents"]) <= {x["id"] for x in parents}:
            raise ValueError("parent")
        if i<10:
            if PRIORITIES[i] not in p["claim"]:
                raise ValueError("priority")
        elif keys[i-10]+" " not in p["claim"] or p["parents"] != [parents[i-5]["id"]]:
            raise ValueError("family")
    return [x["id"] for x in items]


def plan(home,parent,batch):
    data = swing.review(home,parent)
    root = home/"swing"/lab.key(parent)
    cfg = book.read(root/"plan.json")
    proposals = lab.event(home,lab.key(batch),"batch")
    prior = lab.event(home,cfg["batch"],"batch")
    if (cfg["version"]!=swing.VERSION or proposals["source"]!=prior["source"]
            or max(cfg["months"]["validation"])>=proposals["reserve_from"]):
        raise ValueError("lineage")
    ids = bindings(proposals,prior["items"])
    inputs = {k:cfg[k] for k in ("dataset","volume","months","embargo","fee","switch","initial","arms")}
    code = sha256(Path(__file__).read_bytes())
    for module in (event_clock,event_rules,event_paths,event_policy,event_replay,
                   prev.market,prev.policy,prev.allocation,prev.mt,prev.hv,prev.market.continuous,
                   event_paths.sm,event_paths.market_feed):
        code.update(Path(module.__file__).read_bytes())
    symbols = {p:sorted(f.name.split(".")[0] for f in (root/"result"/p).glob("*.events.gz"))
               for p in prev.PHASES}
    return dict(**inputs,version=VERSION,code=code.hexdigest(),parent=parent,batch=batch,
                symbols=symbols,ids=ids,summary=d.digest_file(root/"result/summary.json"),
                early=data["phases"]["validation"]["stats"]["early"]["n"],
                clocks=event_clock.CLOCKS,methods=event_policy.METHODS,primary="event/strict",**lab.SAFE)


def aggregate(folder,symbols):
    values = defaultdict(Counter)
    weeks = defaultdict(Counter)
    currencies = defaultdict(Counter)
    for s in sorted(symbols):
        stats,w = next(op.records(folder/(s+".stats.gz")))
        for k,z in stats.items():
            values[k].update(z)
            if z.get("n") and "net" in z:
                for currency in (s[:3],s[3:]):
                    currencies[k][currency] += z["net"]
        for k,series in w.items():
            weeks[k].update(series)
    for k,totals in weeks.items():
        z = values[k]
        z.update(weeks=len(totals),ex_best=z["net"]-max(totals.values()),
                 ex_currency=z["net"]-max(currencies[k].values()))
    return values


def run(home,parent,batch,workers):
    if not 1<=workers<=10:
        raise ValueError("workers")
    cfg = plan(home,parent,batch)
    raw = d.encode(cfg)
    key = sha256(raw).hexdigest()
    source = home/"swing"/parent/"result"
    root = home/"event"/key
    root.mkdir(parents=True,exist_ok=True)
    if not (root/"plan.json").exists():
        with (root/"plan.json").open("xb") as f:
            f.write(raw)
    op.verify(root/"plan.json",key)
    dest = root/"result"
    if dest.exists():
        raise FileExistsError(dest)
    print("sealed",key,flush=True)
    pairs = cfg["symbols"]
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        for phase in prev.PHASES:
            (stage/phase).mkdir()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(event_replay.replay,source,stage,p,s,cfg)
                    for p in reversed(prev.PHASES) for s in pairs[p]]
            for i,f in enumerate(as_completed(jobs),1):
                print("paths",i,len(jobs),*f.result(),flush=True)
        data = {p:dict(stats=aggregate(stage/p,pairs[p])) for p in prev.PHASES}
        if data["validation"]["stats"]["recovery"]["origins"]!=cfg["early"]:
            raise ValueError("stop_balance")
        model = event_policy.fit(stage/"training",pairs["training"])
        (stage/"model.json").write_bytes(d.encode(model))
        print("trained",len(model),flush=True)
        with ProcessPoolExecutor(max_workers=min(2,workers)) as pool:
            jobs = {pool.submit(event_policy.score,stage/p,pairs[p],cfg,p,model):p
                    for p in ("tuning","validation")}
            for f in as_completed(jobs):
                p = jobs[f]
                data[p]["decisions"] = f.result()
                print("score",p,flush=True)
        files = {f.relative_to(stage).as_posix():d.digest_file(f)
                 for f in sorted(stage.rglob("*")) if f.is_file()}
        (stage/"summary.json").write_bytes(d.encode(dict(plan=key,files=files,phases=data,**lab.SAFE)))
        stage.rename(dest)
    return key


def review(home,key):
    root = home/"event"/lab.key(key)
    op.verify(root/"plan.json",key)
    cfg = book.read(root/"plan.json")
    folder = root/"result"
    data = book.read(folder/"summary.json")
    if (data["plan"]!=key or set(data["phases"])!=set(prev.PHASES)
            or any(obj[k] is not False for obj in (cfg,data) for k in lab.SAFE)):
        raise ValueError("unsafe")
    paths = {p.relative_to(folder).as_posix():p for p in folder.rglob("*") if p.is_file()}
    if set(data["files"])!=set(paths)-{"summary.json"} or "model.json" not in paths:
        raise ValueError("manifest")
    for name,digest in data["files"].items():
        op.verify(paths[name],digest)
    return data


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent")
    cli.add_argument("batch")
    cli.add_argument("--workers",type=int,default=3)
    args = cli.parse_args()
    key = run(d.c.HOME,args.parent,args.batch,args.workers)
    review(d.c.HOME,key)
    print("verified",key,flush=True)
