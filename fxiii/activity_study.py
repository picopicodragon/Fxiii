"""Sealed activity study, one generation. No live services or promotion path."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import gzip
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import activity_policy as pol, activity_inputs as inp, activity_quotes as quotes
from . import activity_replay as replay, episode_study as parent, episode_replay as old
from . import linked_study as prior, codex_research as book, hypothesis_lab as lab
from . import dynamic_l2 as d, opportunity_replay as op, episode_review as analysis
from . import mt4_bars as mt

from . import macro_replay

VERSION = "activity-4"


def plan(home,base,digest,note,rounds,macro_archive=None):
    folder = home/"episodes"/lab.key(base)
    manifest = home/"activity-quotes"/(lab.key(digest)+".json")
    op.verify(folder/"plan.json",base)
    op.verify(manifest,digest)
    src,tape = book.read(folder/"plan.json"),book.read(manifest)
    evidence = next(n for n in book.notebook(home/"codex") if n["id"]==lab.key(note))
    if (src["version"]!=parent.VERSION or tape["parent"]!=base or evidence["kind"]!="hypothesis"
            or base not in evidence["fields"]["reason"] or digest not in evidence["fields"]["reason"]
            or tape["source"]!=d.digest_file(Path(quotes.__file__))
            or any(src[k] is not False for k in lab.SAFE)):
        raise ValueError("research lineage")
    for phase,k in (("training","train"),("validation","validation")):
        dates = src["months"][phase]
        bounds = [mt.period_range(dates[0])[0],mt.period_range(dates[-1])[1]]
        if evidence["fields"][k]!="/".join(mt.datetime.fromtimestamp(t,mt.timezone.utc).date().isoformat()
                                              for t in bounds):
            raise ValueError("research dates")
    expected = [(row[0],row[1],quotes.hv.identity([row,mt.VERSION,tape["source"]]))
                for row in quotes.sources(src)]
    if expected!=[(s,p,lab.key(name)) for s,p,name,key in tape["files"]]:
        raise ValueError("quote sources")
    summary = folder/"result"/"summary.json"
    stats = book.read(summary)
    if stats["plan"]!=base or any(stats[k] is not False for k in lab.SAFE):
        raise ValueError("parent")
    code = {f.name:d.digest_file(f) for f in sorted(Path(__file__).parent.glob("*.py"))}
    fields = {k:src[k] for k in ("dataset","volume","months","symbols","initial","fee","switch","embargo")}
    return dict(**fields,parent=base,summary=d.digest_file(summary),note=note,tape=digest,
                macro_snapshot=macro_replay.freeze(home,macro_archive),
                rounds=rounds,version=VERSION,primary="full",friction=.2,code=code,
                rules=[asdict(r) for r in pol.designs(rounds)],**lab.SAFE)


class Features:
    def __init__(self,source):
        self.source = source

    def get(self,key):
        s,t = key
        values = self.source[s]
        j = int(values["at"].searchsorted(t))
        if j<len(values) and int(values[j]["at"])==t:
            return inp.Context(*values[j].tolist()[1:])


def prepare(home,cfg,work,workers):
    import numpy as np
    src = home/"activity-quotes"
    refs = defaultdict(list)
    for s,p,name,code in book.read(src/(cfg["tape"]+".json"))["files"]:
        refs[s].append((name,code))
    tables = {}
    with ProcessPoolExecutor(workers) as pool:
        for s,table,n in pool.map(inp.build_symbol,[(src,work,s,rows) for s,rows in refs.items()]):
            tables[s] = table
            print("market",len(tables),len(refs),s,n,flush=True)
    contexts,model,metrics = inp.prepare(tables,cfg)
    rows = defaultdict(list)
    dtype = [("at","i8")]+[(f,"f8" if f in ("w","v","late","peers","mid","spread","bid","ask") else "i4")
                            for f in inp.Context._fields]
    for (s,t),c in contexts.items():
        rows[s].append((t,*c))
    for s in refs:
        np.save(work/(s+".ctx.npy"),np.array(sorted(rows[s]),dtype=dtype),allow_pickle=False)
    return model,metrics


def cases(home,work,stage,phase,k,cfg,model,legacy,files):
    import numpy as np
    root = home/"episodes"/cfg["parent"]/"result"
    tape = {s:np.load(work/(s+".npy"),mmap_mode="r") for s in cfg["symbols"][phase]}
    timeline = macro_replay.load(home,cfg["macro_snapshot"])
    signals = Features({s:np.load(work/(s+".ctx.npy"),mmap_mode="r") for s in tape})
    paths = f"{phase}/{k}.paths.gz"
    books = f"{phase}/{k}.books.gz"
    for name in (paths,books):
        op.verify(root/name,files[name])
    inputs = zip(op.records(root/paths),op.records(root/books),strict=True)
    for (meta,raw),(labels,control) in inputs:
        if meta["start"]!=labels["start"]:
            raise ValueError("clock")
        steps = replay.decode(raw,cfg,tape,signals,model,timeline)
        yield meta,steps,labels,control,tape


def score(home,work,stage,phase,k,cfg,model,legacy,files):
    folder = stage/phase
    rules = [pol.Rule(**r) for r in cfg["rules"] if r["name"]!="legacy_fixed"]
    with gzip.open(folder/f"{k}.books.gz","wb",1) as out:
        for meta,steps,labels,control,_ in cases(home,work,stage,phase,k,cfg,model,legacy,files):
            initial = steps[0][2]["full"]
            meta["prior_regime"] = meta["regime"]
            meta["regime"] = Counter(x.state for x in initial).most_common(1)[0][0] if initial else "missing"
            meta["excursion"] = labels["excursion"]
            ledger = {r.name:replay.play(steps,r,cfg,legacy,r.name=="full") for r in rules}
            ledger["legacy_fixed"] = {k:v for k,v in control["full"].items() if k not in ("actions","after")}
            ledger["full"]["recovery"] = replay.aftermath(steps,ledger["full"])
            prior.write(out,(meta,ledger))
    return k


def extra(rows):
    groups = defaultdict(Counter)
    for meta,bks in rows:
        b = bks["full"]
        if b["net"] is None:
            continue
        for t,kind,s,alt in b["forks"]:
            u = groups["change/"+kind]
            if alt is None:
                u["unresolved"] += 1
                continue
            u.update(n=1,better=int(b["net"]>alt),worse=int(b["net"]<alt),difference=b["net"]-alt)
        for t,s,why,gain,stamp,support,best,end,broken,half,second in b["recovery"]:
            groups["after"].update(n=1,half=int(half is not None),second=int(second is not None))
            if why=="stop":
                u = groups["stop"]
                u.update(n=1,censored=int(broken or end is None),recovered=int(stamp is not None))
                if stamp is not None and support is not None and not broken:
                    groups["survived" if support>0 else "failed"].update(n=1,ahead=int(end>0))
    return groups


def summarize(folder,cfg):
    names = [r["name"] for r in cfg["rules"]]
    phases = {}
    for phase in prior.PHASES:
        rows = parent.collect(folder/phase)
        if not rows or len({m["start"] for m,b in rows})!=len(rows) or any(set(b)!=set(names) for m,b in rows):
            raise ValueError("balance")
        phases[phase] = dict(episodes=len(rows),books=old.summarize(rows,names),changes=extra(rows))
        if cfg.get("version") in (VERSION,"activity-2","activity-3"):
            counts = phases[phase]["books"]["full"]["counts"]
            n,total = counts.get("paired_macro",0),counts.get("pair_observations",0)
            phases[phase]["coverage"] = dict(observations=total,with_macro=n,
                mode="no_observations" if not total else "quant_only" if not n else
                     "partial_macro" if n<total else "paired_inputs")
        if phase=="tuning":
            tuning = rows
        if phase=="validation":
            study = analysis.compare(tuning,rows,names)
            study["diagnosis"] = analysis.autopsy(rows)
    return phases,study


def run(home,base,digest,note,rounds,workers,macro_archive=None):
    cfg = plan(home,base,digest,note,rounds,macro_archive)
    raw = d.encode(cfg)
    key = sha256(raw).hexdigest()
    root = home/"activity"/key
    root.mkdir(exist_ok=True,parents=True)
    if not (root/"plan.json").exists():
        (root/"plan.json").write_bytes(raw)
    op.verify(root/"plan.json",key)
    if (root/"result").exists():
        raise FileExistsError(key)
    print("sealed",key,flush=True)
    path = home/"episodes"/base/"result"/"summary.json"
    op.verify(path,cfg["summary"])
    ref = book.read(path)
    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        model,metrics = prepare(home,cfg,work,workers)
        stage = work/"stage"
        for p in prior.PHASES:
            (stage/p).mkdir(parents=True)
        with ProcessPoolExecutor(workers) as pool:
            jobs = [pool.submit(score,home,work,stage,p,k,cfg,
                                {} if p=="training" else model,
                                {} if p=="training" else ref["model"],ref["files"])
                    for p in prior.PHASES for k in range(parent.SHARDS)]
            for i,f in enumerate(as_completed(jobs),1):
                print("replay",i,len(jobs),f.result(),flush=True)
        phases,study = summarize(stage,cfg)
        for p in prior.PHASES:
            if phases[p]["episodes"]!=ref["phases"][p]["counts"]["episodes"]:
                raise ValueError("episode counts")
        files = {f.relative_to(stage).as_posix():d.digest_file(f) for f in sorted(stage.rglob("*.gz"))}
        result = dict(plan=key,files=files,phases=phases,model=model,metrics=metrics,research=study,**lab.SAFE)
        (stage/"summary.json").write_bytes(d.encode(result))
        stage.rename(root/"result")
    return key


def review(home,key):
    root = home/"activity"/lab.key(key)
    op.verify(root/"plan.json",key)
    cfg = book.read(root/"plan.json")
    dest = root/"result"
    result = book.read(dest/"summary.json")
    files = {f"{p}/{k}.books.gz" for p in prior.PHASES for k in range(parent.SHARDS)}
    macro_replay.load(home,cfg.get("macro_snapshot"))
    if (cfg["version"] not in (VERSION,"activity-1","activity-2","activity-3") or result["plan"]!=key or set(result["files"])!=files
            or any(item[k] is not False for item in (cfg,result) for k in lab.SAFE)):
        raise ValueError("manifest")
    for name,code in result["files"].items():
        op.verify(dest/name,code)
    phases,study = summarize(dest,cfg)
    for name,x in (("phases",phases),("research",study)):
        if d.encode(result[name])!=d.encode(x):
            raise ValueError("recount")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent")
    cli.add_argument("quotes")
    cli.add_argument("note")
    cli.add_argument("--macro-archive",type=Path)
    cli.add_argument("--rounds",type=int,default=36)
    cli.add_argument("--workers",type=int,default=4,choices=range(1,11))
    a = cli.parse_args()
    ident = run(d.c.HOME,a.parent,a.quotes,a.note,a.rounds,a.workers,a.macro_archive)
    review(d.c.HOME,ident)
    print("verified",ident,flush=True)
