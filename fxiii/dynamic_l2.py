"""Manual two-step dynamic replay over frozen MT4 study plans."""
import argparse
from collections import defaultdict, deque
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import random
from pathlib import Path
import tempfile
import time
from contextlib import ExitStack
from . import meta_policy, meta_engine, meta_models, meta_design, policy_search

from . import coverage as c, codex_research as book, fast_price, history_periods
from . import mt4_bars as mt, switching as sw

VERSION="dynamic-2"


def encode(x):
    return c.core.encode(x).encode()


def fingerprint():
    from . import history_volume, market_feed, meta_review
    modules=(meta_design,policy_search,meta_review,meta_policy,meta_engine,meta_models,sw,sw.op,c,c.t,c.lab,c.t.cap,mt,fast_price,history_volume,market_feed,history_periods)
    return sha256(Path(__file__).read_bytes()+b"".join(
        Path(m.__file__).read_bytes() for m in modules)).hexdigest()


def digest_file(path):
    with path.open("rb") as f:
        return file_digest(f)


def file_digest(f):
    h=sha256()
    for chunk in iter(lambda:f.read(1<<20),b""):
        h.update(chunk)
    return h.hexdigest()


def check(spec,notes):
    if set(spec)-{"sample","horizons","meta"}!={"plans","validation","ids","fixed","seed","hypothesis"}:
        raise ValueError("experiment_fields")
    plans=spec["plans"]
    if not isinstance(plans,dict) or not plans:
        raise ValueError("months")
    labels=sorted(plans)
    split=spec["validation"]
    if labels!=history_periods.range_of(labels[0],labels[-1]) or split not in labels[1:]:
        raise ValueError("contiguous_train_validation")
    note=next((v for v in notes if v["id"]==spec["hypothesis"] and v["kind"]=="hypothesis"),None)
    if not note:
        raise ValueError("missing_hypothesis")
    def date(t):
        return datetime.fromtimestamp(t,timezone.utc).date().isoformat()
    start=date(mt.period_range(labels[0])[0])
    boundary=date(mt.period_range(split)[0])
    end=date(mt.period_range(labels[-1])[1])
    if (note["fields"]["train"]!=start+"/"+boundary or
            note["fields"]["validation"]!=boundary+"/"+end):
        raise ValueError("hypothesis_periods")

    signature=None
    for label in labels:
        p=c.load_plan(plans[label])
        src=p["source"]
        volume=src.get("volume")
        scope=src.get("volume_scope","exact")
        grid=fast_price.GRID
        if volume:
            grid=dict(grid,volume_tf=tuple(mt.SECONDS),volume_filter=("control","above_median"))
        current=(src["dataset"],volume,scope)
        if (p["kind"]!="mt4" or p["execution"] is not False or p["cost"]!=sw.FEE
                or p["limits"]!=c.t.cap.LIMITS or src["period"]!=label
                or p["axes"]!=json.loads(encode(list(grid.items())))
                or scope not in ("exact","interval") or signature and current!=signature):
            raise ValueError("inconsistent_plan")
        signature=current
        mt.guard_window(src["dataset"],*mt.period_range(label))
    ids=spec["ids"]
    if (not isinstance(ids,list) or not 2<=len(ids)<=512
            or any(type(i) is not int or not 0<=i<c.size(grid) for i in ids)
            or len(ids)!=len(set(ids)) or type(spec["fixed"]) is not int
            or spec["fixed"] not in ids or type(spec["seed"]) is not int):
        raise ValueError("candidate_panel")
    extra=spec.get("sample",0)
    if type(extra) is not int or not 0<=extra<=512-len(ids):
        raise ValueError("sample")
    # Blind additions prevent an all-winners panel. They are fixed before replay.
    selected=set(ids)
    rng=random.Random("panel/"+str(spec["seed"]))
    while len(selected)<len(ids)+extra:
        i=rng.randrange(c.size(grid))
        if c.config(grid,i)["policy"]!="pass":
            selected.add(i)
    # Lock matched short/medium/long exits before looking at any returns.
    expand=spec.get("horizons",False)
    if type(expand) is not bool:
        raise ValueError("horizons")
    if expand:
        for i in sorted(selected):
            base=c.config(grid,i)
            for target,end in ((1.5,20),(3,30),(5,50)):
                selected.add(c.index(grid,dict(base,target=target,end=end)))
        if len(selected)>512:
            raise ValueError("expanded_panel")
    panel={i:c.config(grid,i) for i in sorted(selected)}
    if any(x["policy"]=="pass" for x in panel.values()):
        raise ValueError("pass_is_separate")
    return panel


def management(spec,panel,home):
    cfg=meta_policy.options(spec["meta"],panel)
    if cfg["discovery"] is not None:
        if not cfg["tune"] or cfg["forward_after"] is not None:
            raise ValueError("offline_tuned_design_only")
        notes=book.notebook(home/"codex")
        cfg["imported"]=policy_search.restore(home/"codex",spec,notes)
    return cfg


def seal(spec,home):
    """Discovery is the default for new research."""
    from . import opportunity_replay as discovery, exit_book
    return discovery.seal({"exits":list(exit_book.EXITS),**spec},home)


def seal_continuous(spec,home):
    from . import continuous_replay, exit_book
    return continuous_replay.seal({"exits":list(exit_book.EXITS),**spec},home)


def seal_legacy(spec,home):
    panel=check(spec,book.notebook(home/"codex"))
    locked=dict(version=VERSION,spec=spec,code=fingerprint(),
                policies=sw.POLICIES,fee=sw.FEE,limits=c.t.cap.LIMITS,
                initial=c.t.INITIAL,candidates=list(panel.items()),execution=False)
    if "meta" in spec:
        cfg=management(spec,panel,home)
        if cfg["tune"] is not None and (cfg["tune"] not in spec["plans"] or
                not min(spec["plans"])<cfg["tune"]<spec["validation"]):
            raise ValueError("meta_tune_month")
        if cfg["forward_after"] is not None and cfg["forward_after"]<=time.time():
            raise ValueError("prospective_only")
        locked.update(meta=cfg,management=meta_policy.policies(cfg))
    raw=encode(locked)
    key=sha256(raw).hexdigest()
    folder=home/"dynamic"/key
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"plan.json"
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if path.read_bytes()!=raw:
        raise ValueError("changed_plan")
    return key


def run(key,home,*,stage="all",workers=1):
    if len(key)!=64 or set(key)-set("0123456789abcdef"):
        raise ValueError("plan_id")
    folder=home/"dynamic"/key
    raw=(folder/"plan.json").read_bytes()
    if sha256(raw).hexdigest()!=key:
        raise ValueError("changed_plan")
    plan=json.loads(raw)
    if plan["version"]=="dynamic-4":
        from . import opportunity_replay as discovery
        return discovery.run(folder,home,plan,stage,workers)
    if stage!="all" or workers!=1:
        raise ValueError("discovery_only")
    if plan["version"]=="dynamic-3":
        from . import continuous_replay
        return continuous_replay.run(folder,home,plan)
    spec=plan["spec"]
    if plan["code"]!=fingerprint() or plan["version"]!=VERSION or plan["execution"] is not False:
        raise ValueError("different_engine")
    panel=check(spec,book.notebook(home/"codex"))
    if plan["candidates"]!=json.loads(encode(list(panel.items()))):
        raise ValueError("different_candidates")
    destination=folder/"result"
    if destination.exists():
        raise FileExistsError(destination)
    engine=sw.Replay(panel,spec["fixed"],spec["seed"])
    past=defaultdict(lambda:deque(maxlen=72))
    labels=sorted(spec["plans"])
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staging=Path(tmp)/"result"
        staging.mkdir()
        trace=staging/"decisions.jsonl.gz"
        with ExitStack() as stack:
            def archive(path):
                return stack.enter_context(gzip.GzipFile(filename=str(path),mode="wb",compresslevel=3,mtime=0))
            stream=archive(trace)
            if "meta" in spec:
                cfg=management(spec,panel,home)
                if cfg!=plan.get("meta") or encode(meta_policy.policies(cfg))!=encode(plan["management"]):
                    raise ValueError("changed_management")
                study=engine.meta=meta_engine.Study(cfg,panel,spec["seed"],sw.FEE)
                study.validation=mt.utc_time(mt.period_range(spec["validation"])[0])
                study.tune=mt.utc_time(mt.period_range(cfg["tune"] or spec["validation"])[0])
                study.cutoff=study.tune-3600*cfg["embargo"]
                shadow=staging/"meta.jsonl.gz"
                log=archive(shadow)
                engine.record_meta=lambda row:log.write(encode(row)+bytes([10]))
            for j,label in enumerate(labels,1):
                src=c.load_plan(spec["plans"][label])["source"]
                frames=mt.month_frames(src["dataset"],label,src.get("volume"),
                                       src.get("volume_scope","exact"),src.get("symbols"))
                start,end=mt.period_range(label)
                count=0
                for at,fs,rows in c.chronological(frames,past):
                    if not start<=mt.broker_time(at)<end:
                        raise ValueError("wrong_month")
                    record=engine.step(at,fs,rows,label,label>=spec["validation"])
                    if record:
                        stream.write(encode(record)+b"\n")
                    count+=1
                if not count:
                    raise ValueError("empty_month")
                print(label,j,len(labels),round(100*j/len(labels),2),flush=True)
                del frames
        result=engine.report()
        if engine.meta:
            result["meta"]=dict(study.report(),trace=digest_file(shadow),
                                completed_at=time.time(),cutoff=study.cutoff)
        result.update(plan=key,hypothesis=spec["hypothesis"],trace=digest_file(trace))
        (staging/"summary.json").write_bytes(encode(result))
        staging.rename(destination)
    return destination


def main():
    cli=argparse.ArgumentParser()
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal",type=Path)
    group.add_argument("--run")
    cli.add_argument("--legacy",action="store_true",help="Explicit archived dynamic-2 protocol")
    cli.add_argument("--continuous",action="store_true",help="Explicit dynamic-3 protocol")
    cli.add_argument("--stage",choices=("all","scan","mine","select","account"),default="all")
    cli.add_argument("--workers",type=int,default=1)
    args=cli.parse_args()
    if args.seal:
        if (args.legacy and args.continuous) or args.stage!="all" or args.workers!=1:
            cli.error("choose one protocol; stage and workers are run options")
        spec=book.read(args.seal)
        if args.legacy and "exits" in spec:
            cli.error("legacy plans cannot use continuous exits")
        print((seal_legacy if args.legacy else seal_continuous if args.continuous else seal)(spec,c.HOME))
    else:
        print(run(args.run,c.HOME,stage=args.stage,workers=args.workers))


if __name__=="__main__":
    main()
