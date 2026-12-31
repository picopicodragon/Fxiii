"""Sealed, offline, event-driven replay of the existing MT4 monthly plans."""
from contextlib import ExitStack
from hashlib import sha256
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import continuous as sim, exit_book as law, meta_policy, mt4_bars as mt
from . import exit_replay, codex_research as book
from .native import shadow

VERSION="dynamic-3"


def fingerprint():
    from . import dynamic_l2 as d
    modules=(sim,law,exit_replay,law.native,law.core,law.trailing,law.rrl,
             shadow)
    return sha256(d.fingerprint().encode()+Path(__file__).read_bytes()+
                  b"".join(Path(m.__file__).read_bytes() for m in modules)).hexdigest()


def inputs(spec,home):
    from . import dynamic_l2 as d
    original={k:v for k,v in spec.items() if k not in ("exits","evidence")}
    if original.get("horizons"):
        raise ValueError("timed_horizons_removed")
    panel=d.check(original,book.notebook(home/"codex"))
    arms=law.catalogue(spec["exits"])
    cfg=meta_policy.options(spec.get("meta",{}),panel)
    if cfg["discovery"] is not None or cfg["forward_after"] is not None or cfg["trees"]:
        raise ValueError("incompatible_legacy_model")
    if cfg["tune"] is not None and (cfg["tune"] not in spec["plans"] or not
            min(spec["plans"])<cfg["tune"]<spec["validation"]):
        raise ValueError("meta_tune_month")
    if any(set(r["when"])-{"hour","weekday","regime","session","side","strength",
                           "alignment","volume"} for r in cfg["rules"]):
        raise ValueError("unsupported_rule")
    # Collapse old IDs differing only in their artificial closing minute.
    unique={}
    canonical={}
    for i,x in panel.items():
        config={k:v for k,v in x.items() if k!="end"}
        canonical[i]=unique.setdefault(d.encode(config),i)
    for r in cfg["rules"]:
        if canonical[r["id"]]!=r["id"]:
            raise ValueError("remap_duplicate_rule")
    evidence={}
    if "evidence" in spec:
        key=spec["evidence"]
        if not isinstance(key,str) or len(key)!=64 or set(key)-set("0123456789abcdef"):
            raise ValueError("evidence_id")
        path=home/"codex"/(key+".observations.json")
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=key:
            raise ValueError("changed_observations")
        evidence=json.loads(raw)
        for ts,items in evidence.items():
            if str(int(ts))!=ts or int(ts)%3600:
                raise ValueError("evidence_clock")
            for s,r in items.items():
                if s not in mt.PAIRS or r.get("at")!=int(ts):
                    raise ValueError("evidence_symbol_or_clock")
                law.observed(r,int(ts))
    configs={i:json.loads(k) for k,i in unique.items()}
    return configs,arms,cfg,evidence,list(canonical.items())


def locked(spec,home):
    from . import dynamic_l2 as d
    panel,names,cfg,evidence,aliases=inputs(spec,home)
    return dict(spec=spec,code=fingerprint(),version=VERSION,fee=d.sw.FEE,
                initial=d.c.t.INITIAL,limits=d.c.t.cap.LIMITS,exits=names,aliases=aliases,
                max_gap_minutes=mt.SHORT_GAP_MINUTES,
                candidates=list(panel.items()),execution=False,dispatch=False)


def seal(spec,home):
    from . import dynamic_l2 as d
    raw=d.encode(locked(spec,home))
    key=sha256(raw).hexdigest()
    path=home/"dynamic"/key/"plan.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if path.read_bytes()!=raw:
        raise ValueError("changed_plan")
    return key


def carry_rows(readers,symbols,at):
    # No new signals are required to manage a position across silent hours.
    rows={}
    start=mt.broker_time(at)
    for s in symbols:
        if s in readers:
            rows[s]=[((closed-60)*1000,o,h,l,c) for closed,o,h,l,c in
                     readers[s].execute("SELECT closed,o,h,l,c FROM M1 WHERE t>=? AND t<? ORDER BY t",
                                        (start,start+3600)) if at<closed<=at+3600]
    return rows


def run(folder,home,plan):
    from . import dynamic_l2 as d
    spec=plan["spec"]
    if d.encode(locked(spec,home))!=d.encode(plan):
        raise ValueError("different_engine")
    panel,arms,cfg,extras,_=inputs(spec,home)
    study=sim.Study(panel,arms,spec["seed"],cfg,plan["fee"])
    if (folder/"result").exists():
        raise FileExistsError("already_replayed")
    labels=sorted(spec["plans"])
    with TemporaryDirectory(dir=folder) as tmp:
        dest=Path(tmp)/"result"
        dest.mkdir()
        trace=dest/"decisions.jsonl.gz"
        with gzip.GzipFile(filename=str(trace),mode="wb",compresslevel=3,mtime=0) as stream:
            for j,month in enumerate(labels,1):
                src=d.c.load_plan(spec["plans"][month])["source"]
                price=src["dataset"]
                start,end=mt.period_range(month)
                phase=("validation" if month>=spec["validation"] else "tuning"
                       if cfg["tune"] and month>=cfg["tune"] else "training")
                study.boundary(phase)
                frames=mt.month_frames(price,month,src.get("volume"),
                                       src.get("volume_scope","exact"),src.get("symbols"),True)
                lookup={at:(fs,rows) for at,fs,rows in frames}
                if (not lookup or len(lookup)!=len(frames) or any(at%3600 or not
                        start<=mt.broker_time(at)<end for at in lookup)):
                    raise ValueError("month_clock")
                cutoff=mt.utc_time(mt.period_range(cfg["tune"] if phase=="training" and
                         cfg["tune"] else spec["validation"])[0])-cfg["embargo"]*3600
                with ExitStack() as stack:
                    readers={}
                    for at in range(mt.utc_time(start),mt.utc_time(end),3600):
                        if at not in lookup and not study.active:
                            continue
                        valid=phase=="validation" or at+3600<=cutoff
                        fs,rows=lookup.get(at,({},{}))
                        # Never supply this hour's M1 observations to decide().
                        contexts,orders,trace_row=study.decide(at,fs,extras.get(str(at)),
                                                                explore=bool(fs) and valid)
                        if not valid:
                            orders=[]
                            trace_row.update(reason="embargo",alternatives=[])
                        if at not in lookup:
                            needed={o.symbol for o,_,_,_ in study.active}
                            for s in needed:
                                if s not in readers and s in src.get("symbols",mt.PAIRS):
                                    readers[s]=stack.enter_context(mt.reader(price,s))
                            rows=carry_rows(readers,needed,at)
                        events=study.process(at,fs,rows,contexts,orders,
                                             learn=phase=="training" and valid)
                        trace_row.update(events=events,balance=study.account.equity)
                        stream.write(d.encode(trace_row)+b"\n")
                print(month,j,len(labels),round(100*j/len(labels),2),flush=True)
                del frames,lookup
        result=dict(version=VERSION,plan=folder.name,hypothesis=spec["hypothesis"],
                    trace=d.digest_file(trace),phases={**study.phases,study.phase:study.summary()},
                    execution=False,dispatch=False,independent=False,total_net=None)
        (dest/"summary.json").write_bytes(d.encode(result))
        dest.rename(folder/"result")
    return folder/"result"


def review(summary,settings):
    if settings["version"]!=VERSION or summary.get("independent") is not False:
        raise ValueError("continuous_archive")
    report=summary["phases"]["validation"]
    checks=["used_period","missing_swap"]
    if report.get("gap_audit",{}).get("funded",{}).get("affected"):
        checks.append("short_price_gaps")
    if not report["complete"]:
        checks.append("unresolved_or_censored")
    if not report["counts"].get("closed"):
        checks.append("no_closed_trade")
    if report["account"]["stress3_jpy"]<=0:
        checks.append("stress")
    return dict(challenges=checks,closed=report["counts"].get("closed",0),
                unresolved=report["counts"].get("unresolved",0),censored=len(report["censored"]),
                by_exit=report["by_exit"],vs_bracket=report["vs_bracket"],
                gap_audit=report.get("gap_audit",{}),
                open_comparisons=report["open_comparisons"],execution=False,dispatch=False)
