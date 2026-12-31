"""Codex research notebook. No replay, network or registration entry points."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time

from . import coverage as c, research_link

FIELDS={
    "hypothesis":{"claim","reason","counterexample","train","validation","cost","metric","reject_if"},
    "result":{"evidence","finding","limitations","decision","next"},
    "failure":{"evidence","reason","next"},
    "question":{"question","next"},
    "refutation":{"evidence","counterexample","next"},
}
SCHEMA="CREATE TABLE IF NOT EXISTS notes(id TEXT PRIMARY KEY, payload TEXT NOT NULL)"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def notebook(home):
    path=home/"codex-research.sqlite3"
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        items=[]
        for key,payload in db.execute("SELECT id,payload FROM notes ORDER BY rowid"):
            if sha256(payload.encode()).hexdigest()!=key:
                raise ValueError("changed_note")
            items.append(dict(id=key,**json.loads(payload)))
        return items


def append(home,kind,fields,parent=None):
    if (kind not in FIELDS or not isinstance(fields,dict) or set(fields)!=FIELDS[kind]
            or any(not isinstance(v,str) or not v.strip() for v in fields.values())):
        raise ValueError("note_fields")
    if kind in ("result","failure","refutation") and not parent:
        raise ValueError("missing_parent")
    if kind=="hypothesis":
        a,b,d,e=[datetime.fromisoformat(v) for k in ("train","validation")
                 for v in fields[k].split("/")]
        if not a<b<=d<e:
            raise ValueError("overlap")
    stamp=datetime.now(timezone.utc).isoformat()
    payload=c.core.encode(dict(kind=kind,parent=parent,fields=fields,created=stamp))
    key=sha256(payload.encode()).hexdigest()
    home.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(home/"codex-research.sqlite3")) as db,db:
        db.execute(SCHEMA)
        if parent is not None and not db.execute("SELECT 1 FROM notes WHERE id=?",(parent,)).fetchone():
            raise ValueError("unknown_parent")
        db.execute("INSERT INTO notes VALUES(?,?)",(key,payload))
    return key


def review(folder):
    # Read completed outputs only. Never pass this review back to the sampler.
    data=read(folder/"cumulative.json")
    curves={"mesh":data["metrics"]} if "folders" in data else data
    output={}
    for year,rows in curves.items():
        if not rows or any(row["run"]!=j for j,row in enumerate(rows,1)):
            raise ValueError("sequence")
        checkpoints=[]
        for fraction in (.1,.2,.3,.5,.75,1.):
            row=next((r for r in rows if r["coverage"]>=fraction),None)
            if row:
                checkpoints.append(dict(target=fraction,actual=row["coverage"],run=row["run"],
                    recall=row["cumulative_recall"],advantage=row["advantage"]))
        output[year]=dict(checkpoints=checkpoints,last=rows[-1],
                          behind_random=[r["run"] for r in rows if r["advantage"]<0])
    return dict(source=folder.name,sha256=sha256((folder/"cumulative.json").read_bytes()).hexdigest(),
                folds=output,execution=False,independent=False)


def dynamic_review(folder):
    from .dynamic_l2 import digest_file
    summary=read(folder/"summary.json")
    plan=folder.parent/"plan.json"
    if (summary["execution"] is not False or summary["dispatch"] is not False
            or summary["plan"]!=digest_file(plan)
            or summary["trace"]!=digest_file(folder/"decisions.jsonl.gz")):
        raise ValueError("changed_dynamic_result")
    settings=read(plan)
    if settings["spec"]["hypothesis"]!=summary["hypothesis"]:
        raise ValueError("different_hypothesis")
    if summary.get("version")=="dynamic-4":
        from . import opportunity_replay as discovery
        return discovery.review(folder,summary,settings)
    if summary.get("version")=="dynamic-3":
        from . import continuous_replay
        report=continuous_replay.review(summary,settings)
        return dict(summary=summary,continuous=report,meta_review=None,
                    sha256=digest_file(folder/"summary.json"),challenges=report["challenges"],
                    candidates=settings["candidates"],execution=False)
    primary=summary["accounts"][summary["primary"]]
    challenges=[]
    if not primary["counts"].get("filled"):
        challenges.append("no_fills")
    if not primary["eligible_for_comparison"]:
        challenges.append("missing_execution_path")
    if primary["stress3_jpy"]<=0:
        challenges.append("stress_not_positive")
    if primary["after_best_month"]<=0:
        challenges.append("best_month_dependence")
    overlooked=[]
    if "opportunity" in summary:
        # Hindsight flags for investigation only, never a selection rule.
        for i,control in summary["fixed_accounts"].items():
            counts=control["counts"]
            if (not counts.get("filled") or counts.get("missing")
                    or min(control["modeled_jpy"],control["stress3_jpy"])<=0):
                continue
            row=summary["opportunity"].get("candidates",{}).get(i,{})
            if not row.get("settled"):
                overlooked.append(dict(id=int(i),fixed_fills=counts["filled"],
                    fixed_normal=control["modeled_jpy"],fixed_stress=control["stress3_jpy"],
                    evidence=row))
        if overlooked:
            challenges.append("unselected_positive_fixed_control")
        if not primary["switches"]:
            challenges.append("no_strategy_switch")
        observed=summary["opportunity"]["observed_only"]
        if observed["net"]>0:
            if observed["without_best_day"]<=0:
                challenges.append("best_day_dependence")
            if any(n<=0 for n in observed["without_currency"].values()):
                challenges.append("currency_dependence")
        passes=summary["opportunity"]["passes"].values()
        if any(r.get("robust_missed") for r in passes):
            challenges.append("missed_stress_positive_challenger")
        if any(r.get("unresolved") or r.get("missing") for r in passes):
            challenges.append("unresolved_alternatives")
    for name in ("fixed","random","pass"):
        delta=summary["advantage"].get(name)
        if not delta or min(delta["net"],delta["stress"])<=0:
            challenges.append("no_confirmed_edge_over_"+name)
    from . import meta_review
    return dict(summary=summary,meta_review=meta_review.review(folder,settings,summary),
                sha256=digest_file(folder/"summary.json"),
                challenges=challenges,candidates=settings["candidates"],overlooked=overlooked,execution=False)


def packet(home,series=None,forward=None,dynamic=None):
    notes=notebook(home)
    linked={x["parent"] for x in notes}
    packet=dict(notes=notes,open_items=[x["id"] for x in notes if x["id"] not in linked],
                execution=False,dispatch=False)
    if dynamic:
        result=dynamic_review(dynamic)
        if not any(x["id"]==result["summary"]["hypothesis"] and x["kind"]=="hypothesis" for x in notes):
            raise ValueError("missing_hypothesis")
        packet["dynamic"]=result
    if series:
        packet["search"]=review(series)
    if forward:
        with closing(sqlite3.connect(forward.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            db.execute("BEGIN")
            packet["forward"]=research_link.summary(db,time.time())
        if dynamic and packet["dynamic"].get("meta_review"):
            from .meta_review import forward_check
            packet["forward_meta"]=forward_check(dynamic,packet["dynamic"]["summary"],forward)
    return packet


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--record",choices=FIELDS)
    cli.add_argument("--fields",type=Path)
    cli.add_argument("--parent")
    cli.add_argument("--series",type=Path)
    cli.add_argument("--forward",type=Path)
    cli.add_argument("--dynamic",type=Path)
    cli.add_argument("--mine-archive",action="store_true")
    cli.add_argument("--discover-policies",action="store_true")
    cli.add_argument("--proposals",type=Path)
    cli.add_argument("--meta-shards",type=Path,nargs="+")
    args=cli.parse_args()
    if args.meta_shards and (not args.dynamic or args.record):
        cli.error("--meta-shards requires --dynamic")
    if args.mine_archive and (not args.dynamic or args.record):
        cli.error("--mine-archive requires --dynamic")
    home=c.HOME/"codex"
    if args.proposals and not args.discover_policies:
        cli.error("--proposals requires --discover-policies")
    if args.discover_policies:
        if not args.dynamic or any((args.record,args.fields,args.parent,args.forward,args.series,
                                    args.mine_archive,args.meta_shards)):
            cli.error("--discover-policies requires only --dynamic and optional --proposals")
        from . import policy_search
        report=policy_search.discover(args.dynamic,home,read(args.proposals) if args.proposals else ())
        print(policy_search.publish(home,report))
        return
    if args.record:
        if not args.fields or args.series or args.forward or args.dynamic:
            cli.error("record requires --fields only, plus optional --parent")
        print(append(home,args.record,read(args.fields),args.parent))
    elif args.parent or args.fields:
        cli.error("missing --record")
    else:
        data=packet(home,args.series,args.forward,args.dynamic)
        if args.meta_shards:
            from .meta_review import combine
            data["management"]=combine([args.dynamic,*args.meta_shards])
        if args.mine_archive:
            from .meta_review import archived_hypotheses
            data["archived"]=archived_hypotheses(args.dynamic,data["dynamic"]["summary"])
        home.mkdir(parents=True,exist_ok=True)
        path=home/("review-"+sha256(c.core.encode(data).encode()).hexdigest()+".json")
        if not path.exists():
            with path.open("x",encoding="utf-8") as f:
                f.write(c.core.encode(data))
        print(path)


if __name__=="__main__":
    main()
