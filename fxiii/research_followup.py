"""Separate, offline Max follow-ups to the xHigh research campaign."""
import argparse
import json
from pathlib import Path

from . import cycle_portfolio as portfolio, followup_cases as tasks, research_cycle as cycle
from .contracts import require
from .cycle_design import SAFETY, digest, narrative, pool


def replicate(root, case, items):
    """A numerical replay, never another chance to spend a significance budget."""
    from . import cycle_matrix as matrix
    require(case["state"] == "frozen","freeze_first")
    result = {}
    for alias,item in tasks.linked(case,items).items():
        require(not item["legacy"] and item["engine"] == digest(cycle.engine()),"different_engine")
        spec = item["scope"]
        source = cycle.manifest(root,item["manifest"])
        parts = []
        for pair in spec["pairs"]:
            frames = matrix.read_frames(root,source,spec,pair)
            parts.append(matrix.analyze(frames,spec))
            del frames
        data = dict(train=pool(parts,spec["train"]),check=pool(parts,spec["check"]),
                    periods={str(i):pool(parts,[i]) for i in spec["train"]+spec["check"]})
        require(digest(data) == digest(tasks.evidence(item)),"reproduction_mismatch")
        result[alias] = data
    return dict(ticket=case["id"],data=result,**SAFETY)


def execute(home, action, *, key=None, data=None, effort=None, root=None):
    with cycle.transaction(home) as db:
        rounds = cycle.history(db)
        timings = portfolio.inspect_history(db,rounds)
        items = portfolio.catalog(rounds)
        issues,cases,log,tip = tasks.load(db,items)
        if action == "history":
            base = portfolio.overview(rounds,items,timings)
            return dict(first_pass=[r for r in base if not effort or r["researcher"]["effort"] == effort],
                        followups=[c for c in cases.values() if not effort or
                                   c.get("plan",{}).get("researcher",{}).get("effort") == effort],
                        **SAFETY)
        if action in ("integration","candidates"):
            report = portfolio.integration(rounds,items,timings,list(issues.values()),list(cases.values()))
            if action == "integration":
                return report
            return dict(candidates=report["candidates"],uncovered=[c for c in report["coverage"]
                        if not c["refs"]],open_issues=[r for r in issues.values() if r["state"]=="open"],
                        **SAFETY)
        if action == "issues":
            return dict(issues=list(issues.values()),history=[e for e in log if e["action"] in
                        ("issue","resolve","reopen")])
        if action == "compare":
            return [dict(ticket=c["id"],**row) for c in cases.values() if c["state"]=="done"
                    and (key is None or c["id"]==key) for row in c["comparison"]]
        if action == "issue":
            obj = tasks.issue(items,data)
        elif action in ("resolve","reopen"):
            require(key in issues and issues[key]["state"] == ("open" if action=="resolve" else "closed"),
                    "issue_state")
            obj = dict(id=key,reason=data)
            narrative(obj,"reason")
        elif action == "task":
            require(rounds and rounds[-1]["state"] in ("done","aborted"),"finish_first_pass_round")
            obj = tasks.task(items,data)
        else:
            require(key in cases,"unknown_task")
            case = cases[key]
            if action == "packet":
                require(case["state"] != "cancelled","cancelled")
                return tasks.packet(case,items,rounds)
            if action == "cancel":
                require(case["state"] in ("draft","frozen"),"inactive")
                obj = dict(id=key,reason=data)
                narrative(obj,"reason")
            elif action == "freeze":
                obj = dict(id=key,value=tasks.freeze(case,items,data))
            elif action == "finish":
                obj = dict(id=key,value=tasks.finish(case,items,data))
            else:
                require(action == "replicate" and root is not None,"command")
        if action != "replicate":
            seal = tasks.append(db,action,obj,tip)
            return dict(id=obj["id"],action=action,seal=seal,**SAFETY)
    # No writer lock during numerical work.
    return replicate(root,case,items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    cmds = parser.add_subparsers(dest="cmd",required=True)
    for op in ("integration","history","candidates","issues","compare","issue","resolve",
               "reopen","task","packet","freeze","finish","cancel","replicate"):
        p = cmds.add_parser(op)
        if op in ("resolve","reopen","packet","freeze","finish","cancel","replicate"):
            p.add_argument("key")
        if op in ("issue","task","freeze","finish"):
            p.add_argument("file",type=Path)
        if op in ("resolve","reopen","cancel"):
            p.add_argument("reason")
        if op == "replicate":
            p.add_argument("root",type=Path)
        if op == "history":
            p.add_argument("--effort",choices=("unknown","xhigh","max"))
        if op == "compare":
            p.add_argument("--key")
        if op in ("integration","history","packet","candidates","compare","issues","replicate"):
            p.add_argument("--out",type=Path)
    args = parser.parse_args()
    data = cycle.read(args.file) if hasattr(args,"file") else getattr(args,"reason",None)
    payload = execute(args.home,args.cmd,key=getattr(args,"key",None),data=data,
                      root=getattr(args,"root",None),effort=getattr(args,"effort",None))
    text = json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)
    if getattr(args,"out",None):
        require(args.out.name.endswith(".local.json"),"private_export")
        with args.out.open("x",encoding="utf-8") as f:
            f.write(text+"\n")
    else:
        print(text)


if __name__=="__main__":
    main()
