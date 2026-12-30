"""Locked discovery and blind audit. No registration, network or order API."""
from contextlib import ExitStack,closing
from hashlib import sha256
from itertools import combinations
from math import comb
from .scout_memory import Memory, evidence
from pathlib import Path
import argparse
import json
import mmap
import random
import tempfile

from . import coverage as c, fast_price as fast, scout
from . import history_periods as hp, repetitions

# Each point is (fee-adjusted value, stressed value, drawdown cost, filled, gap).
# Do not infer profit from non-executable rows, nor replace missing paths by wins.
def training(series):
    return evidence(series)[:2]


def outcome(series):
    clean=[r for r in series if r[3] and not r[4]]
    n=len(clean)
    wins=sum(r[1]>0 for r in clean)
    gaps=sum(bool(r[4]) for r in series)
    # Exploratory sign test. No independence or total-cost claim.
    p=sum(comb(n,i) for i in range(wins,n+1))/2**n
    net=sum(r[0] for r in series)
    stress=sum(r[1] for r in series)
    usable=n>0 and n*2>=len(series) and not gaps
    return dict(usable=usable,clean=n,gaps=gaps,net=net,stress=stress,p=p,
                hit=usable and net>0 and stress>0)


def ratio(a,b):
    return a/b if b else None


def summarize(space,trace,design,nominated,results,audit,truth):
    main=set(trace)
    found={i for i in main if results[i]["hit"]}
    audit_hits=sum(results[i]["hit"] for i in audit)
    # Count misses before examining the blind sample. Unknown evidence is separate.
    audit_usable=sum(results[i]["usable"] for i in audit)
    stats={}
    methods=list(scout.ADAPTIVE)+["fallback"]
    for method in methods:
        ids={i for i,r in trace.items() if r["method"]==method}
        hits=ids&found
        proposals=set(nominated.get(method,()))|ids
        stats[method]=dict(tried=len(ids),hits=len(hits),rate=ratio(len(hits),len(ids)),
            usable=sum(results[i]["usable"] for i in ids),proposed=len(proposals),proposed_hits=len(proposals&found),
            missed=None if truth is None else len(truth-proposals))
    overlap={a+"+"+b:len(nominated[a]&nominated[b]) for a,b in combinations(scout.ADAPTIVE,2)}
    marginal=[]
    previous=0
    ordered=list(trace)
    for end in design["waves"]:
        marginal.append(dict(at=end,new_hits=len(found.intersection(ordered[previous:end]))))
        previous=end
    # Correct over the whole possible family including unsampled IDs.
    screened=[i for i in found if results[i]["p"]*space<=.05]
    leaders=sorted(found,key=lambda i:(-results[i]["stress"],i))[:50]
    negative={i for i,r in trace.items() if r["method"]=="revisit"
              and trace[r["parent"]]["score"]<0}
    revived=negative&found
    report=dict(space=space,unique=len(main),remaining=space-len(main),
        unsearched_fraction=1-len(main)/space,methods=stats,proposal_overlap=overlap,
        marginal=marginal,design=design,hits=len(found),hit_ids=sorted(found),revivals=len(revived),
        negative_parent_trials=len(negative),revival_rate=ratio(len(revived),len(negative)),
        audit=dict(n=len(audit),hits=audit_hits,hit_rate=ratio(audit_hits,len(audit)),
                   usable=audit_usable,rate_usable=ratio(audit_hits,audit_usable),ids=audit),
        bonferroni_diagnostic=sorted(screened),leaders=leaders,
        reference=None,execution=False,dispatch=False,total_net=None)
    if truth is not None:
        if found!=truth&main:
            raise ValueError("inconsistent_reference")
        report["reference"]=dict(promising=len(truth),found=len(found),missed=len(truth-main),
            recall=ratio(len(found),len(truth)),miss_examples=sorted(truth-main)[:50])
    return report


def digest(value):
    return sha256(c.core.encode(value).encode()).hexdigest()


def save(path,value):
    text=c.core.encode(value)
    if path.exists():
        if path.read_text(encoding="utf-8")!=text:
            raise ValueError("locked_search_changed")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest=Path(tmp)/"new"
        dest.write_text(text,encoding="utf-8")
        dest.rename(path)


def trial(folder,plan,grid,train,validate,reference=None,memory=None):
    memory=memory or Memory()
    plan=dict(plan,previous=memory.previous)
    budget=plan["budget"]
    seed=plan["seed"]
    space=c.size(grid)
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/"plan.json",plan)
    completed=folder/"summary.json"
    if completed.exists():
        prior=json.loads(completed.read_text(encoding="utf-8"))
        if (prior["lock"]!=sha256((folder/"locked.json").read_bytes()).hexdigest() or prior["plan"]!=digest(plan)
                or prior["scores_sha256"]!=sha256((folder/"scores.json").read_bytes()).hexdigest()):
            raise ValueError("changed_results")
        lock=json.loads((folder/"locked.json").read_text(encoding="utf-8"))
        memory.advance(grid,lock,prior["lock"])
        return prior
    trace,design,nominations=scout.explore(grid,train,budget,seed,plan["priors"],memory)
    budget=len(trace)
    searched=memory.tried|trace.keys()
    audit=scout.random_ids(random.Random(f"blind-{seed}"),space,searched,min(space-len(searched),budget//20))
    control=scout.random_ids(random.Random(f"equal-{seed}"),space,memory.control,budget)
    locked=dict(control=control,proposals=trace,audit=audit,design=design,
                nominations={k:sorted(ids) for k,ids in nominations.items()})
    # Freeze the complete proposal order and audit sample before any later scores.
    save(folder/"locked.json",locked)
    ids=sorted(set(trace).union(audit,control))
    results=validate(ids)
    if set(ids)!=results.keys():
        raise ValueError("incomplete_validation")
    truth=reference() if reference else None
    summary=summarize(space,trace,design,nominations,results,audit,truth)
    summary["random_hits"]=sum(results[i]["hit"] for i in control)
    summary["control_hit_ids"]=sorted(i for i in control if results[i]["hit"])
    summary["audit_hit_ids"]=sorted(i for i in audit if results[i]["hit"])
    summary["remaining"]=space-len(searched)
    summary["unsearched_fraction"]=summary["remaining"]/space
    if truth is not None:
        summary["reference"]["same_budget_random_hits"]=summary["random_hits"]
    summary.update(lock=digest(locked),plan=digest(plan),external_priors=bool(plan["priors"]))
    summary["leader_configs"]=[c.config(grid,i) for i in summary["leaders"]]
    save(folder/"scores.json",results)
    summary["scores_sha256"]=digest(results)
    save(folder/"summary.json",summary)
    memory.advance(grid,json.loads((folder/"locked.json").read_text(encoding="utf-8")),summary["lock"])
    return summary


def price_point(record):
    net,shock,dd,_,_,_,n,a,b,d=record
    return round(net,2),round(shock,2),dd*c.t.INITIAL,n,a+b+d


def saved_price(folder,runs,budget=13000,seed=509,priors=()):
    """No native executable, raw price data or coverage ledger required."""
    from . import batches
    data=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    snap=data["snapshot"]
    if (data["version"] not in fast.READABLE or data["axes"]!=json.loads(json.dumps(list(fast.GRID.items())))
            or set(snap["ids"])!=set(batches.page(fast.GRID,3,1))
            or set(data["checksums"])!=set(snap["plans"])):
        raise ValueError("incompatible_snapshot")
    return price(folder,snap,budget,seed,priors,runs,data["checksums"],data["version"])


def price(folder,snap,budget=13000,seed=509,priors=(),runs=1,checksums=None,version=fast.VERSION):
    """Chronological replay of search decisions over the verified exhaustive table."""
    if repetitions.choose_runs(runs)==0:
        return None
    labels=list(snap["plans"])
    if labels!=hp.range_of("201001","201512"):
        raise ValueError("periods")
    hashes={}
    for label,name in snap["plans"].items():
        if checksums is None:
            fast.verify_plan(label,name,snap["key"])
        hashes[label]=fast.verified(folder/label,name,len(snap["ids"]),version)["sha256"]
    if checksums is not None and hashes!=checksums:
        raise ValueError("changed_results")
    meta=dict(version=scout.VERSION,kind="price",budget=budget,priors=list(priors),
              hashes=hashes,axes=list(fast.GRID.items()),execution=False)
    root=folder/("series-"+digest(dict(meta,seed=seed,runs=runs)))
    root.mkdir(exist_ok=True)
    curves={year:repetitions.Curve() for year in ("2013","2014","2015")}
    memories={year:Memory() for year in curves}
    with ExitStack() as stack:
        tables={}
        for p in labels:
            f=stack.enter_context((folder/p/"results.bin").open("rb"))
            tables[p]=stack.enter_context(mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ))

        def series(i,periods):
            return [price_point(fast.RECORD.unpack_from(tables[p],fast.RECORD.size*i)) for p in periods]

        references={}
        def truth(year,test):
            if year not in references:
                references[year]={i for i in range(fast.TOTAL) if outcome(series(i,test))["hit"]}
            return references[year]
        for idx in range(runs):
            if len(memories["2013"].tried)==fast.TOTAL:
                break
            current=dict(meta,seed=seed+idx,first_seed=seed)
            dest=folder/("scout-"+digest(current))
            folds={}
            for year,curve in curves.items():
                train=[p for p in labels if p[:4]<year]
                test=[p for p in labels if p[:4]==year]
                def training_rows(ids):
                    return {i:evidence(series(i,train)) for i in ids}
                def evaluate(ids):
                    return {i:outcome(series(i,test)) for i in ids}
                plan=dict(current,train=train,validation=test)
                folds[year]=trial(dest/year,plan,fast.GRID,training_rows,evaluate,lambda:truth(year,test),memories[year])
                curve.add(seed+idx,dest/year,folds[year])
            save(dest/"folds.json",folds)
            save(root/f"run-{idx+1}.json",dict(folder=dest.name,seed=seed+idx,
                 metrics={k:v.rows[-1] for k,v in curves.items()}))
            print("search",idx+1,runs,flush=True)
        # Export every eligible ID, even on a cache-only replay. Never feed this
        # list or its complement to the proposal engine.
        for year,curve in curves.items():
            eligible=truth(year,[p for p in labels if p[:4]==year])
            if curve.hits!=eligible & curve.tried:
                raise ValueError("inconsistent_census")
            save(root/f"census-{year}.json",dict(eligible=sorted(eligible),
                 missed=sorted(eligible-curve.tried),space=fast.TOTAL,execution=False))
    save(root/"cumulative.json",{year:curve.rows for year,curve in curves.items()})
    if runs==1:
        save(dest/"cumulative.json",{year:curve.rows for year,curve in curves.items()})
        for year in curves:
            save(dest/f"census-{year}.json",json.loads((root/f"census-{year}.json").read_text(encoding="utf-8")))
        return dest
    return root


def mesh_windows(names,train_count):
    if not 2<=train_count<len(names) or len(names)>100:
        raise ValueError("train_validation_split")
    axes=None
    previous=None
    for name in names:
        plan=c.load_plan(name)
        src=plan["source"]
        if (plan["kind"]!="mesh" or plan["execution"] is not False
                or not src["start"]<src["end"]<=src["cutoff"]
                or previous is not None and previous>src["start"]
                or axes is not None and axes!=plan["axes"]):
            raise ValueError("incompatible_windows")
        axes=plan["axes"]
        previous=src["cutoff"]
    return dict(axes)


def mesh_points(name,ids):
    # Evaluate only frozen IDs. Reuse completed rows from previous passes.
    with closing(c.ledger(c.HOME/(name+".sqlite3"))) as db:
        result={}
        for start in range(0,len(ids),256):
            subset=ids[start:start+256]
            marks=",".join("?" for _ in subset)
            known=dict(db.execute(f"SELECT i,payload FROM results WHERE i IN ({marks})",subset))
            new=[i for i in subset if i not in known]
            if new:
                rows=c.chunk((name,new))
                with db:
                    db.executemany("INSERT OR IGNORE INTO results VALUES(?,?,?)",rows)
                known.update((i,r) for i,_,r in rows)
            for i,payload in known.items():
                r=json.loads(payload)
                filled=r["status"]=="filled"
                result[i]=(r["sum_bp"] if filled else 0.,r["stress3_bp"] if filled else 0.,
                           0.,int(filled),int(r["status"] not in ("filled","pass")
                                            or bool(r.get("excluded_horizon"))))
        return result


def mesh(names,train_count,budget,seed,priors=(),memory=None):
    grid=mesh_windows(names,train_count)
    memory=memory or Memory()
    plan=dict(previous=memory.previous,version=scout.VERSION,kind="mesh",train=names[:train_count],validation=names[train_count:],
              budget=budget,seed=seed,priors=list(priors),axes=list(grid.items()),execution=False)
    root=c.HOME/("scout-"+digest(plan))
    def evaluate(ids,windows,reduce):
        data=[mesh_points(name,ids) for name in windows]
        return {i:reduce([row[i] for row in data]) for i in ids}
    return trial(root,plan,grid,lambda ids:evaluate(ids,plan["train"],evidence),
                 lambda ids:evaluate(ids,plan["validation"],outcome),memory=memory)


def prior_ids(path,grid):
    # Explicit offline, predeclared model proposals in this grid's clock and schema.
    if path is None:
        return []
    rows=json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows,list) or len(rows)>64:
        raise ValueError("prior_limit")
    result=[]
    for x in rows:
        if (not isinstance(x,dict) or x.keys()!=grid.keys() or
                any(not any(type(x[k]) is type(v) and x[k]==v for v in grid[k]) for k in grid)):
            raise ValueError("prior_config")
        result.append(c.index(grid,x))
    return list(dict.fromkeys(result))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--budget",type=int)
    parser.add_argument("--seed",type=int,default=509)
    parser.add_argument("--priors",type=Path)
    parser.add_argument("--train-count",type=int)
    parser.add_argument("--price",type=Path)
    parser.add_argument("--runs",type=int)
    parser.add_argument("plans",nargs="*")
    args=parser.parse_args()
    if args.price is not None:
        if args.plans or args.train_count is not None:
            parser.error("--price excludes mesh plans")
    elif not args.plans or args.train_count is None:
        parser.error("--price or mesh plans with --train-count required")
    runs=repetitions.choose_runs(args.runs)
    if not runs:
        return
    if args.price is not None:
        print(saved_price(args.price,runs,13000 if args.budget is None else args.budget,
                          args.seed,prior_ids(args.priors,fast.GRID)))
        return
    grid=mesh_windows(args.plans,args.train_count)
    priors=prior_ids(args.priors,grid)
    curve=repetitions.Curve()
    folders=[]
    memory=Memory()
    for idx in range(runs):
        if len(memory.tried)==c.size(grid):
            break
        result=mesh(args.plans,args.train_count,2000 if args.budget is None else args.budget,
                    args.seed+idx,priors,memory)
        folder=c.HOME/("scout-"+result["plan"])
        folders.append(folder.name)
        curve.add(args.seed+idx,folder,result)
        print("search",idx+1,runs,flush=True)
    root=c.HOME/("series-"+digest(folders))
    root.mkdir(exist_ok=True)
    save(root/"cumulative.json",dict(folders=folders,metrics=curve.rows))
    save(root/"observed.json",dict(main=sorted(curve.hits),
         additional=sorted(curve.additional-curve.hits),execution=False))
    print(root)


if __name__=="__main__":
    main()
