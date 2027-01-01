"""Local, sealed comparisons of swing actions on archived currency episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from heapq import merge
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from . import activity_study as study, activity_replay as replay, allocation, macro_lab
from . import action_options as options, action_paths as paths, action_policy as policy
from . import action_report as report
from .contracts import require

VERSION = "actions-1"
SAFE = dict(study.lab.SAFE,promotable=False)
PHASES = study.prior.PHASES
encode, digest = study.d.encode, study.d.digest_file


def plan(home,parent,quotes,note,rounds,seed,archive,scenario):
    require(scenario is None or scenario in macro_lab.CAUSAL and archive is None, "source")
    require(type(seed) is int and 0<=seed<2**31, "seed")
    designs = policy.designs(rounds,seed)
    cfg = study.plan(home,parent,quotes,note,rounds,archive)
    src = "observed" if archive else "simulated" if scenario else "unavailable"
    base = home/"episodes"/parent/"result"/"summary.json"
    study.op.verify(base,cfg["summary"])
    phases = study.book.read(base)["phases"]
    expected = {p:phases[p]["counts"]["episodes"] for p in PHASES}
    # Existing history has already been used in exploratory studies.
    return dict(cfg,version=VERSION,source=src,scenario=scenario,seed=seed,
                designs=designs,primary="tuning_choice",rules=list(options.ARMS),
                min_episodes=policy.MINIMUM,window=policy.WINDOW,limits=allocation.LIMITS,
                controls=[*policy.CONTROLS,"incumbent"],expected=expected,
                unused_validation=None,validation_reused=True,promotable=False,
                fee_model="bid_ask_plus_friction_switch_no_swap",latency_seconds=60,
                metric="net_less_drawdown",stress_multiplier=3)


def baseline(steps,cfg):
    b = replay.play(steps,options.RULE,cfg,{})
    return dict(net=b["net"],entries=b["entries"],cost=b["fees"],dd=b["dd"],
                peak=b["peak"],floor=b["floor"],minutes=b["counts"]["minutes"],
                exposure=b["exposure"],overrun=bool(b["counts"]["overrun"]),
                reason=b["censor"] or "incumbent",
                trades=[dict(net=x[3],reason=x[2]) for x in b["exits"]])


def shard(job):
    home,work,cfg,phase,k,model,files = job
    target = work/f"{phase}-{k}.gz"
    with gzip.open(target,"wb",1) as out:
        for meta,steps,_,_,tape in study.cases(home,work,None,phase,k,cfg,model,{},files):
            require(steps and steps[0][0]==meta["start"], "episode")
            if cfg["scenario"]:
                steps,_ = macro_lab.intervene(steps,cfg["scenario"],cfg["seed"],{})
            panels = options.snapshots(steps,tape)
            obs = paths.experiment(steps,panels,cfg)
            study.prior.write(out,(meta,steps[-1][0]+900,obs,baseline(steps,cfg)))
    return target


def summarize(rows,phase,cfg,memory,out=None):
    totals = report.Report(cfg,memory)
    last = None
    for record in rows:
        meta,end,obs,base = record[:4]
        require((last is None or meta["start"]>=last) and meta["start"]<end, "overlap")
        last = end
        if out is None:
            require(all("estimates" in o for o in obs),"missing_estimates")
        picks = totals.record(meta,obs,base)
        if out is None:
            require(encode(record[4])==encode(picks), "changed_decision")
        else:
            study.prior.write(out,(meta,end,obs,base,picks))
        # All counterfactuals, even suspended strategies, contribute only after closure.
        if phase=="training":
            memory.learn(obs)
    require(totals.counts["episodes"]==cfg["expected"][phase]>0,"episode_count")
    return totals.summary()


def save(path,obj):
    with path.open("xb") as f:
        f.write(encode(obj))


def run(home,parent,quotes,note,rounds,workers=4,seed=711,archive=None,scenario=None):
    require(type(workers) is int and 1<=workers<=10,"workers")
    cfg = plan(home,parent,quotes,note,rounds,seed,archive,scenario)
    key = sha256(encode(cfg)).hexdigest()
    root = home/"action-study"/key
    root.mkdir(exist_ok=True,parents=True)
    manifest = root/"plan.json"
    if not manifest.exists():
        save(manifest,cfg)
    study.op.verify(manifest,key)
    require(not (root/"result").exists(),"already_completed")
    try:
        compute(home,root,cfg,workers)
        packet = review(home,key)
    except Exception as exc:
        study.book.append(home/"codex","failure",dict(evidence=key,reason=type(exc).__name__,
                          next="Inspect local diagnostics and preserve failed evidence."),note)
        raise
    study.book.append(home/"codex","result",dict(evidence=key,
        finding=encode(dict(policy=packet["policy"],vs=packet["vs"])).decode(),
        limitations="Reused periods, candidate clock of parent, no financing or depth.",
        decision="Exploratory only. No execution or promotion.",
        next=" ".join(packet["questions"])),note)
    return key


def compute(home,root,cfg,workers):
    src = home/"episodes"/cfg["parent"]/"result"/"summary.json"
    study.op.verify(src,cfg["summary"])
    source = study.book.read(src)
    memory = policy.Memory()
    reports = {}
    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        dest = work/"result"
        dest.mkdir()
        model,_ = study.prepare(home,cfg,work,workers)
        with ProcessPoolExecutor(workers) as pool:
            for phase in PHASES:
                jobs = [(home,work,cfg,phase,k,{} if phase=="training" else model,source["files"])
                        for k in range(study.parent.SHARDS)]
                shards = list(pool.map(shard,jobs))
                data = merge(*(study.op.records(f) for f in shards),key=lambda r:r[0]["start"])
                with gzip.open(dest/(phase+".gz"),"wb",1) as out:
                    reports[phase] = summarize(data,phase,cfg,memory,out)
                if phase=="tuning":
                    winner = report.nominate(reports[phase])
                    save(dest/"choice.json",dict(policy=winner))
                print("completed",phase,flush=True)
        packet = report.handoff(root.name,cfg,reports,winner)
        save(dest/"codex.json",packet)
        save(dest/"summary.json",dict(plan=root.name,reports=reports,
                                      transitions=memory.transitions,**SAFE))
        save(dest/"manifest.json",{f.name:digest(f) for f in dest.iterdir()})
        dest.rename(root/"result")


def review(home,key):
    root = home/"action-study"/study.lab.key(key)
    study.op.verify(root/"plan.json",key)
    cfg = study.book.read(root/"plan.json")
    dest = root/"result"
    files = study.book.read(dest/"manifest.json")
    require(set(files)=={*(p+".gz" for p in PHASES),"choice.json","codex.json","summary.json"},
            "files")
    for name,code in files.items():
        study.op.verify(dest/name,code)
    summary = study.book.read(dest/"summary.json")
    packet = study.book.read(dest/"codex.json")
    require(cfg["version"]==VERSION and summary["plan"]==key and
            all(x[k] is False for x in (cfg,summary,packet) for k in SAFE), "unsafe")
    memory = policy.Memory()
    reports = {p:summarize(study.op.records(dest/(p+".gz")),p,cfg,memory) for p in PHASES}
    winner = report.nominate(reports["tuning"])
    require(summary["reports"]==reports and memory.transitions==summary["transitions"]
            and study.book.read(dest/"choice.json")==dict(policy=winner)
            and packet==report.handoff(key,cfg,reports,winner),"recount")
    return packet


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command",required=True)
    begin = commands.add_parser("run")
    for name in ("parent","quotes","note"):
        begin.add_argument(name)
    begin.add_argument("--rounds",type=int,required=True)
    begin.add_argument("--workers",type=int,choices=range(1,11),default=4)
    begin.add_argument("--seed",type=int,default=711)
    sources = begin.add_mutually_exclusive_group()
    sources.add_argument("--archive",type=Path)
    sources.add_argument("--scenario",choices=macro_lab.CAUSAL)
    commands.add_parser("review").add_argument("key")
    args = vars(cli.parse_args())
    if args.pop("command")=="run":
        print(run(study.d.c.HOME,**args))
    else:
        print(encode(review(study.d.c.HOME,**args)).decode())


if __name__=="__main__":
    main()
