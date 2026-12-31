"""Offline paired interventions. Future-informed diagnostics never enter the primary study."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from . import fundamentals as fund, activity_study as study, activity_replay as replay
from .activity_policy import Rule
from . import macro_analysis as analysis
from .contracts import require
from .journal import canonical

AXES = analysis.AXES
TOTAL = prod(AXES.values())
ACCURACY = analysis.ACCURACY
FUTURE = ("inverse","oracle",*(f"accuracy_{p}" for p in ACCURACY))
CAUSAL = ("random","persistent","delayed","stale","missing_currency","missed_event",
          "conflict","flip","overconfident_flip","uncertain","event_only","no_event","no_direction_signal")


def levels(index):
    require(type(index) is int and 0<=index<TOTAL,"grid_index")
    values = {}
    for name,n in AXES.items():
        index,i = divmod(index,n)
        values[name] = i/(n-1)
    return values


def uniform(*keys):
    return int.from_bytes(sha256(canonical(keys).encode()).digest()[:8],"big")/2**64


def synthetic(name,symbol,at,seed,target=None):
    """Interventions use one code path. Simulated inputs are illegal in forward validation."""
    a,b=symbol[:3],symbol[3:]
    block=at//14400
    start=block*14400
    age=0
    span=7200
    if name in FUTURE:
        if target is None:
            return None
        p=1 if name=="oracle" else 0 if name=="inverse" else int(name.split("_")[1])/100
        # Same draw across precision tiers, errors clustered by pair and H4.
        d=target if uniform(seed,block,symbol,"hit")<p else -target
        x,y=[fund.leg(direction=v,pressure=v,confidence=.8) for v in (d,-d)]
    elif name.startswith("grid_"):
        v=levels(int(name[5:]))
        d=2*v["direction"]-1
        age=int(6900*v["age"])
        x,y=[fund.leg(direction=(s>0)-(s<0),pressure=s,confidence=v["confidence"],
                      duration_min=30+690*v["duration"],uncertainty=v["uncertainty"],
                      importance=v["importance"],pivot=v["pivot"],velocity=k*(v["velocity"]-.5))
             for k,s in ((1,d),(-1,-d))]
    else:
        require(name in CAUSAL,"scenario")
        if name=="delayed":
            block-=1
            age=3600
        if name=="stale":
            age=7500
        event=uniform(seed,block//2,"event")<.25
        if name=="missed_event" and event:
            return None
        def currency(c):
            if name=="random":
                d=2*uniform(seed,at,c)-1
            else:
                beta=1 if c in ("AUD","NZD","MXN","CAD") else -1 if c in ("JPY","CHF") else 0
                d=(uniform(seed,block//12,c)-.5)*1.1+(uniform(seed,block,c)-.5)*.4
                d+=beta*(uniform(seed,block//3,"common")-.5)*.5
            if name=="missing_currency" and c==fund.CURRENCIES[(block//6+seed)%9]:
                return fund.leg()
            if name in ("flip","overconfident_flip") and block%4<2:
                d=-d
            if name in ("event_only","no_direction_signal"):
                d=0
            risk=0 if name=="no_event" else float(event)
            return fund.leg(direction=(d>0)-(d<0),pressure=d,confidence=.99 if name=="overconfident_flip" else .75,
                            importance=risk,uncertainty=.9 if name=="uncertain" else .1,
                            conflict=1 if name=="conflict" else 0,h4=-d if name=="conflict" else d,
                            pivot=0 if name in ("event_only","no_event") else risk*.6)
        x,y=currency(a),currency(b)
    when=at-age
    # Only refresh the identifier on a new information block, not every bar.
    ident=fund.digest([seed,name,at if name=="random" or name in FUTURE else start,symbol,x,y])
    record=dict(version=fund.VERSION,id="macro:"+ident,at=when,as_of=when,valid_until=when+span,
                origin=fund.ORACLE if name in FUTURE else fund.SIMULATED,
                model_id=0,prompt=0,legs={a:x,b:y})
    return fund.pair(record,symbol,at)


def future_direction(rows,at,end):
    """Diagnostic only. H4 mid change, 241 consecutive completed M1 bars, same phase."""
    if at+14400>end:
        return None
    i=int(rows["t"].searchsorted(at-60))
    window=rows[i:i+241]
    if len(window)!=241 or any(int(t)!=at-60+j*60 for j,t in enumerate(window["t"])):
        return None
    first,last=window[0],window[-1]
    diff=float((last["bc"]+last["ac"])-(first["bc"]+first["ac"]))
    if not fund.finite(diff) or not diff:
        return None
    return 1 if diff>0 else -1


def intervene(steps,name,seed,targets):
    counts=Counter()
    result=[]
    for at,terminal,menus,paths in steps:
        pairs={}
        symbols=sorted({x.ev.route.symbol for x in menus["full"]})
        for s in symbols:
            counts["observations"]+=1
            label=targets.get((s,at)) if name in FUTURE else None
            m=synthetic(name,s,at,seed,label)
            if m:
                view=fund.evaluate(m,s,at,offline=True)
                if view:
                    pairs[s]=m
                    counts["known"]+=1
                    if label:
                        counts["correct"]+=int(label*view["pressure"]>0)
                        counts["labelled"]+=1
        key=fund.digest([m["id"] for m in pairs.values()])
        result.append((at,terminal,dict(menus,macro=dict(id=key,pairs=pairs) if pairs else None),paths))
    return result,counts


def compare(base,changed,trace,other):
    """Counts refer to paired episodes unless the name explicitly identifies actions or fills."""
    c=Counter(episodes=1,unfilled=changed["counts"].get("unfilled",0),
              base_unfilled=base["counts"].get("unfilled",0),
              unfilled_episodes=int(bool(changed["counts"].get("unfilled"))),
              base_unresolved=int(base["net"] is None),trial_unresolved=int(changed["net"] is None))
    if base["net"] is None or changed["net"] is None:
        c["unresolved"]=1
        return c
    x,y=base["net"],changed["net"]
    delta=y-x
    c["dd_delta"]=changed.get("dd",0)-base.get("dd",0)
    c.update(paired=1,improved=int(y>x),worse=int(y<x),equal=int(y==x),
             base_net=x,net=y,delta=delta,fees=changed["fees"],fee_delta=changed["fees"]-base["fees"],
             loss_avoided=int(x<0<=y),loss_widened=int(y<x<0),loss_reduced=int(x<y<0),
             lost_opportunity=int(x>0 and not changed["entries"]),
             profit_increase=int(y>x>0),profit_decrease=int(0<=y<x),profit_to_loss=int(y<0<x),
             new_profit=int(not base["entries"] and y>0),new_loss=int(not base["entries"] and y<0),
             waits_without_entry=int(not changed["entries"] and any(a[0]=="wait" for a in other)),
             passes=changed["counts"].get("pass_decisions",0),waits=changed["counts"].get("wait_decisions",0),
             base_passes=base["counts"].get("pass_decisions",0),base_waits=base["counts"].get("wait_decisions",0),
             entries=changed["entries"],base_entries=base["entries"],exits=len(changed["exits"]),
             wins=sum(r[3]>0 for r in changed["exits"]),minutes=sum(r[6] for r in changed["exits"]),
             exposure=changed["exposure"],unchanged_path=int(trace==other))
    for a,b in zip(trace,other):
        c["actions_equal" if a==b else "actions_changed"]+=1
        if a[1] and a[1]==b[1] and a[2] and a[2]==-b[2]:
            c["direction_reversed"]+=1
    return c


def accumulate(stats,key,base,trial,trace,other,coverage):
    c=stats[key]
    c.update(compare(base,trial,trace,other))
    c.update(coverage)
    for field,value in trial["counts"].items():
        if field.startswith(("center_","timing_","phase_")):
            c[field] += value
    if base["net"] is not None and trial["net"] is not None:
        c["max_episode_dd"]=max(c["max_episode_dd"],trial["dd"])
        c["base_max_episode_dd"]=max(c["base_max_episode_dd"],base["dd"])


def experiment(steps,cfg,names,rules,seed,targets):
    stats=defaultdict(Counter)
    # Same candidate clock and trading assumptions. No recorded macro is consulted here.
    clean=[(t,last,dict(m,macro=None),paths) for t,last,m,paths in steps]
    controls={}
    for r in rules:
        trace=[]
        controls[r.name]=(replay.play(clean,r,cfg,{},trace=trace),trace)
    for name in names:
        trial,coverage=intervene(clean,name,seed,targets)
        for r in rules:
            base,trace=controls[r.name]
            other=[]
            book=replay.play(trial,r,cfg,{},trace=other)
            accumulate(stats,(name,r.name),base,book,trace,other,coverage)
    return stats


def combine(target,source):
    for key,values in source.items():
        counter=target[key]
        for field,value in values.items():
            if field.endswith("max_episode_dd"):
                counter[field]=max(counter[field],value)
            else:
                counter[field]+=value


def report(values):
    c=dict(values)
    for field,total,n in (("mean_delta","delta","paired"),("win_rate","wins","exits"),
                          ("mean_minutes","minutes","exits"),("realized_accuracy","correct","labelled"),
                          ("net_per_exposure","net","exposure")):
        c[field]=c.get(total,0)/c[n] if c.get(n) else None
    return c


def shard(args):
    home,work,cfg,phase,k,model,files=args
    settings=cfg["experiment"]
    names=settings["names"]
    rules=[Rule(**r) for r in cfg["rules"] if r["name"] in settings["policies"]]
    end=study.mt.utc_time(study.mt.period_range(cfg["months"][phase][-1])[1])
    totals=defaultdict(Counter)
    blocks=defaultdict(Counter)
    contrasts=analysis.columns(settings["factorial"]) if settings["factorial"] else {}
    starts=[]
    for meta,steps,_,_,tape in study.cases(home,work,None,phase,k,cfg,model,{},files):
        starts.append(meta["start"])
        if settings["pair"]:
            steps=[(at,last,dict(m,full=[x for x in m["full"] if x.ev.route.symbol==settings["pair"]]),paths)
                   for at,last,m,paths in steps]
        labels={}
        if any(n in FUTURE for n in names):
            for at,_,menus,_ in steps:
                for s in {x.ev.route.symbol for x in menus["full"]}:
                    labels[s,at]=future_direction(tape[s],at,end)
        samples=[]
        for seed in settings["seeds"]:
            rows=experiment(steps,cfg,names,rules,seed,labels)
            combine(totals,{(seed,*key):v for key,v in rows.items()})
            samples.append(rows)
        week=(meta["start"]+3*86400)//604800
        analysis.observe(blocks,week,analysis.contexts(steps),samples,settings,contrasts)
    return phase,starts,totals,blocks


def design(rounds,mode,offset,count,seeds,pair=None):
    require(mode in ("stress","diagnostic","grid","screen","factorial") and 1<=seeds<=100,"experiment")
    require(0<=offset<TOTAL and 1<=count<=512 and offset+count<=TOTAL,"grid_bounds")
    factors={}
    if mode in ("screen","factorial"):
        require(seeds==1,"deterministic_design")
        factors=analysis.factorial(mode=="factorial")
        names=list(factors)
    elif mode=="grid":
        # A coprime stride permutes the full space without replacement across chunks.
        names=[f"grid_{i*104729%TOTAL}" for i in range(offset,offset+count)]
        require(seeds==1,"deterministic_grid")
    else:
        names=list(FUTURE if mode=="diagnostic" else CAUSAL)
    policies=[r.name for r in study.pol.designs(rounds) if r.name.startswith("search") or
              r.name in ("full","macro_emphasis","conflict_wait","conflict_fade","no_size","no_exit",
                         "fixed_H4","fixed_D1","fixed_H1","no_timing")]
    policies+=list(p for p in analysis.ARMS if p not in policies)
    return dict(mode=mode,names=names,policies=policies,seeds=list(range(seeds)),pair=pair,
                factorial=factors,arms=list(analysis.ARMS),min_weeks=analysis.MIN_WEEKS,
                min_episodes=analysis.MIN_EPISODES,analysis_version=1,
                future_labels=mode=="diagnostic",baseline="same_policy_without_macro",promotable=False)


def run(home,parent,quotes,note,rounds,workers,mode,offset,count,seeds,pair=None):
    cfg=dict(study.plan(home,parent,quotes,note,rounds))
    require(pair is None or all(pair in cfg["symbols"][p] for p in study.prior.PHASES),"pair_coverage")
    cfg["experiment"]=design(rounds,mode,offset,count,seeds,pair)
    cfg["rules"]=[*cfg["rules"],asdict(Rule("macro_ignore",macro_weight=0)),
                  asdict(Rule("macro_reduced",macro_weight=.1)),asdict(Rule("macro_contrary"))]
    key=fund.digest(cfg)
    root=home/"macro-experiments"/mode/key
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/"plan.json"
    if not manifest.exists():
        with manifest.open("xb") as f:
            f.write(canonical(cfg).encode())
    study.op.verify(manifest,key)
    dest=root/"report.json"
    require(not dest.exists(),"already_completed")
    path=home/"episodes"/parent/"result"/"summary.json"
    study.op.verify(path,cfg["summary"])
    parent_result=study.book.read(path)
    results={}
    reports={}
    frozen=None
    with TemporaryDirectory(dir=root) as tmp:
        work=Path(tmp)
        model,_=study.prepare(home,cfg,work,workers)
        with ProcessPoolExecutor(workers) as pool:
            for phase in study.prior.PHASES:
                stats=defaultdict(Counter)
                blocks=defaultdict(Counter)
                if phase=="validation":
                    require(frozen is not None,"missing_frozen_rules")
                seen=set()
                jobs=((home,work,cfg,phase,k,{} if phase=="training" else model,parent_result["files"])
                      for k in range(study.parent.SHARDS))
                for i,(_,starts,part,summary) in enumerate(pool.map(shard,jobs),1):
                    require(not seen.intersection(starts) and len(set(starts))==len(starts),"duplicate_episode")
                    seen.update(starts)
                    combine(stats,part)
                    combine(blocks,summary)
                    print(phase,i,study.parent.SHARDS,flush=True)
                require(len(seen)==parent_result["phases"][phase]["counts"]["episodes"],"coverage")
                results[phase]=[dict(seed=s,scenario=n,policy=p,**report(c)) for (s,n,p),c in sorted(stats.items())]
                reports[phase]=analysis.summarize(blocks)
                if phase=="tuning":
                    frozen=analysis.decide(reports[phase])
    packet=analysis.handoff(key,cfg["experiment"],reports,frozen)
    result=dict(plan=key,phases=results,experiment=cfg["experiment"],analysis=reports,
                codex=packet,**study.lab.SAFE)
    with dest.open("xb") as f:
        f.write(canonical(result).encode())
    require(canonical(study.book.read(dest))==canonical(result),"report")
    with (root/"codex.json").open("xb") as f:
        f.write(canonical(packet).encode())
    with (root/"manifest.json").open("xb") as f:
        f.write(canonical({"plan":key,"report":study.d.digest_file(dest),"codex":fund.digest(packet)}).encode())
    verify(root)
    return key


def verify(root):
    manifest=study.book.read(root/"manifest.json")
    require(manifest["plan"]==root.name,"plan_id")
    for name,key in (("plan","plan"),("report","report"),("codex","codex")):
        study.op.verify(root/(name+".json"),manifest[key])
    report=study.book.read(root/"report.json")
    cfg=study.book.read(root/"plan.json")
    settings=cfg["experiment"]
    require(report["plan"]==root.name and report["experiment"]==settings and
            settings["mode"]==root.parent.name and settings["promotable"] is False and
            settings["future_labels"]==(settings["mode"]=="diagnostic") and
            all(obj[k] is False for obj in (cfg,report) for k in study.lab.SAFE),"experiment")
    reports=report["analysis"]
    packet=analysis.handoff(root.name,settings,reports,analysis.decide(reports["tuning"]))
    require(packet==report["codex"]==study.book.read(root/"codex.json"),"attribution")
    return packet


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for field in ("parent","quotes","note"):
        cli.add_argument(field)
    cli.add_argument("--mode",choices=("stress","diagnostic","grid","screen","factorial"),required=True)
    cli.add_argument("--pair")
    cli.add_argument("--rounds",type=int,default=36)
    cli.add_argument("--workers",type=int,choices=range(1,11),default=4)
    cli.add_argument("--offset",type=int,default=0)
    cli.add_argument("--count",type=int,default=32)
    cli.add_argument("--seeds",type=int,default=1)
    print(run(study.d.c.HOME,**vars(cli.parse_args())),flush=True)
