"""Counterexamples and an offline prospective check. Never publishes a policy."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import sqlite3
import time

from . import meta_models as m, research_link as link


def review(folder,settings,summary):
    from .dynamic_l2 import digest_file
    study=summary.get("meta")
    if ("meta" in settings)!=(study is not None):
        raise ValueError("missing_meta")
    if not study:
        return None
    if study["trace"]!=digest_file(folder/"meta.jsonl.gz") or study["execution"] is not False:
        raise ValueError("changed_meta")
    primary=study["primary"]
    a=study["accounts"][primary]
    checks=[]
    if not a["counts"].get("filled"):
        checks.append("no_exposure")
    if a["counts"].get("missing"):
        checks.append("incomplete_path")
    if not a["lower_daily"] or a["lower_daily"]<=0:
        checks.append("multiple_testing_or_sparse")
    if min(a["without_best_day"],a["stress3_jpy"],*a["without_currency"].values())<=.005:
        checks.append("cost_day_or_currency_dependence")
    if any(r["net"]<=0 for r in a["segments"].values()):
        checks.append("unstable_segment")
    for k in ("pass","ensemble","random","fixed"):
        r=study["advantage"].get(k)
        if not r or min(r.values())<=.005:
            checks.append("not_better_than_"+k)
    if not study["tuning"]:
        checks.append("management_not_tuned")
    for problem in ("late_start","early_stop","late_stop","late_restart","allocation","ranking","rapid_switch"):
        if a["diagnostics"].get(problem):
            checks.append(problem)
    # Include a falsifiable next question for each discovered failure mode.
    proposals=[]
    for kind,examples in study["cases"].items():
        for row in examples[:2]:
            f=row["facts"]
            when={k:f[k] for k in ("regime","session","volume","strength") if f.get(k) is not None}
            proposals.append(dict(parent=summary["hypothesis"],source=summary["plan"],at=row["at"],
                reason=kind,rule=dict(id=row["id"],when=when,action="stop" if row["net"]<0 else "use"),
                reject_if="No positive paired out-of-period net uplift under normal and stress costs",
                counterexample="Repeat without the strongest day and related currency; test the opposite action"))
    selectors={}
    for name in ("adaptive","discovered"):
        if name not in study["accounts"]:
            continue
        item=study["accounts"][name]
        old=study["accounts"]["combined"]
        comparable=not any(a["counts"].get("missing") for a in (item,old))
        selectors[name]=dict(selection=item["selection"],comparable=comparable,
            net_delta=item["modeled_jpy"]-old["modeled_jpy"] if comparable else None,
            stress_delta=item["stress3_jpy"]-old["stress3_jpy"] if comparable else None,
            diagnostics=item["diagnostics"],source=settings["meta"].get("discovery")
            if name=="discovered" else None)
    return dict(primary=primary,checks=checks,proposals=proposals,selectors=selectors,
                execution=False,dispatch=False)


def prospective(folder,settings,summary,db,market,now):
    study=summary["meta"]
    after=settings["meta"]["forward_after"]
    if after is None:
        return dict(state="not_requested",execution=False)
    if after<=study["completed_at"] or after<=int((folder/"summary.json").stat().st_mtime):
        return dict(state="late_freeze",execution=False)
    # Forward link records an M1-only universe. Never invent missing MT4,
    # activity or hour-session filters, nor silently approximate incompatible IDs.
    keys=defaultdict(list)
    excluded=[]
    for i,cfg in settings["candidates"]:
        if cfg["frames"]!="control" or "volume_tf" in cfg or cfg["session"]!=-1:
            excluded.append(i)
            continue
        try:
            key=link.identity(tuple(cfg[k] for k in link.lab.GRID))
        except ValueError:
            excluded.append(i)
            continue
        keys[key].append(i)
    market_state=m.Market()
    result=defaultdict(Counter)
    individual=defaultdict(Counter)
    rules=settings["meta"]["rules"]
    stats=Counter()
    last=None
    for h,key,raw,status,net,stress,settled,known in db.execute("""
        SELECT p.hour,p.id,p.legs,p.status,p.net,p.stress,p.settled,w.known
        FROM paths p JOIN windows w USING(hour) JOIN strategies s ON s.id=p.id
        WHERE p.hour>=? AND p.hour+3600<=? AND s.registered<p.hour
          AND w.state='recorded' AND w.known>=p.hour AND w.known<p.hour+55
        ORDER BY p.hour,p.id""",(after,now)):
        if key not in keys:
            continue
        if status!="filled" or not settled or not known<=settled<=now or net is None or stress is None:
            stats[status if status!="filled" else "unresolved"]+=1
            continue
        if h!=last:
            last=h
            fs=link.features(market,h)
            snapshot=market_state.snapshot(h,fs)
        legs=json.loads(raw)
        if not legs:
            stats["missing"]+=1
            continue
        leg=legs[0]
        s=leg["symbol"]
        if s not in snapshot:
            stats["missing"]+=1
            continue
        f=dict(snapshot[s],side=leg["direction"])
        f["strength"]=None if f["relative"] is None else m.t.sign(f["relative"]*f["side"])
        for i in keys[key]:
            conditions=[(r["when"],r["action"]) for r in rules if r["id"]==i]
            conditions.extend((r["when"],"use" if r["score"]>0 else "stop")
                              for r in study["rules"].get(str(i),[]))
            if not conditions:
                stats["no_rule"]+=1
                continue
            supported=[(rule,a) for rule,a in conditions if all(f.get(k) is not None for k in rule)]
            stats["unsupported_inputs"]+=len(conditions)-len(supported)
            # Evaluate each fully observed hypothesis apart from the combined filter.
            for j,(rule,action) in enumerate(conditions):
                if any(f.get(k) is None for k in rule):
                    continue
                hit=m.matches(rule,f)
                w=float(hit) if action=="use" else (0. if action=="stop" else .5) if hit else 1.
                individual[f"{i}/{j}"].update(n=1,hits=int(hit),net=net*w,delta=net*(w-1),
                                              stress_delta=stress*(w-1))
            actions={a for rule,a in supported if m.matches(rule,f)}
            if len(supported)!=len(conditions):
                stats["partial_rules"]+=1
                continue
            allow=not any(a=="use" for _,a in supported) or "use" in actions
            weight=0 if "stop" in actions or not allow else .5 if "reduce" in actions else 1.
            result[i].update(n=1,used=int(weight>0),base=net,filtered=weight*net,
                             stress=weight*stress,delta=(weight-1)*net)
    return dict(state="rule_shadow_only",after=after,by_candidate=dict(result),
                individual=dict(individual),incompatible=excluded,coverage=stats,execution=False,dispatch=False)


def forward_check(folder,summary,path):
    settings=json.loads((folder.parent/"plan.json").read_bytes())
    market=path.resolve().with_name("market-observations.sqlite3")
    if not market.is_file():
        return dict(state="no_market",execution=False)
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db, \
            closing(sqlite3.connect(market.as_uri()+"?mode=ro",uri=True)) as quotes:
        db.execute("BEGIN")
        quotes.execute("BEGIN")
        return prospective(folder,settings,summary,db,quotes,time.time())

def archived_hypotheses(folder,summary,limit=512):
    """Mine *already used* dynamic-2 observations as new research leads only."""
    import gzip
    from random import Random
    from .dynamic_l2 import digest_file
    trace=folder/"decisions.jsonl.gz"
    if summary["trace"]!=digest_file(trace):
        raise ValueError("changed_dynamic_result")
    seen=Counter()
    samples=defaultdict(list)
    rng=Random(summary["plan"])
    missing=Counter()
    last=None
    with gzip.open(trace,"rt",encoding="utf8") as stream:
        for line in stream:
            row=json.loads(line)
            at=row["at"]
            if last is not None and at-last<3600:
                raise ValueError("overlap")
            last=at
            for name,r in row["shadow"].items():
                if r["status"]!="filled":
                    missing[r["status"]]+=1
                    continue
                info=row["scores"][name]
                regime,session,strength,volume=info["state"]
                # Legacy strength uses the proposal side, not the execution side.
                terms=info.get("forecast",{}).get("terms",{})
                facts=dict(regime=int(regime=="trend"),session=session,
                           weekday=(m.mt.broker_time(at)//86400+3)%7,
                           hour=m.mt.broker_time(at)//3600%24)
                if strength is not None and "book" in terms:
                    facts["strength"]=-strength if terms["book"].endswith("fade") else strength
                i=int(name)
                seen[i]+=1
                item=at,facts,r["stress_bp"]
                if len(samples[i])<limit:
                    samples[i].append(item)
                else:
                    j=rng.randrange(seen[i])
                    if j<limit:
                        samples[i][j]=item
    rules,n=m.discover(samples,10,2)
    leads=[dict(id=i,when=r["when"],action="use" if r["score"]>0 else "stop")
           for i,items in rules.items() for r in items]
    return dict(plan=summary["plan"],hypothesis=summary["hypothesis"],rules=rules,proposals=leads,
                rule_tests=n,observed=seen,unresolved=missing,used_period=True,independent=False,
                label="legacy_stress_bp",execution=False,dispatch=False)


def combine(folders):
    """Pool management shards only, selecting exclusively on pre-validation records."""
    from .codex_research import dynamic_review, read
    from .meta_policy import GRID_SIZE
    base=None
    used=set()
    scores={}
    accounts={}
    plans=[]
    for folder in folders:
        summary=dynamic_review(folder)["summary"]
        report=summary.get("meta")
        if not report or not report["tuning"]:
            raise ValueError("need_tuning")
        plan=read(folder.parent/"plan.json")
        params=plan.pop("management")
        for key in ("grid","offset"):
            plan["meta"].pop(key)
            plan["spec"]["meta"].pop(key,None)
        signature=(plan,report["rules"],report["training"])
        if base is None:
            base=signature
        if signature!=base:
            raise ValueError("incompatible_shards")
        grid={k for k in params if k.startswith("grid_")}
        if not grid or used & grid:
            raise ValueError("duplicate_shard")
        used.update(grid)
        plans.append(summary["plan"])
        for k,v in report["tuning"]["scores"].items():
            if k in scores and scores[k]!=v:
                raise ValueError("inconsistent_tuning")
            scores[k]=v
        for k,v in report["accounts"].items():
            if k in accounts and accounts[k]!=v:
                raise ValueError("inconsistent_control")
            accounts[k]=v
    if len(plans)<2:
        raise ValueError("need_shards")
    choice=min(scores,key=lambda k:(-scores[k],k),default="pass")
    return dict(plans=plans,selected=choice,grid=len(used),complete=len(used)==GRID_SIZE,
                validation=accounts[choice],controls={k:accounts[k] for k in ("ensemble","fixed","pass","random")},
                execution=False,dispatch=False,independent=False)

