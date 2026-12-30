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
    return dict(primary=primary,checks=checks,proposals=proposals,execution=False,dispatch=False)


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
        if status!="filled" or not settled or settled>now or net is None or stress is None:
            stats[status if status!="filled" else "unresolved"]+=1
            continue
        if h!=last:
            last=h
            fs=link.features(market,h)
            snapshot=market_state.snapshot(h,fs)
        leg=json.loads(raw)[0]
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
            if any(any(f.get(k) is None for k in rule) for rule,_ in conditions):
                stats["unsupported_inputs"]+=1
                continue
            actions={a for rule,a in conditions if m.matches(rule,f)}
            weight=0 if "stop" in actions or "use" not in actions else .5 if "reduce" in actions else 1.
            result[i].update(n=1,used=int(weight>0),base=net,filtered=weight*net,
                             stress=weight*stress,delta=(weight-1)*net)
    return dict(state="rule_shadow_only",after=after,by_candidate=dict(result),
                incompatible=excluded,coverage=stats,execution=False,dispatch=False)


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
