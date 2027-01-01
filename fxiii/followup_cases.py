"""Append-only second-pass work. No model invocation, order or notification hooks."""
from datetime import datetime, timezone
from uuid import uuid4

from . import cycle_portfolio as portfolio
from .contracts import finite, require
from .cycle_design import SAFETY, digest, encode, exact, narrative


def verify_refs(items,refs,minimum):
    require(isinstance(refs,list) and minimum <= len(refs) <= 64
            and all(isinstance(k,str) and k in items for k in refs)
            and len(set(refs)) == len(refs),"references")


def issue(items, data):
    exact(data,"kind refs question")
    require(data["kind"] in portfolio.TAGS, "issue_kind")
    narrative(data,"question")
    verify_refs(items,data["refs"],0 if data["kind"] == "gap" else 1)
    return dict(id=uuid4().hex,state="open",**data)


def task(items, data):
    exact(data,"mode refs")
    mode = data["mode"]
    require(mode in ("blind","refute","synthesis"),"mode")
    refs = data["refs"]
    verify_refs(items,refs,2 if mode == "synthesis" else 1)
    if mode == "blind":
        require(len(refs) == 1, "single_blind_question")
    return dict(id=uuid4().hex,state="draft",source=digest([items[k] for k in refs]),**data)


def linked(case,items):
    return {f"T{i}":items[k] for i,k in enumerate(case["refs"],1)}


def freeze(case,items,data):
    require(case["state"] == "draft","already_frozen")
    exact(data,"researcher proposals")
    portfolio.profile(data["researcher"],"max")
    proposals = data["proposals"]
    require(isinstance(proposals,dict) and set(proposals) == set(linked(case,items)), "proposals")
    for p in proposals.values():
        exact(p,"claim reason reject_if direction min_effect min_obs")
        narrative(p,"claim reason reject_if")
        require(type(p["direction"]) is int and p["direction"] in (-1,1)
                and finite(p["min_effect"]) and p["min_effect"] >= 0
                and type(p["min_obs"]) is int and p["min_obs"] >= 30,"criteria")
    return data


def finish(case,items,data):
    require(case["state"] == "frozen","freeze_first")
    keys = "assessments finding limitations counterexample next"
    if "usage_percent" in data:
        keys += " usage_percent"
        require(finite(data["usage_percent"]) and 0 <= data["usage_percent"] <= 100,"usage")
    exact(data,keys)
    narrative(data,"finding limitations counterexample next")
    scores = data["assessments"]
    require(isinstance(scores,dict) and set(scores) == set(linked(case,items)),"assessments")
    for score in scores.values():
        portfolio.assessment(score)
    return data


def compare(case,items):
    require(case["state"] == "done","finish_first")
    rows = []
    for alias, item in linked(case,items).items():
        a,b = item["assessment"],case["review"]["assessments"][alias]
        profile = item["researcher"]
        new = case["plan"]["researcher"]
        old,h = item["hypothesis"],case["plan"]["proposals"][alias]
        same_rule = bool(old and all(old[k] == h[k] for k in ("direction","min_effect","min_obs")))
        result = "unattributed"
        if profile["effort"] == "xhigh" and a:
            if profile["model"] != new["model"]:
                result = "different_model"
            elif not same_rule:
                result = "different_criteria"
            elif a["verdict"] == b["verdict"]:
                result = "agree"
            elif "hold" in (a["verdict"],b["verdict"]):
                result = "uncertainty_changed"
            else:
                result = "opposed"
        rows.append(dict(ref=item["ref"],first=profile,second=new,first_verdict=a,
                         max_verdict=b,criteria_match=same_rule,comparison=result,
                         mode=case["mode"],**SAFETY))
    return rows


def evidence(item):
    """Whitelist raw aggregates. Do not reveal previous thresholds, p values or screening."""
    score = item["result"]
    if item["legacy"]:
        return {k:score[k] for k in ("n","event","control","delta","phases") if k in score}
    def fields(r):
        return {k:r[k] for k in ("quarters","events","controls","delta","se")}
    return dict(train=fields(score["train"]),check=fields(score["check"]),
                periods={k:fields(v) for k,v in score["periods"].items()})


def packet(case,items,rounds):
    """Hand only this object to a new context. A blind brief cannot expose past judgments."""
    targets = {}
    summaries = {r["number"]:r["review"] for r in rounds}
    for alias,item in linked(case,items).items():
        entry = dict(scope=item["scope"])
        if case["mode"] != "blind":
            entry.update(original=item,discussion=summaries[item["number"]])
        if case["state"] != "draft":
            entry.update(proposal=case["plan"]["proposals"][alias],data=evidence(item))
        targets[alias] = entry
    return dict(ticket=case["id"],stage=case["state"],mode=case["mode"],targets=targets,
                target_effort="max",reuse="exploratory_only",**SAFETY)


def append(db, action, obj, previous):
    db.execute("""CREATE TABLE IF NOT EXISTS followup_log(
        seq INTEGER PRIMARY KEY, payload TEXT NOT NULL, seal TEXT NOT NULL)""")
    event = dict(action=action,at=datetime.now(timezone.utc).isoformat(),data=obj,previous=previous)
    seal = digest(event)
    db.execute("INSERT INTO followup_log(payload,seal) VALUES(?,?)",(encode(event),seal))
    return seal


def load(db,items):
    import json
    issues, cases, log = {}, {}, []
    prev = None
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='followup_log'").fetchone():
        return issues,cases,log,prev
    for payload,seal in db.execute("SELECT payload,seal FROM followup_log ORDER BY seq"):
        e = json.loads(payload)
        require(e["previous"] == prev and digest(e) == seal,"followup_changed")
        prev = seal
        obj,op,at = e["data"],e["action"],e["at"]
        key = obj["id"]
        if op == "issue":
            issues[key] = dict(obj,created=at)
        elif op in ("resolve","reopen"):
            issues[key].update(state="closed" if op == "resolve" else "open",
                               reason=obj["reason"],changed=at)
        elif op == "task":
            require(obj["source"] == digest([items[k] for k in obj["refs"]]),"source_changed")
            cases[key] = dict(obj,created=at)
        elif op == "freeze":
            cases[key].update(state="frozen",plan=obj["value"],frozen=at)
        elif op == "finish":
            case = cases[key]
            case.update(state="done",review=obj["value"],finished=at)
            case["comparison"] = compare(case,items)
        elif op == "cancel":
            cases[key].update(state="cancelled",reason=obj["reason"],cancelled=at)
        else:
            raise ValueError("unknown_event")
        log.append(e)
    return issues,cases,log,prev
