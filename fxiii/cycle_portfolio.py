"""Local triage of completed studies. A screening result is not a Codex verdict."""
from collections import Counter, defaultdict
from datetime import datetime
import re

from .contracts import finite, require
from .cycle_design import OUTCOMES, SAFETY, SECONDS, digest, exact, narrative, normalize

TAGS = {"unexplained", "contradiction", "system_impact", "gap", "unresolved",
        "pair_specific", "period_specific"}
VERDICTS = {"support", "reject", "hold"}
UNKNOWN = {"model":None, "effort":"unknown"}


def profile(value, effort):
    exact(value,"model effort")
    require(value["effort"] == effort and isinstance(value["model"],str)
            and re.fullmatch(r"[a-zA-Z0-9._-]{1,80}",value["model"]), "researcher")
    return value


def assessment(item):
    exact(item,"verdict explanation tags")
    narrative(item,"explanation")
    tags = item["tags"]
    require(item["verdict"] in VERDICTS and isinstance(tags,list)
            and all(t in TAGS for t in tags) and len(set(tags)) == len(tags), "verdict")


def validate_review(row, note):
    keys = "finding limitations counterexample next"
    extended = "researcher" in row or "assessments" in note
    if extended:
        keys += " assessments"
    if "usage_percent" in note:
        keys += " usage_percent"
        value = note["usage_percent"]
        require(finite(value) and 0 <= value <= 100, "usage")
    exact(note,keys)
    narrative(note,"finding limitations counterexample next")
    if extended:
        ids = {h["id"] for h in row["plan"]["hypotheses"]}
        require(isinstance(note["assessments"],dict) and set(note["assessments"]) == ids, "assessments")
        for item in note["assessments"].values():
            assessment(item)


def inspect_history(db, rounds):
    """Verify journal commitments, including import and review, before using previous conclusions."""
    stamps = defaultdict(dict)
    for entry in db.execute("SELECT * FROM journal ORDER BY rowid"):
        stamps[entry["number"]].setdefault(entry["action"],entry)
    timings = {}
    for r in rounds:
        n = r["number"]
        log = stamps[n]
        if "legacy" in r:
            require(log["import"]["detail"] == digest(r["report"]) and r["ledger"] == r["review"],
                    "legacy_changed")
        else:
            require(log["freeze"]["detail"] == r["seal"],"changed_plan")
            if r["state"] in ("review","done"):
                require(log["review"]["detail"] == digest(r["report"]), "changed_report")
            if r["state"] == "done":
                require(log["done"]["detail"] == digest(r["review"]), "changed_review")
        if "running" in log and "review" in log:
            start,stop = [datetime.fromisoformat(log[k]["at"]) for k in ("running","review")]
            timings[n] = (stop-start).total_seconds()
    return timings


def legacy_items(row):
    # The imported H4 study predates the current engine and has different estimands.
    for i,score in enumerate(row["report"]["legacy"],1):
        outcome = {"up":"rise","abs":"move","high":"high","low":"low"}.get(score.get("metric"))
        event = {1:"peak",2:"trough"}.get(score.get("volume"))
        if not event or not outcome:
            continue
        scope = dict(source="H",frame="H4",event=event,outcome=outcome,
                     horizon=int(outcome in ("move","rise")),method="legacy_matched")
        yield dict(ref=f"{row['number']}/baseline-{i}",scope=scope,legacy=True,
                   result=score, assessment=None, annotations=[], hypothesis=None)


def study_items(row):
    if "legacy" in row:
        yield from legacy_items(row)
        return
    results = {s["id"]:s for s in row["report"]["results"]}
    assessments = row["review"].get("assessments",{})
    for h in row["plan"]["hypotheses"]:
        name = h["id"]
        data = results[name]
        scope = normalize(h["design"])
        require(digest(scope) == data["design"],"design_changed")
        verdict = assessments.get(name)
        yield dict(ref=f"{row['number']}/{name}",scope=scope,legacy=False,result=data,
                   assessment=verdict,annotations=verdict["tags"] if verdict else [],hypothesis=h)


def catalog(rounds):
    items = {}
    for row in rounds:
        if row["state"] != "done":
            continue
        for entry in study_items(row):
            entry.update(number=row["number"],generation=row["generation"],cycle=row["cycle"],
                         blind=row["blind"],researcher=row.get("researcher",UNKNOWN),
                         manifest=row["manifest"],engine=digest(row.get("engine",{})))
            items[entry["ref"]] = entry
    return items


def flags(item):
    """Heuristics only. Keep every reason and always separate missing data."""
    reasons = set(item["annotations"])
    score = item["result"]
    if item["assessment"] and item["assessment"]["verdict"] == "hold":
        reasons.add("unresolved")
    if item["legacy"]:
        changes = score.get("phases",[])
        passed = score.get("stable",False)
        if not passed and score.get("adj_p") is not None and .05 < score["adj_p"] <= .10:
            reasons.add("borderline")
        if 0 < score.get("same_pairs",0) < score.get("pairs",0):
            reasons.add("pair_specific")
    else:
        changes = [r["delta"] for r in score["periods"].values()]
        passed = score["screen"]
        p = score["p_approx"]
        if p is None or any(d is None for d in changes):
            reasons.add("insufficient")
        elif score["consistent"] and score["budget"] < p <= 2*score["budget"]:
            reasons.add("borderline")
    if passed:
        reasons.add("screened")
    values = [d for d in changes if d is not None]
    if values and min(values) < 0 < max(values):
        reasons.add("period_specific")
    return reasons


TOP = {"unexplained","contradiction","system_impact","rediscovered"}
MID = {"unresolved","gap","period_specific","pair_specific","borderline","screened","insufficient"}


def triage(items, issues):
    reasons = {k:flags(v) for k,v in items.items()}
    groups, samples, links = defaultdict(list),defaultdict(list),defaultdict(list)
    for issue in issues:
        if issue["state"] == "open":
            for ref in issue["refs"]:
                reasons[ref].add(issue["kind"])
                links[ref].append(issue["id"])
    for ref,item in items.items():
        if not item["legacy"]:
            h = item["hypothesis"]
            compare = (item["manifest"],item["engine"],item["result"]["design"],
                       h["direction"],h["min_obs"],h["min_effect"])
            groups[compare].append(ref)
        verdict = (item["assessment"] or {}).get("verdict")
        if verdict == "reject" or (not reasons[ref] and verdict is None):
            samples[item["cycle"]].append(ref)
    for refs in groups.values():
        decisions = {(items[k]["assessment"] or {}).get("verdict") for k in refs}
        repeated = len({items[k]["generation"] for k in refs
                        if items[k]["blind"] and items[k]["result"]["screen"]}) >= 2
        for k in refs:
            if {"support","reject"} <= decisions:
                reasons[k].add("contradiction")
            if repeated:
                reasons[k].add("rediscovered")
    for refs in samples.values():
        reasons[min(refs,key=digest)].add("audit_sample")
    queue = []
    for ref,why in reasons.items():
        if why:
            priority = "S" if why & TOP else "A" if why & MID else "B"
            queue.append(dict(ref=ref,priority=priority,reasons=sorted(why),issues=links[ref]))
    return sorted(queue,key=lambda x:("SAB".index(x["priority"]),x["ref"]))


def coverage(items):
    # A frame/outcome cell is a diagnostic, not a claim of exhaustive strategy coverage.
    cells = defaultdict(list)
    for k,item in items.items():
        d = item["scope"]
        if d["source"] == "H":
            cells[d["frame"],d["outcome"]].append(k)
    return [dict(frame=f,outcome=y,refs=cells[f,y]) for f in SECONDS for y in sorted(OUTCOMES)]


def overview(rounds,items,timings):
    return [dict(number=r["number"],generation=r["generation"],cycle=r["cycle"],role=r["role"],
                 state=r["state"],researcher=r.get("researcher",UNKNOWN),blind=r["blind"],
                 elapsed_seconds=timings.get(r["number"]),review=r["review"],
                 approach=r["plan"].get("approach"),seal=r["seal"],
                 refs=[k for k,v in items.items() if v["number"] == r["number"]])
            for r in rounds]


def integration(rounds,items,timings,issues,cases):
    board = {r["ref"]:r for r in triage(items,issues)}
    disagreements = []
    completed = defaultdict(list)
    for case in cases:
        if case["state"] == "done":
            for ref in case["refs"]:
                completed[ref].append(case["id"])
            for diff in case["comparison"]:
                ref = diff["ref"]
                if diff["comparison"] in ("opposed","uncertainty_changed"):
                    disagreements.append(dict(ticket=case["id"],ref=ref,kind=diff["comparison"]))
                    row = board.setdefault(ref,dict(ref=ref,priority="A",reasons=[],issues=[]))
                    reason = "max_"+diff["comparison"]
                    if reason not in row["reasons"]:
                        row["reasons"].append(reason)
                    if diff["comparison"] == "opposed":
                        row["priority"] = "S"
    board = sorted(board.values(),key=lambda x:("SAB".index(x["priority"]),x["ref"]))
    for row in board:
        row["reviewed_by"] = completed[row["ref"]]
    return dict(rounds=overview(rounds,items,timings),items=items,coverage=coverage(items),
                candidates=board,issues=issues,followups=cases,
                first_pass_counts=dict(Counter(r.get("researcher",UNKNOWN)["effort"] for r in rounds)),
                disagreements=disagreements,max_count=len(cases),
                max_completed=sum(c["state"]=="done" for c in cases), **SAFETY)
