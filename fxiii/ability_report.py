"""Prospective diagnostics only. All estimates are computed when reading the ledger."""
from collections import Counter, defaultdict
from contextlib import closing
from heapq import heappush, heappop
import json
from math import sqrt
import sqlite3
from statistics import fmean

from .contracts import finite
from .portfolio.ability import TARGETS, direction, quote, ratio, summarize
from .turning import STEP, WINDOWS


def mark(v):
    return quote(v["bid"],v["ask"])


def diagnostic(row, path, p, issued, n):
    """Cut at n before scoring. Longer paths must not influence earlier metrics."""
    path = path[:n]
    market = row["market"]
    initial = market["state"]
    origin = market["origin"]
    limit = origin+n*STEP
    first = next((i for i,x in enumerate(path) if x["state"]!=initial),None)
    active = first is not None and path[first]["state"]=="active"
    side = fmean(p["pressure_path"][:n])
    hours = (limit-issued)/3600
    days = int(n==6)
    start, end = mark(row), mark(path[-1])
    result = direction(start,end,side,abs(side)>=.10,days)
    result.update(day=int(issued//86400),completed=path[-1]["at"],issued=issued,
                  strength=abs(side))
    metrics = dict(lead_hours=hours, change_brier=(p["change"][WINDOWS.index(n)]-int(first is not None))**2)
    if initial!="active":
        prob = sum(p["onset"][:n])
        metrics["onset_brier"] = (prob-int(active))**2
        metrics["onset_recall" if active else "onset_false_alarm"] = int(prob>=.5)
        if active:
            metrics["onset_direction_hit"] = int(result["side"]*result["move"]>0) if side and result["move"] else None
            metrics["onset_lead_hours"] = (origin+(first+1)*STEP-issued)/3600
    if initial=="trend":
        metrics["trend_end_brier"] = metrics["change_brier"]
    if n==6:
        if p["range_bp"] is not None:
            metrics["magnitude_mae_bp"] = abs(abs(result["move"])-p["range_bp"])
        sigma = market["sigma_bp"]
        if sigma>0 and all("move" in x for x in path):
            shock = any(abs(x["move"])>=2*sigma for x in path)
            metrics["shock_recall" if shock else "shock_false_alarm"] = int(p["shock_score"]>=.5)
            if p["range_bp"] is not None:
                big = abs(result["move"])>=sigma*sqrt(6)
                metrics["large_recall" if big else "large_false_alarm"] = int(p["range_bp"]>=sigma*sqrt(6))
        if result["take"]:
            result["review"] = {i:path[i-1]["at"] for i in (1,3)}
            for i in (1,3):
                metrics.update(correction(start,mark(path[i-1]),end,result["side"],i))
    return dict(result,metrics=metrics)


def correction(start, mid, end, side, i):
    """Freeze choices at the intermediate quote. Continuation is the reference."""
    remaining = side*(end[0]-mid[0])
    exit_delta = -remaining+end[1]-mid[1]+2
    reverse_delta = -2*remaining-2*mid[1]-.5
    adverse = side*(mid[0]-start[0])<0
    return {f"after_{i}_{name}":value for name,value in dict(
        adverse=int(adverse),remaining_bp=remaining,exit_minus_hold=exit_delta,
        reverse_minus_hold=reverse_delta,reverse_if_adverse=reverse_delta if adverse else 0.,
        exit_if_adverse=exit_delta if adverse else 0., reversal_helped=int(reverse_delta>0) if adverse else None
    ).items()}


def calibration(rows):
    """Walk forward in issue order. Learn directional reliability only from settled days."""
    queue = []
    bins = [Counter() for _ in range(5)]
    settled = [set() for _ in bins]
    scored = []
    for i,r in enumerate(rows):
        while queue and queue[0][0]<r["issued"]:
            _,_,j,day,hit = heappop(queue)
            bins[j].update(n=1,hits=hit)
            settled[j].add(day)
        if not r["side"] or not r["move"]:
            continue
        k = min(4,int(r["strength"]*5))
        ok = int(r["side"]*r["move"]>0)
        if len(settled[k])>=20:
            hist = bins[k]
            prob = (hist["hits"]+1)/(hist["n"]+2)
            scored.append((prob,ok,r))
        heappush(queue,(r["completed"],i,k,r["day"],ok))
    top = [v for v in scored if v[0]>=.7]
    return dict(n=len(scored), brier=ratio(sum((p-y)**2 for p,y,_ in scored),len(scored)),
                high_n=len(top),high_confidence_hit=ratio(sum(y for _,y,_ in top),len(top)),
                high_net_per_opportunity_bp=sum(r["net"] for _,_,r in top)/len(rows))


def revisions(rows, lag):
    """Train on already resolved paths only. Predict the relative value at the new quote."""
    queue = []
    past = defaultdict(lambda:[0.,0.,0.])
    counts = Counter()
    days = defaultdict(set)
    estimates = []
    actions = Counter()
    prefix = f"after_{lag}_"
    marked = sorted((r for r in rows if "review" in r),key=lambda r:r["review"][lag])
    for i,r in enumerate(marked):
        now = r["review"][lag]
        while queue and queue[0][0]<now:
            _,_,key,day,deltas = heappop(queue)
            counts[key] += 1
            for j,v in enumerate(deltas):
                past[key][j] += v
            days[key].add(day)
        metrics = r["metrics"]
        key = (metrics[prefix+"adverse"],r["strength"]>=.2)
        realized = (0.,metrics[prefix+"exit_minus_hold"],metrics[prefix+"reverse_minus_hold"])
        if len(days[key])>=20:
            forecast = [v/counts[key] for v in past[key]]
            action = max(range(3),key=forecast.__getitem__)
            actions[("hold","exit","reverse")[action]] += 1
            estimates.append((forecast[action],realized[action]))
        heappush(queue,(r["completed"],i,key,r["day"],realized))
    n = len(estimates)
    return dict(n=n,insufficient=len(marked)-n,actions=dict(actions),
                predicted_gain_bp=ratio(sum(p for p,_ in estimates),n),
                actual_gain_bp=ratio(sum(a for _,a in estimates),n))


def details(rows):
    summary = summarize(rows)
    fields = defaultdict(list)
    for r in rows:
        for k,v in r["metrics"].items():
            if v is not None:
                fields[k].append(v)
    summary.update(metrics={k:fmean(v) for k,v in fields.items()},
                   samples={k:len(v) for k,v in fields.items()}, calibration=calibration(rows))
    if any("review" in r for r in rows):
        summary["revisions"] = {str(n):revisions(rows,n) for n in (1,3)}
    return summary


def paired(a,b):
    n = len(a)
    diff = [(y["net"] if y["take"] else 0)-(x["net"] if x["take"] else 0)
            for x,y in zip(a,b,strict=True)]
    return dict(n=n,net_delta_bp=fmean(diff),better=sum(v>0 for v in diff),
                worse=sum(v<0 for v in diff),same=diff.count(0),
                change_brier_delta=fmean(y["metrics"]["change_brier"]-x["metrics"]["change_brier"]
                                        for x,y in zip(a,b,strict=True)),
                left=summarize(a), right=summarize(b))


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=.2))


def costs(root, ids):
    """One charge per archived analysis, independent of pair, arm and horizon count."""
    path = root/"public-macro.sqlite3"
    values = {}
    if path.is_file() and ids:
        try:
            with readonly(path) as db:
                for raw, in db.execute("SELECT data FROM forecasts"):
                    record = json.loads(raw)
                    if record["id"] in ids:
                        v = record.get("estimated_jpy")
                        if finite(v) and v>=0:
                            values[record["id"]] = v
        except (sqlite3.Error,KeyError,ValueError,TypeError):
            return dict(status="unavailable")
    return dict(unique_analyses=len(ids),unknown=len(ids)-len(values),known_jpy=sum(values.values()))


def panel_report(root, db):
    groups = defaultdict(list)
    coverage = Counter()
    votes = root/"panel.sqlite3"
    if votes.is_file():
        try:
            with readonly(votes) as archive:
                for name,model,status,n in archive.execute("""SELECT provider,model,status,count(*)
                    FROM votes WHERE layer='L3' GROUP BY provider,model,status"""):
                    coverage[f"{name}/{model}/{status}"] = n
        except sqlite3.Error:
            coverage["archive_unavailable"] += 1
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='panel_marks'").fetchone():
        for name,model,s,origin,issued,raw in db.execute(
                "SELECT provider,model,symbol,origin,issued,data FROM panel_marks ORDER BY issued"):
            key = name+"/"+model
            x = json.loads(raw)
            coverage[key+"/marked"] += 1
            end = db.execute("SELECT bid,ask FROM receipts WHERE symbol=? AND origin=?",
                             (s,origin+STEP)).fetchone()
            if not end:
                coverage[key+"/unresolved"] += 1
                continue
            for field in ("vote","primary"):
                sign = {"BUY":1,"SELL":-1}.get(x[field],0)
                sample = direction(mark(x),quote(*end),sign,sign,0)
                groups[key+"/"+field].append(dict(sample,day=int(issued//86400)))
    return dict(coverage=dict(coverage), next_h4={k:summarize(v) for k,v in groups.items()})


def capabilities(root,db):
    series = defaultdict(list)
    pairs = defaultdict(lambda:([],[]))
    ranks = defaultdict(dict)
    ids = defaultdict(set)
    coverage = Counter()
    for sym,issued,kind,raw,out,status in db.execute(
            "SELECT symbol,issued,kind,data,path,status FROM predictions ORDER BY issued,rowid"):
        row = json.loads(raw)
        if row.get("version")!=2:
            coverage["legacy"] += 1
            continue
        path = json.loads(out)
        ai = row["ai"]
        model = f'{ai["model"]}/v{ai["prompt"]}' if ai else None
        if model:
            ids[model].add(ai["id"])
        coverage[kind+"/"+status] += 1
        if not ai:
            coverage[kind+"/ai_missing"] += 1
        for n in WINDOWS:
            if len(path)<n:
                coverage[f"{kind}/missing_{n}"] += 1
                continue
            base = f"{kind}/{n}/"
            scores = {}
            for arm,p in row["arms"].items():
                key = base+arm
                r = diagnostic(row,path,p,issued,n)
                if arm in "BDEFGT" and ai:
                    confidence = fmean(v["confidence"] for v in ai["legs"].values())
                    if arm=="B" and r["side"] and r["move"]:
                        hit = int(r["side"]*r["move"]>0)
                        r["metrics"]["confidence_proxy_brier"] = (confidence-hit)**2
                        if confidence>=.7:
                            r["metrics"]["declared_high_hit"] = hit
                    r["metrics"]["response_seconds"] = ai["at"]-ai["as_of"]
                    r["metrics"]["material_age_seconds"] = issued-max(l["published"] for l in ai["legs"].values())
                    series[key+"/"+model].append(r)
                series[key].append(r)
                scores[arm] = r
                if kind=="initial" and "USD" in (sym[:3],sym[3:]) and r["side"]:
                    sign = -1 if sym.startswith("USD") else 1
                    other = sym.replace("USD","")
                    ranks[key,issued][other] = (sign*r["side"]*r["strength"],sign*r["move"])
            for tag in ("AB","AC","AD","AS","ST","CD","CF","DE","FG"):
                left,right = tag
                if left in scores and right in scores:
                    for label in [base+tag]+([base+tag+"/"+model] if model and tag not in ("AS","AC") else []):
                        a,b = pairs[label]
                        a.append(scores[left])
                        b.append(scores[right])
            for event in {v["source"] for v in row["events"] if v["scheduled"]<=row["market"]["origin"]+n*STEP}:
                for arm,r in scores.items():
                    series[base+arm+"/event/"+event].append(r)
    rank = defaultdict(list)
    for (key,_),legs in ranks.items():
        if len(legs)<3:
            continue
        legs["USD"] = (0.,0.)
        aligned = []
        vals = list(legs.values())
        for i,(x,a) in enumerate(vals):
            for y,b in vals[:i]:
                if x!=y and a!=b:
                    aligned.append(int((x-y)*(a-b)>0))
        if aligned:
            rank[key].append((fmean(aligned),len(legs)))
    return dict(targets=TARGETS,coverage=dict(coverage), dispatch=False,
                cohorts={k:details(v) for k,v in series.items()},
                paired={k:paired(*v) for k,v in pairs.items()},
                currency_rank={k:dict(n=len(v),mean_currencies=fmean(b for _,b in v),
                                      concordance=fmean(a for a,_ in v)) for k,v in rank.items()},
                models={k:costs(root,v) for k,v in ids.items()},panel=panel_report(root,db))
