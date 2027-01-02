"""Read-only evaluation of shadow forecasts: python -m fxiii.turn_report."""
from collections import Counter, defaultdict
from contextlib import closing
import json
from math import log
import sqlite3
from statistics import fmean

from .turn_watch import FILE
from .ability_report import capabilities
from .turning import STATES, WINDOWS


def score(row, path, prediction):
    state = row["market"]["state"]
    first = next((i for i,v in enumerate(path,1) if v["state"] != state),7)
    bucket = "next" if first==1 else "2-3" if first<=3 else "4-6" if first<=6 else "none"
    target = path[first-1]["state"] if first<=6 else state
    actual = path[-1]
    move = 5000*log((actual["ask"]*actual["bid"])/(row["ask"]*row["bid"]))
    side = prediction["direction"]
    # Unit-notional quote diagnostic, never a portfolio/realized P&L.
    net = 10000*log(actual["bid"]/row["ask"] if side>0 else row["bid"]/actual["ask"])
    wait = abs(side)<.10
    p = prediction["destination"]
    result = dict(timing=int(bucket==prediction["window"]),
                  destination_brier=sum((p[k]-int(k==target))**2 for k in STATES),
                  destination_hit=int(max(p,key=p.get)==target),
                  direction_hit=int(side*move>0) if move and side else None,
                  movement_mae_bp=(abs(prediction["range_bp"]-abs(move))
                                   if prediction["range_bp"] is not None else None),
                  duration_mae_bars=abs(prediction["expected_bars"]-min(6,first)),
                  quote_net_bp=0 if wait else net, wait=int(wait),
                  missed_gain_bp=max(0,net) if wait and side else 0,
                  avoided_loss_bp=max(0,-net) if wait and side else 0)
    if state != "active":
        onset = target == "active"
        result["activity_brier"] = (p["active"] - int(onset))**2
        result["activity_recall"] = int(max(p,key=p.get)=="active") if onset else None
    for n,prob in zip(WINDOWS,prediction["change"],strict=True):
        hit = first<=n
        result[f"brier_{n}"] = (prob-int(hit))**2
        result[f"recall_{n}"] = int(prob>=.5) if hit else None
        result[f"false_alarm_{n}"] = int(prob>=.5) if not hit else None
    return result


def summarize(rows):
    days = defaultdict(list)
    metrics = defaultdict(list)
    for day,entry in rows:
        days[day].append(entry["brier_1"])
        for k,v in entry.items():
            if v is not None:
                metrics[k].append(v)
    return dict(n=len(rows),days=len(days),
                day_balanced_brier_1=fmean(map(fmean,days.values())),
                means={k:fmean(v) for k,v in metrics.items()},
                counts={k:len(v) for k,v in metrics.items()})


def report(root):
    path = root / FILE
    result = dict(dispatch=False,calibrated=False,status="no_data",coverage={},scores={})
    if not path.exists():
        return result
    groups = defaultdict(list)
    coverage = Counter()
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        result["capabilities"] = capabilities(root,db)
        for issued,kind,raw,out,status in db.execute(
                "SELECT issued,kind,data,path,status FROM predictions ORDER BY issued"):
            row = json.loads(raw)
            arms = row["arms"]
            coverage[f"{kind}/{status}"] += 1
            coverage["no_ai" if not row["ai"] else "one_leg" if len(row["ai"]["legs"])==1 else "both_legs"] += 1
            for reason in row["issues"]:
                coverage[reason] += 1
            path_rows = json.loads(out)
            if status!="complete" or len(path_rows)!=6:
                continue
            scores = {arm:score(row,path_rows,p) for arm,p in arms.items()}
            # Restrict each contrast to identical opportunities. Updates are separate.
            cohorts = ["A","AB","AC","AD","CD","AS","ST","CF","DE","FG","ABCDE"]
            for cohort in cohorts:
                if not set(cohort)<=set(arms):
                    continue
                day = int(issued//86400)
                for arm in cohort:
                    groups[f"{kind}/{cohort}/{arm}"].append((day,scores[arm]))
                if len(cohort)==2:
                    base,other = (scores[a] for a in cohort)
                    delta = {k:other[k]-v for k,v in base.items()
                             if v is not None and other[k] is not None}
                    groups[f"{kind}/{cohort}/difference"].append((day,delta))
    result.update(coverage=dict(coverage),scores={k:summarize(v) for k,v in groups.items()},
                  status="scored" if groups else "no_complete_windows")
    return result


if __name__=="__main__":
    from .web import runtime_home
    print(json.dumps(report(runtime_home()),indent=2,allow_nan=False))
