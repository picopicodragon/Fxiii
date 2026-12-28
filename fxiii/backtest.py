"""旧メッシュの時点付き選択比較。L2の非AI比較対照、実運用成績ではない。"""
from collections import defaultdict,Counter
from contextlib import closing
from pathlib import Path
from dataclasses import dataclass,field
import argparse
import heapq
import json
import math
from .legacy_archive import frozen,connect
from .journal import canonical
from .contracts import finite
from .mesh import core

MIN_CLOSED=30
MIN_DAYS=5
POLICY="fixed_causal_contextual_control_v1"
def valid_direction(d):
    # Old accepted direction evidence only, not a risk-relaxation experiment.
    return d!="ANY" and not any(s in d for s in ("recorded/risk/","source/risk/","source/derived/risk/","FOCUS/POLICY_ONLY","SKIP/","FOCUS/REVERSE/"))
def row_decode(row):
    r=dict(row)
    for k in ("sources","features","selectors","policy_evidence","outcome","long_outcome"):
        r[k]=core.decode(r[k])
    return r

def scope(row,cid):
    return cid,row["symbol"],row["side"],row["horizon"],row["features"].get("condition","unknown")

@dataclass
class Track:
    closed:int=0
    days:set=field(default_factory=set)
    net:float=0.
    stress2:float=0.
    stress3:float=0.
    missing:int=0
    skipped:int=0
    carry_known:int=0
    carry:float=0.
    def add(self,x,at):
        if x["status"]=="filled" and all(finite(x.get(k)) for k in ("ev","stress2","stress3")):
            self.closed+=1;self.days.add(int(at//core.DAY))
            self.net+=x["ev"];self.stress2+=x["stress2"];self.stress3+=x["stress3"]
            if finite(x.get("nominal_carry_bp")):self.carry_known+=1;self.carry+=x["nominal_carry_bp"]
        elif x["status"] in ("skipped","cancelled"):self.skipped+=1
        else:self.missing+=1
    def usable(self):
        return self.closed>=MIN_CLOSED and len(self.days)>=MIN_DAYS and self.stress2>0 and self.stress3>0 and self.missing<=.1*(self.closed+self.skipped+self.missing)
    def report(self):
        return {"closed":self.closed,"days":len(self.days),"missing":self.missing,"skipped":self.skipped,
                "price_net_bp_sum":self.net if self.closed else None,"stress2_bp_sum":self.stress2 if self.closed else None,
                "stress3_bp_sum":self.stress3 if self.closed else None,"mean_net_bp":self.net/self.closed if self.closed else None,
                "carry_known":self.carry_known,"nominal_carry_bp_sum":self.carry if self.carry_known else None}

def observe_candidate(r,c):
    d=c["config"]["direction"]
    src=r["sources"].get(d,{})
    static=d in core.LAYERS["direction"][1] and not d.startswith(("recorded/","source/")) and d!="ANY"
    return valid_direction(d) and (src.get("decision")=="accepted" or static and src.get("decision")=="benchmark")

def build_trials(rows,candidates,as_of):
    """Calculate observed registered candidate paths. Outcome is attached for after-fact
    scoring, and may enter historical memory only at known_at. Distinct timestamps retained.
    """
    groups=defaultdict(list);errors=Counter()
    for c in candidates:
        cfg=c["config"]
        if c["cohort"]!="forward" or not valid_direction(cfg["direction"]):continue
        # Exact per-day portfolio policy and same registry time as old mesh daily evaluator.
        daily=defaultdict(list)
        for r in rows:
            if c["registered"]<=r["at"]<=r["received_at"]<=as_of and (c.get("parked_at") is None or r["at"]<c["parked_at"]) and observe_candidate(r,c):daily[int(r["at"]//core.DAY)].append(r)
        for day,rs in sorted(daily.items()):
            try:
                for r,x in core.portfolio(sorted(rs,key=lambda v:(v["at"],v["symbol"],v["side"],v["horizon"])),cfg):
                    if x["status"]=="not_applicable":continue
                    overlap=x.get("reason")=="portfolio_overlap"
                    known=r.get("long_known_at" if cfg["exit"] in core.LONG_EXITS else "known_at")
                    if not finite(known) or not r["at"]<=known<=as_of or x["status"]=="filled" and (not finite(x.get("exit_at")) or x["exit_at"]>known):
                        x={"status":"missing","reason":"outcome_knowledge_unavailable"}
                        due=r["at"]+(max(r["horizon"],core.DAY) if cfg["exit"] in core.LONG_EXITS else r["horizon"])+core.GRACE
                        known=due if due<=as_of else None
                    # Candidate only at a signal + current gate. Do not use later fill status for choice.
                    gate,why=core.gate(r,cfg)
                    # Portfolio skip is known from preceding reservations, not future profitability.
                    eligible=gate=="eligible" and not overlap
                    groups[(r["at"],r["symbol"])].append((r,c,x,known,eligible))
            except (ValueError,KeyError,TypeError,ZeroDivisionError,IndexError):
                errors["candidate_day_schema_or_path_invalid"]+=1
    return groups,errors

def simulate(groups):
    """Frozen non-AI baseline: historical context only; no optimization.
    Group competing direction/horizon opportunities at the same symbol/time.
    """
    stats=defaultdict(Track);queue=[];seq=0;chosen=Track();counts=Counter();logs=[]
    exclusions = Counter()
    alternatives = []
    for (now,symbol),options in sorted(groups.items()):
        while queue and queue[0][0]<=now:
            _,_,k,x,at=heapq.heappop(queue);stats[k].add(x,at)
        permitted=[]
        for r,c,x,known,eligible in options:
            k=scope(r,c["id"]);s=stats[k]
            # No future result or carry for selecting the candidate. Unknown regime
            # and insufficient history mean hold. Baseline is deliberately not AI.
            if not eligible:
                reason = "gate_or_overlap"
            elif not k[-1] or k[-1] == "unknown":
                reason = "unknown_condition"
            elif s.closed < MIN_CLOSED:
                reason = "insufficient_closed"
            elif len(s.days) < MIN_DAYS:
                reason = "insufficient_days"
            elif not s.usable():
                reason = "cost_or_missing"
            else:
                reason = None
                permitted.append((s.stress2/s.closed,c["id"],r["side"],r["horizon"],r,x,known,s.closed))
            if reason:
                exclusions[reason] += 1
            alternatives.append({"at": now, "symbol": symbol, "candidate_id": c["id"],
                                 "side": r["side"], "horizon": r["horizon"], "excluded": reason,
                                 "past_closed": s.closed, "known_at": known, "status": x["status"],
                                 "price_net_bp": x.get("ev"), "carry_bp": x.get("nominal_carry_bp")})
        if permitted:
            best=sorted(permitted,key=lambda v:(-v[0],v[1],v[2],v[3]))[0]
            score,cid,side,horizon,r,x,known,n=best
            chosen.add(x,now);counts["selected"]+=1
            logs.append({"at":now,"symbol":symbol,"candidate_id":cid,"side":side,"horizon":horizon,"past_closed":n,"historical_stress2":score,"outcome":x["status"],"known_at":known})
        else:
            counts["no_trade_insufficient_or_unsuitable"]+=1
        # Only now enqueue this opportunity. Even same-timestamp results cannot
        # leak into a different symbol decision at this timestamp.
        for r,c,x,known,eligible in options:
            if finite(known) and known>now:
                seq+=1;heapq.heappush(queue,(known,seq,scope(r,c["id"]),x,now))
            elif finite(known) and known==now:
                seq+=1;heapq.heappush(queue,(math.nextafter(now,math.inf),seq,scope(r,c["id"]),x,now))
    return {"opportunities":len(groups),"decisions":dict(counts),"selected_results":chosen.report(),
            "candidate_exclusions":dict(exclusions),"alternatives":alternatives,"no_trade_control_bp":0.},logs

def run(snapshot,output):
    mf=json.loads((snapshot/"manifest.json").read_text(encoding="utf-8"))
    if mf.get("status")!="snapshot_verified" or mf.get("version")!=1 or mf.get("errors"):raise ValueError("snapshot_unverified")
    rec=next(r for r in mf["databases"] if r["name"]=="mesh-research.sqlite3")
    path=snapshot/rec["name"];frozen(path,rec)
    parts=[];private=[]
    with closing(connect(path)) as db:
        keys=db.execute("SELECT account,server FROM mesh_events UNION SELECT account,server FROM mv_candidates ORDER BY account,server").fetchall()
        for i,key in enumerate(keys,1):
            label=f"partition-{i:03d}";rows=[row_decode(r) for r in db.execute("SELECT * FROM mesh_events WHERE account=? AND server=? ORDER BY at,symbol,side,horizon",tuple(key))]
            cs=[{**dict(r),"config":core.decode(r["config"])} for r in db.execute("SELECT c.*,p.at parked_at FROM mv_candidates c LEFT JOIN mv_parked p USING(account,server,id) WHERE c.account=? AND c.server=?",tuple(key))]
            times=[r["received_at"] for r in rows]+[r[k] for r in rows for k in ("known_at","long_known_at") if finite(r.get(k))]
            if not times:
                parts.append({"partition":label,"events":0,"registered_candidates":len(cs),"opportunities":0,"decisions":{},"selected_results":Track().report()});continue
            groups,errors=build_trials(rows,cs,max(times))
            part,log=simulate(groups)
            alternatives = part.pop("alternatives")
            parts.append({"partition":label,"events":len(rows),"registered_candidates":len(cs),"schema_warnings":dict(errors),**part})
            private.append({"partition":label,"decisions":log,"alternatives":alternatives})
    summary={"status":"ARCHIVED_SELECTION_CONTROL_COMPLETE","evidence_class":"archived_non_ai_control_not_forward","policy":POLICY,"min_closed":MIN_CLOSED,"min_days":MIN_DAYS,
             "partitions":parts,"ai_calls":0,"execution":False,
             "limitations":["archived_opportunity_paths_not_broker_backtest","no_ai_selection","retirement_time_applied_other_lifecycle_history_not_reconstructed","carry_not_added_when_unknown","no_real_capital_or_compounding"]}
    output.mkdir(parents=True,exist_ok=False)
    (output/"summary.json").write_text(canonical(summary),encoding="utf-8")
    (output/"comparisons.local.json").write_text(canonical(private),encoding="utf-8")
    return summary
def main():
    p=argparse.ArgumentParser();p.add_argument("--snapshot",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.snapshot,a.output),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
