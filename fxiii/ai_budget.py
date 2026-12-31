"""AI呼出し前の独立予算予約・間隔制御（内部概算、業者請求の強制上限ではない）。"""
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sqlite3, math, json
from contextlib import closing
from .contracts import finite,require

JST=timezone(timedelta(hours=9))

@dataclass(frozen=True)
class Budget:
    monthly_jpy:float
    max_calls_per_day:int
    # Explicit per-provider/model rate supplied by operator; no guessed prices.
    input_jpy_per_million:float
    output_jpy_per_million:float
    max_input_tokens:int
    max_output_tokens:int
    operation_monthly_jpy:float | None = None
    operation_daily_jpy:float | None = None
    def validate(self):
        for limit in (self.operation_monthly_jpy, self.operation_daily_jpy):
            require(limit is None or finite(limit) and limit > 0, "invalid_operation_limit")
        require(all(finite(x) and x>=0 for x in (self.monthly_jpy,self.input_jpy_per_million,self.output_jpy_per_million)) and self.monthly_jpy>0,"budget_not_configured")
        require(all(type(n) is int and n>0 for n in (self.max_calls_per_day,self.max_input_tokens,self.max_output_tokens)),"invalid_budget")
    def estimate(self,a,b):
        return (a*self.input_jpy_per_million+b*self.output_jpy_per_million)/1e6

class Ledger:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with closing(self.connect()) as db,db:
            db.executescript("""CREATE TABLE IF NOT EXISTS ai_calls(
                id INTEGER PRIMARY KEY, at REAL NOT NULL, month TEXT NOT NULL, day TEXT NOT NULL,
                layer TEXT NOT NULL, operation TEXT NOT NULL, model TEXT NOT NULL,
                reserved_jpy REAL NOT NULL, actual_jpy REAL, input_tokens INTEGER,output_tokens INTEGER,
                status TEXT NOT NULL, cap_violation INTEGER NOT NULL DEFAULT 0);""")
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10);db.row_factory=sqlite3.Row;return db
    def monthly_limit(self):
        try:
            data = json.loads((self.path.parent / "budget.local.json").read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None
        limit = data.get("monthly_jpy") if isinstance(data, dict) else None
        require(finite(limit) and limit > 0, "invalid_local_budget")
        return limit

    def reserve(self,layer,operation,model,interval,policy,now,input_bound,*,fixed_job_jpy=None):
        policy.validate()
        require(layer in ("L1","L2","L3") and bool(operation) and bool(model) and finite(now) and now>0 and type(interval) is int and interval>=60 and type(input_bound) is int and 0<input_bound<=policy.max_input_tokens,"call_gate_invalid")
        date=datetime.fromtimestamp(now,JST);month=date.strftime("%Y-%m");day=date.strftime("%Y-%m-%d")
        cost=policy.estimate(policy.max_input_tokens,policy.max_output_tokens)
        if operation=="bigquery_forecast" or fixed_job_jpy is not None:
            require((layer,operation)==("L3","bigquery_forecast") and model in ("TimesFM 2.5","TimesFM 3.0")
                    and fixed_job_jpy==2.5 and interval>=43200, "invalid_fixed_job")
            cost=fixed_job_jpy
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            totals=db.execute("SELECT COALESCE(SUM(COALESCE(actual_jpy,reserved_jpy)),0),COALESCE(MAX(cap_violation),0) FROM ai_calls WHERE month=?",(month,)).fetchone()
            limit = self.monthly_limit()
            ceiling = min(limit, policy.monthly_jpy) if limit is not None else policy.monthly_jpy
            require(not totals[1] and totals[0]+cost<=ceiling,"monthly_budget_gate")
            for column, period, cap in (("month", month, policy.operation_monthly_jpy),
                                        ("day", day, policy.operation_daily_jpy)):
                if cap is None:
                    continue
                spent = db.execute(f"""SELECT COALESCE(SUM(COALESCE(actual_jpy,reserved_jpy)),0)
                                       FROM ai_calls WHERE {column}=? AND (layer=? OR operation='bigquery_forecast') AND operation=?""",
                                   (period, layer, operation)).fetchone()[0]
                require(spent + cost <= cap, "operation_budget_gate")
            require(db.execute("SELECT COUNT(*) FROM ai_calls WHERE day=?",(day,)).fetchone()[0]<policy.max_calls_per_day,"daily_call_gate")
            last=db.execute("SELECT MAX(at) FROM ai_calls WHERE (layer=? OR operation='bigquery_forecast') AND operation=?",(layer,operation)).fetchone()[0]
            require(last is None or now-last>=interval,"interval_gate")
            return db.execute("INSERT INTO ai_calls(at,month,day,layer,operation,model,reserved_jpy,status) VALUES(?,?,?,?,?,?,?,'reserved')",(now,month,day,layer,operation,model,cost)).lastrowid
    def finish(self,ident,policy,input_tokens,output_tokens,status):
        known=all(type(n) is int and n>=0 for n in (input_tokens,output_tokens))
        actual=policy.estimate(input_tokens,output_tokens) if known else None
        violation=known and (input_tokens>policy.max_input_tokens or output_tokens>policy.max_output_tokens)
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT reserved_jpy,status,operation FROM ai_calls WHERE id=?",(ident,)).fetchone()
            require(row is not None and row["status"]=="reserved","invalid_reservation")
            require(row["operation"]!="bigquery_forecast" or not known, "invalid_cloud_settlement")
            db.execute("UPDATE ai_calls SET actual_jpy=?,input_tokens=?,output_tokens=?,status=?,cap_violation=? WHERE id=?",
                       (actual,input_tokens if known else None,output_tokens if known else None,status,int(violation),ident))
        return actual,violation
    def report(self,now):
        month=datetime.fromtimestamp(now,JST).strftime("%Y-%m")
        with closing(self.connect()) as db:
            rows=[dict(r) for r in db.execute("""SELECT layer,operation,model,COUNT(*) AS calls,
                SUM(input_tokens) input_tokens,SUM(output_tokens) output_tokens,SUM(actual_jpy) estimated_jpy,
                SUM(CASE WHEN actual_jpy IS NULL THEN reserved_jpy ELSE 0 END) reserved_unknown_jpy,
                SUM(actual_jpy IS NULL) unknown_cost,SUM(cap_violation) over_cap
                FROM ai_calls WHERE month=? GROUP BY layer,operation,model""",(month,))]
        return {"month_jst":month,"monthly_jpy":self.monthly_limit(),"usage":rows,"estimated_known_jpy":sum(r["estimated_jpy"] or 0 for r in rows),
                "reserved_unknown_jpy":sum(r["reserved_unknown_jpy"] for r in rows)}
