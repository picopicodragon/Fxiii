"""前向き登録・共通経路の研究台帳。旧DBを開かない。"""
from pathlib import Path
from contextlib import contextmanager
import sqlite3, time
from .mesh import core as m, validation as v
from .registry import validate_config
from .contracts import finite, pair, require

SCHEMA="""
CREATE TABLE IF NOT EXISTS mesh_events(account INTEGER,server TEXT,symbol TEXT,side TEXT,at REAL,horizon INTEGER,
 sources TEXT,features TEXT,selectors TEXT,policy_evidence TEXT,atr REAL,received_at REAL NOT NULL,
 outcome TEXT,known_at REAL,long_outcome TEXT,long_known_at REAL,
 PRIMARY KEY(account,server,symbol,side,at,horizon));
"""
class ResearchLedger:
    # A new fixed paper partition; legacy personal account data is never mixed.
    key=(0,"FXIII_RESEARCH")
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.db() as db: db.executescript(SCHEMA+v.SCHEMA)
    @contextmanager
    def db(self):
        db=sqlite3.connect(self.path,timeout=15); db.row_factory=sqlite3.Row
        try:
            with db: yield db
        finally: db.close()
    def tick(self,now=None):
        with self.db() as db:v.step(db,self.key,time.time() if now is None else now)
    def register(self,config,now=None):
        now=time.time() if now is None else now
        validate_config(config)
        with self.db() as db:
            v.initialize(db,self.key,now)
            existing=db.execute("SELECT id FROM mv_candidates WHERE account=? AND server=? AND cohort='forward' AND config=?",(*self.key,m.encode(config))).fetchone()
            if existing:return existing[0]
            n=db.execute("SELECT COUNT(*) FROM mv_candidates WHERE account=? AND server=? AND cohort='forward' AND state!='parked'",self.key).fetchone()[0]
            require(n<v.MAX_CANDIDATES,"candidate_limit")
            return v.register(db,self.key,config,now,"forward",1)
    def capture(self,row,now):
        # Origin & receipt freeze separately; historical insertion is not permitted
        # through this forward API. Input producer preserves all original evidence.
        require(pair(row.get("symbol")) and row.get("side") in ("BUY","SELL"),"invalid_symbol_or_side")
        at,received,horizon,atr=(row.get(k) for k in ("at","received_at","horizon","atr"))
        require(all(finite(x) for x in (at,received,atr,now)) and type(horizon) is int and 180<=horizon<=604800 and atr>0 and 0<at<=received<=now and now-received<=120,"invalid_capture")
        for k in ("sources","features","selectors","policy_evidence"):
            require(isinstance(row.get(k),dict),"missing:"+k)
        require(bool(row["sources"]),"no_direction_evidence")
        payload=[*self.key,row["symbol"],row["side"],at,horizon,*[m.encode(row[k]) for k in ("sources","features","selectors","policy_evidence")],atr,received]
        with self.db() as db:
            v.initialize(db,self.key,now)
            db.execute("INSERT INTO mesh_events(account,server,symbol,side,at,horizon,sources,features,selectors,policy_evidence,atr,received_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",payload)
    def settle(self,symbol,side,at,horizon,quotes,contexts,now,*,long=False):
        # Actual sampled quotes only; caller supplies immutable time-stamped path.
        require(finite(now) and pair(symbol) and side in ("BUY","SELL"),"invalid_settlement")
        end=at+(max(horizon,m.DAY) if long else horizon)
        require(now>=end+120,"outcome_not_mature")
        require(all(isinstance(q,dict) and m.opp.valid(q) and q["at"]<=now for q in quotes),"invalid_quote")
        require(len({q["at"] for q in quotes})==len(quotes),"duplicate_quote_time")
        require(all(isinstance(c,dict) and finite(c.get("at")) and c["at"]<=now and isinstance(c.get("features"),dict) for c in contexts),"invalid_context")
        fields=("long_outcome","long_known_at") if long else ("outcome","known_at")
        with self.db() as db:
            r=db.execute("SELECT * FROM mesh_events WHERE account=? AND server=? AND symbol=? AND side=? AND at=? AND horizon=?",(*self.key,symbol,side,at,horizon)).fetchone()
            require(r is not None and r[fields[0]] is None,"unregistered_or_already_settled")
            if long:
                require(r["outcome"] is not None,"regular_outcome_required")
            data=m.factors(quotes,sorted(contexts,key=lambda c:c["at"]),at,horizon,side,r["atr"],f"{symbol}/{side}/{at}/{horizon}",long=long,
                           frozen_entries=m.decode(r["outcome"]) if long else None)
            # Carry remains unknown until a verified source is available; never zero-fill.
            db.execute(f"UPDATE mesh_events SET {fields[0]}=?,{fields[1]}=? WHERE account=? AND server=? AND symbol=? AND side=? AND at=? AND horizon=?",
                       (m.encode(data),now,*self.key,symbol,side,at,horizon))
    def report(self):
        with self.db() as db:
            rows,dirty=v.read(db,self.key)
            rank=v.rankings(rows)
            # Separate carry-only descriptive ranking; no unknown carry as zero.
            rank["nominal_carry"]=[r["id"] for r in sorted((r for r in rows if r["cohort"]=="forward" and r["state"]!="parked" and r["carry"] is not None),key=lambda r:(-r["carry"],r["id"]))]
            return {"candidates":rows,"dirty_days":dirty,"rankings":rank,"events":db.execute("SELECT COUNT(*) FROM mesh_events").fetchone()[0],"execution":False,
                    "history":[{"day":r["day"],"id":r["id"],"at":r["at"],"data":m.decode(r["data"])} for r in db.execute("SELECT day,id,at,data FROM mv_history WHERE account=? AND server=? ORDER BY day,id",self.key)]}
