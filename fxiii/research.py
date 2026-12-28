"""前向き登録・共通経路の研究台帳。旧DBを開かない。"""
from pathlib import Path
from contextlib import contextmanager
import sqlite3, time, zlib
from .mesh import core as m, validation as v
from .registry import validate_config
from .contracts import finite, pair, require

SCHEMA="""
CREATE TABLE IF NOT EXISTS derived_inputs(observation_id TEXT PRIMARY KEY, compressed BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS forecast_observations(
 symbol TEXT, closed_at REAL, observation_id TEXT, received REAL, predictions TEXT,
 PRIMARY KEY(symbol,closed_at));
CREATE TABLE IF NOT EXISTS mesh_events(account INTEGER,server TEXT,symbol TEXT,side TEXT,at REAL,horizon INTEGER,
 sources TEXT,features TEXT,selectors TEXT,policy_evidence TEXT,atr REAL,received_at REAL NOT NULL,
 outcome TEXT,known_at REAL,long_outcome TEXT,long_known_at REAL,
 PRIMARY KEY(account,server,symbol,side,at,horizon));
CREATE TABLE IF NOT EXISTS derived_evaluations(observation_id TEXT,decision_at REAL,symbol TEXT,source TEXT,input TEXT,result TEXT,
 PRIMARY KEY(observation_id,source));
CREATE TABLE IF NOT EXISTS native_evaluations(observation_id TEXT,decision_at REAL,symbol TEXT,side TEXT,book TEXT,input TEXT,result TEXT,
 PRIMARY KEY(observation_id,side,book));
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
    def register(self,config,now=None,*,_dynamic=()):
        now=time.time() if now is None else now
        validate_config(config,dynamic=_dynamic)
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
        require(not any(k.startswith(("recorded/risk/","source/risk/","source/derived/")) or v.get("counterfactual") is True for k,v in row["sources"].items()),"isolated_or_derived_source_requires_dedicated_gateway")
        payload=[*self.key,row["symbol"],row["side"],at,horizon,*[m.encode(row[k]) for k in ("sources","features","selectors","policy_evidence")],atr,received]
        with self.db() as db:
            v.initialize(db,self.key,now)
            db.execute("INSERT INTO mesh_events(account,server,symbol,side,at,horizon,sources,features,selectors,policy_evidence,atr,received_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",payload)
    def capture_forecast(self, obs, now, closed_at, condition, spread, atr, predictions):
        obs.validate(now)
        require(0 < closed_at <= obs.received and finite(atr) and atr > 0, "invalid_forecast")
        signals = {name: predictions[name] for name in ("momentum", "reversal")}
        with self.db() as db:
            claim = db.execute("INSERT OR IGNORE INTO forecast_observations VALUES(?,?,?,?,?)",
                               (obs.symbol, closed_at, obs.id, obs.received, m.encode(signals)))
            if not claim.rowcount:
                return "already_recorded"
            v.initialize(db, self.key, now)
            admitted = False
            for name, signal in signals.items():
                side = signal["action"]
                if side == "HOLD":
                    continue
                require(side in ("BUY", "SELL"), "invalid_prediction")
                source = {"source/forecast/" + name: {"decision":"accepted", "observation_id":obs.id,
                          "reason":"closed_M5_return_15m_two_cost_hurdle", "research_only":True,
                          "expected_bp":signal["expected_bp"]}}
                db.execute("""INSERT INTO mesh_events(account,server,symbol,side,at,horizon,sources,
                            features,selectors,policy_evidence,atr,received_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                           (*self.key, obs.symbol, side, now, 900, m.encode(source),
                            m.encode({"condition":condition,"atr_frame":"M5","closed_at":closed_at,
                                      "atr_bp":20000*atr/(obs.bid+obs.ask)}),
                            m.encode({"spread_bp":spread}), "{}", atr, now))
                admitted = True
        return "admitted" if admitted else "hold"

    def register_derived(self, old, config, now, rule_map=None):
        from .derived.registry import placement
        p=placement(old,rule_map or {})
        require(p["state"] in ("formula","formula_needs_incumbent") and not p["counterfactual"],"unavailable_or_isolated_source")
        direction="source/derived/"+p["research_key"]
        require(config.get("direction")==direction,"derived_direction_mismatch")
        return self.register(config,now,_dynamic=(direction,))

    def capture_derived(self,evidence,modules,now,atr,rule_map=None):
        """研究式と観測を記録し、明示登録済み非反事実候補だけ共通仮想経路へ接続。
        入力の取得元は別の時点証拠アダプターで検証必須。旧再生CLIからは呼ばない。
        """
        from dataclasses import asdict
        from .derived.evaluate import evaluate, valid_origin, frames_checked
        from .derived.registry import placement
        require(valid_origin(evidence.get("observed_at"),now,120) and finite(atr) and atr>0,"invalid_derived_observation")
        require(pair(evidence.get("symbol")) and isinstance(evidence.get("observation_id"),str) and bool(evidence["observation_id"]),"invalid_derived_identity")
        require(evidence.get("evidence_class")=="prospective_observation","archive_not_forward")
        ids=tuple(modules);require(len(ids)==len(set(ids)),"duplicate_source")
        payload=m.encode({"ref":evidence["observation_id"]})
        encoded=m.encode(evidence).encode()
        checked=frames_checked(evidence.get("frames",{}),evidence["observed_at"])
        records=[evaluate(old,evidence,now,rule_map,_checked=checked) for old in ids]
        groups={}
        with self.db() as db:
            db.execute("INSERT INTO derived_inputs VALUES(?,?)",
                       (evidence["observation_id"],zlib.compress(encoded,1)))
            v.initialize(db,self.key,now)
            active={m.decode(r[0])["direction"] for r in db.execute("SELECT config FROM mv_candidates WHERE account=? AND server=? AND cohort='forward' AND state!='parked'",self.key)}
            for result in records:
                db.execute("INSERT INTO derived_evaluations VALUES(?,?,?,?,?,?)",(evidence["observation_id"],now,evidence["symbol"],result.source,payload,m.encode(asdict(result))))
                p=placement(result.source,rule_map or {})
                tag="source/derived/"+p["research_key"]
                if result.counterfactual or tag not in active or result.status!="enter":continue
                if not 180<=result.horizon_seconds<=604800:continue
                groups.setdefault((result.side,result.horizon_seconds),{})[tag]={"decision":"accepted","reason":result.reason,"research_only":True,"observation_id":evidence["observation_id"]}
            for (side,horizon),sources in groups.items():
                q=evidence["quote"];mid=(q["bid"]+q["ask"])/2
                # No fabricated regime/selector/carry data. Shared path settles from later actual quotes.
                features={"atr_bp":atr/mid*10000,"condition":evidence.get("condition","unknown"),"volatility":evidence.get("volatility","unknown")}
                selectors={"spread_bp":(q["ask"]-q["bid"])/mid*10000}
                old=db.execute("SELECT sources,outcome FROM mesh_events WHERE account=? AND server=? AND symbol=? AND side=? AND at=? AND horizon=?",(*self.key,evidence["symbol"],side,now,horizon)).fetchone()
                if old:
                    require(old["outcome"] is None,"derived_path_already_settled")
                    merged=m.decode(old["sources"]);require(not set(merged)&set(sources),"duplicate_derived_path");merged.update(sources)
                    db.execute("UPDATE mesh_events SET sources=? WHERE account=? AND server=? AND symbol=? AND side=? AND at=? AND horizon=?",(m.encode(merged),*self.key,evidence["symbol"],side,now,horizon))
                else:
                    db.execute("INSERT INTO mesh_events(account,server,symbol,side,at,horizon,sources,features,selectors,policy_evidence,atr,received_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",(*self.key,evidence["symbol"],side,now,horizon,m.encode(sources),m.encode(features),m.encode(selectors),m.encode({}),atr,now))
        return {"evaluations":[asdict(r) for r in records],"mesh_paths":len(groups),"execution":False}

    def derived_input(self, raw):
        value=m.decode(raw)
        if set(value)!={"ref"}:
            return value
        with self.db() as db:
            row=db.execute("SELECT compressed FROM derived_inputs WHERE observation_id=?",(value["ref"],)).fetchone()
        return m.decode(zlib.decompress(row[0]))

    def capture_native(self, obs, p, ctx, contract, limits_by_book, reference, conversion,
                       settings, now, *, prior=None, model=None, anchor=None, adaptive_samples=()):
        """研究専用の12戦略×両方向の時点評価。過去入力の再投入不可。
        全判断を保存し、受付候補のみ共通経路に接続。ネイティブ出口とは別の比較。
        """
        from dataclasses import asdict
        from .native import BOOKS,evaluate,mesh_source
        from .native.shadow import regime
        obs.validate(now)
        require(set(limits_by_book)==set(BOOKS),"independent_book_limits_required")
        payload=m.encode({"observation":asdict(obs),"frames":p,"context":ctx,"contract":asdict(contract),
                          "reference":reference,"conversion":conversion,"settings":asdict(settings),
                          "prior":prior,"model":model,"anchor":anchor,"adaptive_samples":list(adaptive_samples)})
        records=[];groups={}
        for side in ("BUY","SELL"):
            for book in BOOKS:
                result=evaluate(book,side,obs,p,ctx,contract,limits_by_book[book],reference,conversion,settings,now,
                                prior=prior,model=model,anchor=anchor,adaptive_samples=adaptive_samples)
                records.append((side,book,result))
                if result.get("eligible"):
                    horizon=int(result["deadline"]-now)
                    if 180<=horizon<=604800:
                        groups.setdefault((side,horizon),{}).update({k:{**v,"observation_id":obs.id} for k,v in mesh_source(result).items()})
        # One transaction: all evaluated reasons + any eligible registered comparison paths.
        with self.db() as db:
            v.initialize(db,self.key,now)
            for side,book,result in records:
                db.execute("INSERT INTO native_evaluations VALUES(?,?,?,?,?,?,?)",
                           (obs.id,now,obs.symbol,side,book,payload,m.encode({"result":result,"limits":asdict(limits_by_book[book])})))
            for (side,horizon),sources in groups.items():
                for direction in sources:
                    config=dict(m.DEFAULT,direction=direction,veto="RECORDED_ACCEPT")
                    existing=db.execute("SELECT 1 FROM mv_candidates WHERE account=? AND server=? AND cohort='forward' AND config=?",(*self.key,m.encode(config))).fetchone()
                    if not existing:
                        n=db.execute("SELECT COUNT(*) FROM mv_candidates WHERE account=? AND server=? AND cohort='forward' AND state!='parked'",self.key).fetchone()[0]
                        if n<v.MAX_CANDIDATES:v.register(db,self.key,config,now,"forward",1)
                h=p["frames"]["H1"];h4=p["frames"]["H4"]
                local_regime=regime(p)
                trend=1 if all(f["ema20"]>f["ema50"] for f in (h,h4)) else -1 if all(f["ema20"]<f["ema50"] for f in (h,h4)) else None
                mid=(obs.bid+obs.ask)/2
                features={"trend":trend,"condition":"trend" if local_regime=="trend" else "range" if local_regime=="range_or_transition" else "unknown",
                          "volatility":"high" if local_regime=="volatile" else "normal", "atr_ratio":max(h["atr_ratio"],h4["atr_ratio"]),
                          "atr_bp":h["atr"]/mid*10000,
                          "ai":{k:{"direction":x["direction"],"origin":x["at"],"horizon":60} for k,x in ctx.items() if k in ("fundamental","technical")}}
                selectors={"spread_bp":(obs.ask-obs.bid)/mid*10000}
                db.execute("INSERT INTO mesh_events(account,server,symbol,side,at,horizon,sources,features,selectors,policy_evidence,atr,received_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                           (*self.key,obs.symbol,side,now,horizon,m.encode(sources),m.encode(features),m.encode(selectors),m.encode({}),h["atr"],now))
        return {"evaluations":[r for _,_,r in records],"mesh_paths":len(groups),"execution":False}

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
                    "derived_evaluations":db.execute("SELECT COUNT(*) FROM derived_evaluations").fetchone()[0],
                    "native_evaluations":db.execute("SELECT COUNT(*) FROM native_evaluations").fetchone()[0],
                    "history":[{"day":r["day"],"id":r["id"],"at":r["at"],"data":m.decode(r["data"])} for r in db.execute("SELECT day,id,at,data FROM mv_history WHERE account=? AND server=? ORDER BY day,id",self.key)]}
