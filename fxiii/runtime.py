"""読み取り専用の仮想研究サイクル。実口座・発注・他EA操作は含まない。"""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import statistics
import time
from .contracts import Observation, ModelSettings, Usage, require, finite
from .journal import Journal,canonical
from . import panel, timesfm, currency, abstention, tick_volume, event_clock
from .research import ResearchLedger
from .mesh import core, forecast
from .derived.registry import placement
from .derived import volume, relative
from .market_feed import collect,default_root,expected_session
from .selection import run as select, AISelector, candidates_from_ledger
from .ai_openai import Analyst
from . import layer_one, public_macro

# Fixed diversified starting anchors, not a ranking and no activation of any trade.
# Only a bounded subset is registered in the new prospective ledger.
ANCHORS=(
 "recorded/pullback/FP01/T01/balanced/early/without",
 "recorded/pullback/FP06/T01/balanced/confirmed/without",
 "recorded/ai_anchor/FP03/PRICE/balanced/early/without",
 "recorded/market_mood/FP04/MOOD/balanced/confirmed/without",
 "source/independent/Q_VOLATILITY/breakout",
 "source/independent/Q_VOLATILITY/normalize",
 "source/independent/N_RELATIVE/rank",
 "source/independent/O_RESIDUAL/revert",
 "source/edge/ROUND/M15/bounce",
 "source/edge/ROUND/H1/break",
 "recorded/volume/V_BREAKOUT/15/independent",
 "recorded/volume/V_DIVERGENCE/15/independent",
 "source/universe/RELATIVE/H1",
 "source/universe/RELATIVE_LAG/H1",
)

VOLUME_ANCHORS=tuple(f"recorded/volume/{family}/15/independent"
                     for family in volume.FAMILIES if family not in ("V_BREAKOUT","V_DIVERGENCE","V_FUTURES_OI"))+tuple(
    f"recorded/relative_volume/{family}/M15/{basis}" for family in relative.FAMILIES[:8] for basis in ("raw","seasonal"))


class Runtime:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.review_queue = event_clock.Queue()
        self.macro = public_macro.Archive(self.root)
        self.macro_health = "unavailable"
        self.l1_state = {}
        self.reviewed_macro = {}
        self.ledger=ResearchLedger(self.root/"mesh.sqlite3")
        self.journal=Journal(self.root/"journal.sqlite3")
        self.market_path=self.root/"market-observations.sqlite3"
        with closing(sqlite3.connect(self.market_path)) as db,db:
            db.executescript("""CREATE TABLE IF NOT EXISTS observed_quotes(symbol TEXT,at REAL,origin REAL,bid REAL,ask REAL,context TEXT,PRIMARY KEY(symbol,at));
            CREATE TABLE IF NOT EXISTS cycle_receipts(symbol TEXT,observation_id TEXT,at REAL,PRIMARY KEY(symbol,observation_id));""")
    def seed(self,now,anchors=ANCHORS):
        registered=[]
        for old in anchors:
            p=placement(old,{})
            if p["state"]!="formula" or p["counterfactual"]:raise ValueError("invalid_anchor_definition")
            cfg={**core.DEFAULT,"direction":"source/derived/"+p["research_key"]}
            # Immediate/TIME anchor is the matched control; a separately registered
            # challenger is required since the control cannot beat itself.
            for variant in (cfg,{**cfg,"entry":"WAIT_5M","exit":"BRACKET"}):
                try:registered.append(self.ledger.register_derived(old,variant,now))
                except ValueError as e:
                    if str(e)=="candidate_limit":return registered
                    raise
        return registered
    def ingest_quote(self,data):
        o=data["observation"]
        return bool(self.store_quotes([(o,data["condition"])]))

    def store_quotes(self,rows):
        count=0
        with closing(sqlite3.connect(self.market_path,timeout=10)) as db,db:
            # Serialize with the slow research cycle. Never fill twice from one tick.
            db.execute("BEGIN IMMEDIATE")
            for o,condition in rows:
                if not 0<=o["received"]-o["origin"]<=5:
                    continue
                last=db.execute("SELECT origin,at FROM observed_quotes WHERE symbol=? ORDER BY at DESC LIMIT 1",(o["symbol"],)).fetchone()
                if last and (o["origin"]<=last[0] or o["received"]<=last[1]):
                    continue
                db.execute("INSERT INTO observed_quotes VALUES(?,?,?,?,?,?)",(o["symbol"],o["received"],o["origin"],o["bid"],o["ask"],canonical({"condition":condition})))
                count+=1
        return count

    def sample_quotes(self,bridge,clock=time.time):
        if expected_session(clock())!="open":
            return 0
        _,_,quotes,_=currency.read(bridge,clock)
        received=clock()
        return self.store_quotes([(dict(symbol=s,origin=q["quote_at"],received=received,
                                        bid=q["bid"],ask=q["ask"]),"unknown")
                                  for s,q in quotes.items() if 0<=received-q["quote_at"]<=5])
    def claim_cycle(self,obs,now):
        with closing(sqlite3.connect(self.market_path,timeout=10)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            last=db.execute("SELECT MAX(at) FROM cycle_receipts WHERE symbol=?",(obs.symbol,)).fetchone()[0]
            if last is not None and now-last<60:return False
            return db.execute("INSERT OR IGNORE INTO cycle_receipts VALUES(?,?,?)",(obs.symbol,obs.id,now)).rowcount==1
    def capture_forecast(self, obs, frames, condition, now, spread_cap):
        frame = frames.get("M5")
        pip = .01 if obs.symbol.endswith("JPY") else .0001
        if not frame or now - obs.origin > 5 or (obs.ask - obs.bid) / pip > spread_cap:
            return "unavailable"
        bars = frame["bars"]
        if (len(bars) < 15 or not 0 <= obs.received - frame["origin"] <= 300
                or any(b["t"] - a["t"] != 300 for a, b in zip(bars[-15:], bars[-14:]))):
            return "unavailable"
        spread = 20000 * (obs.ask - obs.bid) / (obs.ask + obs.bid)
        returns = {f"r{minutes}": 10000 * (bars[-1]["c"] / bars[-1-minutes//5]["c"] - 1)
                   for minutes in (5, 15, 60)}
        features = forecast.feature_set({obs.symbol: dict(returns, spread=spread)}, obs.symbol)
        predictions = forecast.prediction(features, [], obs.id)
        atr = statistics.mean(max(b["h"], a["c"]) - min(b["l"], a["c"])
                              for a, b in zip(bars[-15:], bars[-14:]))
        if not finite(atr) or atr <= 0:
            return "unavailable"
        return self.ledger.capture_forecast(obs, now, frame["origin"], condition, spread, atr, predictions)

    def settle(self,now):
        with self.ledger.db() as db:
            rows=[dict(r) for r in db.execute("SELECT symbol,side,at,horizon,outcome,long_outcome FROM mesh_events WHERE account=? AND server=? AND ((outcome IS NULL AND at+horizon+120<=?) OR (outcome IS NOT NULL AND long_outcome IS NULL AND at+MAX(horizon,86400)+120<=?)) ORDER BY at LIMIT 500",(*self.ledger.key,now,now))]
        count=0
        for r in rows:
            long=r["outcome"] is not None
            end=r["at"]+(max(r["horizon"],86400) if long else r["horizon"])+120
            with closing(sqlite3.connect(self.market_path)) as db:
                db.row_factory=sqlite3.Row
                history=[dict(q) for q in db.execute("SELECT at,bid,ask,context FROM observed_quotes WHERE symbol=? AND at>? AND at<=? ORDER BY at",(r["symbol"],r["at"],min(now,end)))]
            qs=[{k:v for k,v in q.items() if k!="context"} for q in history]
            ctx=[{"at":q["at"],"features":json.loads(q["context"])} for q in history]
            self.ledger.settle(r["symbol"],r["side"],r["at"],r["horizon"],qs,ctx,now,long=long)
            count+=1
        return count
    def cycle(self,bridge,spread_cap,*,clock=time.time,provider1=None,provider2=None,settings1=None,settings2=None,exploratory=False,cloud_provider=None,idle_reason=None):
        require(finite(spread_cap) and 0<spread_cap<=10,"invalid_research_spread")
        started=clock()
        key,quotes,snapshot = currency.observe(bridge,self.root/"currency.sqlite3",clock)
        history,activity,stats={},{},{}
        if quotes:
            history,activity,stats=tick_volume.refresh(self.root/"tick-volume.sqlite3",quotes,snapshot)
        ticks={s:tick_volume.summary(rows) for s,rows in activity.items()}
        anchors=ANCHORS+VOLUME_ANCHORS if quotes else ANCHORS
        registered=self.seed(started,anchors)
        feed=collect(bridge,clock=clock,currency_panel=(key,snapshot),monitor=(quotes,history),ticks=ticks)
        stats["eligible"]=sorted(feed["observations"])
        evaluations=Counter();decisions=[];quote_count=0
        peers={k:v["frames"] for k,v in feed["observations"].items()}
        # First collect every current quote, then only sample matured outcomes.
        if feed["expected_session"]=="open":
            for d in feed["observations"].values():quote_count+=self.ingest_quote(d)
            timesfm.schedule(cloud_provider, peers)
        peers={s:{f:{**r,"bars":r["bars"][-30:]} for f,r in series.items()
                  if f=="M15" or (not quotes and f=="H1")} for s,series in peers.items()}
        settled=self.settle(clock())
        self.ledger.tick(clock())
        claimed = {}
        try:
            current = layer_one.latest(self.macro,started) if public_macro.approved(self.root,"openai_analysis") else None
        except (ValueError, sqlite3.Error, OSError, KeyError, TypeError):
            current = None
            self.macro_health = "archive_error"
        forecast_counts = Counter()
        for s,d in feed["observations"].items():
            now=clock()
            obs=Observation(**d["observation"])
            try:obs.validate(now)
            except ValueError:continue
            if not self.claim_cycle(obs,now):continue
            d["macro"] = layer_one.pair_context(current,s) if current and current["valid_until"]>now else None
            d["changes"] = layer_one.transitions(self.l1_state,s,d["frames"],(obs.bid+obs.ask)/2,
                                                d.get("carry"),d["macro"])
            layer_one.pair_evidence(d,d["changes"])
            obs=Observation(**d["observation"])
            claimed[s] = (obs, d)
            strength = next((r["facts"]["currency_strength"] for r in d["evidence"].values()
                             if "currency_strength" in r["facts"]),None)
            d["strength"] = strength
            d["ticks"]=next((r["facts"]["tick_volume"] for r in d["evidence"].values()
                             if "tick_volume" in r["facts"]),None)
            frames=d["frames"];h=frames.get("H1",{}).get("bars",[])
            if feed["expected_session"] == "open":
                status = self.capture_forecast(obs, frames, d["condition"], now, spread_cap)
                forecast_counts[status] += 1
            self.journal.decision("INPUT",{"observation":asdict(obs),"evidence":d["evidence"],"fundamental_evidence":d["fundamental_evidence"]},now)
            if len(h)>=15:
                atr=statistics.mean(max(b["h"],a["c"])-min(b["l"],a["c"]) for a,b in zip(h[-15:],h[-14:]))
                vf={}
                for f,r in frames.items():
                    if f in volume.FRAMES:
                        tf=volume.FRAMES[f]
                        try:v=volume.metrics(r["bars"],tf,r["offset_seconds"],now)
                        except (ValueError,TypeError,KeyError,ZeroDivisionError):v=None
                        if v is not None:vf[str(tf)]=v
                evidence={"observation_id":obs.id,"observed_at":obs.received,"symbol":s,"market":"open" if feed["expected_session"]=="open" else "unavailable",
                    "quote":{"at":obs.origin,"bid":obs.bid,"ask":obs.ask},"spread_cap_pips":spread_cap,"spread_ok":True,
                    "frames":frames,"peer_frames":peers,"condition":d["condition"],"evidence_class":"prospective_observation",
                    "context":{},"volume_features":{"frames":vf,"spread_ok":True,"volatility":None}}
                # Cannot assume low volatility. Compute same known local range ratio
                # only from sufficient prior closed history; otherwise volume returns missing.
                if strength:
                    evidence["currency_h1"] = currency.hourly_peers(quotes)
                info=activity.get(s,{}).get("M15",{})
                if d["ticks"] and info.get("metrics") and info["origin"]==frames.get("M15",{}).get("origin"):
                    vf["15"]=info["metrics"]
                if d["ticks"] and info.get("relative"):
                    evidence["relative_features"]={"M15":dict(info["relative"],origin_utc=info["origin"],
                        activity=info["activity"],currency_activity=info["currency_activity"])}
                if len(h)>=32:
                    ranges=[b["h"]-b["l"] for b in h]
                    base=statistics.median(ranges[-35:-15])
                    if base>0:evidence["volume_features"]["volatility"]=statistics.mean(ranges[-14:])/base
                if finite(atr) and atr>0:
                    result=self.ledger.capture_derived(evidence,anchors,now,atr)
                    evaluations.update(x["status"] for x in result["evaluations"])
        ai_symbol = None
        triggers = {}
        if feed["expected_session"] == "open" and not self.journal.emergency():
            for s, (_, data) in claimed.items():
                rel = (data["strength"] or {}).get("H1", {}).get("excluding_target_bp")
                if data["macro"] and self.reviewed_macro.get(s)!=data["macro"]["id"]:
                    self.review_queue.pending[s]["fundamental"] = clock()
                for event in data["changes"]:
                    self.review_queue.pending[s][event] = clock()
                if started-getattr(self,"last_review",{}).get(s,0)>7200:
                    self.review_queue.pending[s]["analysis_freshness"] = started
                triggers[s] = self.review_queue.update(s, data["frames"], rel, clock())
        else:
            self.review_queue = event_clock.Queue()
        if provider1 and settings1 and settings1.enabled and feed["expected_session"] == "open" and not self.journal.emergency():
            available = sorted(s for s, (obs, data) in claimed.items()
                               if data["frames"] and 0 <= clock() - obs.origin <= 60)
            with self.ledger.db() as db:
                active = {row[0] for row in db.execute(
                    "SELECT DISTINCT symbol FROM mesh_events WHERE account=? AND server=? AND at>=?",
                    (*self.ledger.key, started))}
            for s in active.intersection(available):
                self.review_queue.pending[s]["mesh"] = started
                triggers[s] = tuple(sorted(self.review_queue.pending[s]))
            symbols = [s for s in available if triggers.get(s) and
                       (s in active or started >= getattr(provider1, "prefer_signals_until", 0)
                        or any(k not in ("M5", "M15") for k in triggers[s]))]
            if symbols:
                if not hasattr(self,"last_review"):
                    self.last_review={}
                ai_symbol=min(symbols,key=lambda s:self.review_queue.priority(s, self.last_review))
                self.last_review[ai_symbol]=started
        # Write the scheduled decision last so the dashboard shows the model's actual review.
        for s in sorted(claimed, key=lambda symbol: symbol == ai_symbol):
            obs, d = claimed[s]
            now = clock()
            context = dict(condition=d["condition"], session=feed["expected_session"],
                           spread_exceeded=(obs.ask-obs.bid) > spread_cap*(.01 if s.endswith("JPY") else .0001),
                           missing_h1="H1" not in d["frames"],
                           strength_bp=(d["strength"] or {}).get("H1",{}).get("excluding_target_bp"))
            context["decision_events"] = list(triggers.get(s, ()))
            context["fundamental_evidence"] = d["fundamental_evidence"]
            if s == ai_symbol and not self.journal.emergency():
                self.review_queue.take(s)
                usage_logged=False
                try:
                    from . import research_link
                    swing=getattr(provider1,"swing_review",False)
                    hints=None if swing else research_link.context(self,obs.received)
                    if hints:
                        context["portfolio_research"]=hints
                    evidence=d["evidence"] if swing else {k:v for k,v in d["evidence"].items() if not k.startswith("L1:")}
                    analyst=Analyst(provider1,evidence)
                    if hints:
                        analyst.portfolio_research=hints
                    out,u=analyst.outlook(obs,settings1)
                    require(u.layer=="L1" and u.operation=="outlook" and u.model==settings1.model,"usage_scope")
                    self.journal.use(u,clock());usage_logged=True;out.validate(obs,clock())
                    if getattr(analyst,"detail",None):
                        context["layer_one"]=analyst.detail
                        if d["macro"]:
                            self.reviewed_macro[s]=d["macro"]["id"]
                    self.journal.decision("L1",{**asdict(out),"layer_one":context.get("layer_one")},clock())
                    panel.submit(provider1,"L1",obs,d["evidence"],out.direction)
                    decision=select(obs,out,self.ledger,AISelector(provider2) if provider2 else None,settings2 or ModelSettings("disabled",60),self.journal,clock,exploratory=exploratory,strength=d["strength"],ticks=d["ticks"],research_context=context)
                    decisions.append(decision);continue
                except Exception as exc:
                    # No mechanical substitute for unavailable L1.
                    if not usage_logged:self.journal.use(Usage("L1","outlook",settings1.model,None,None,None,"failed_or_unknown"),clock())
                    self.journal.decision("L1",{"observation_id":obs.id,"symbol":s,"reason":"fail_closed:"+type(exc).__name__,"dispatch":False},clock())
                    reason="layer1_failed_or_stale"
            else:
                reason = idle_reason or ("layer1_not_scheduled" if provider1 else "layer1_ai_disabled")
                if provider1 and self.journal.emergency():
                    reason = "emergency_stop"
                elif feed["expected_session"]!="open":
                    reason = "market_closed"
                self.journal.decision("L1",{"observation_id":obs.id,"symbol":s,"reason":reason,"dispatch":False},clock())
            try:options,exclusions,dirty=candidates_from_ledger(self.ledger,obs,clock())
            except (ValueError,TypeError,KeyError):options,exclusions,dirty=[],[{"reason":"candidate_evidence_unavailable"}],None
            review={"observation_id":obs.id,"symbol":s,"options":[asdict(x) for x in options],"exclusions":exclusions,"dirty_days":dirty,"outlook":None}
            decision={"observation_id":obs.id,"symbol":s,"strategy_id":None,"status":"no_trade","reason":reason,"considered":len(options),"permitted":0,"dispatch":False}
            review["research_context"] = context
            self.journal.record_selection(review, now, decision, clock())
            decisions.append(decision)
        if not feed["observations"]:
            decision={"strategy_id":None,"status":"no_trade","reason":"market_observation_unavailable","dispatch":False,
                      "abstention_version":1,"feed_status":feed["symbols"]}
            self.journal.decision("L2",decision,clock());decisions.append(decision)
        try:
            study = abstention.refresh(self,clock())
        except (sqlite3.Error, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            study = {"error":type(exc).__name__}
        return {"status":"FXIII_READ_ONLY_RESEARCH_CYCLE_COMPLETE","feed":{k:v for k,v in feed.items() if k!="observations"},
                "fundamental":{"sources":self.macro.health(),"status":self.macro_health,"valid_until":current["valid_until"] if current else None,
                               "fetch_enabled":public_macro.approved(self.root,"fetch_public_feeds"),
                               "analysis_enabled":public_macro.approved(self.root,"openai_analysis")},
                "abstention":study,"tick_volume":stats,
                "registered_anchor_count":len(registered),"quotes_recorded":quote_count,"research_evaluations":dict(evaluations),
                "forecast_counts":dict(forecast_counts),"currency":snapshot,
                "settled_paths":settled,"selection_count":sum(x.get("strategy_id") is not None for x in decisions),
                "selection_reasons":dict(Counter(x["reason"] for x in decisions)),"account_risk_complete":False,"execution":False}

def main():
    p=argparse.ArgumentParser();p.add_argument("--home",type=Path,required=True);p.add_argument("--bridge",type=Path,default=default_root())
    p.add_argument("--output",type=Path,required=True);p.add_argument("--spread-cap-pips",type=float,required=True)
    p.add_argument("--duration-seconds",type=int,default=0);p.add_argument("--interval-seconds",type=int,default=15)
    # Deliberately no paid-network CLI in this deployment. Injection is separately
    # testable; actual configured API/consent is a later explicit operator action.
    a=p.parse_args();require(0<=a.duration_seconds<=21600 and 5<=a.interval_seconds<=60,"invalid_observation_schedule")
    a.output.mkdir(parents=True,exist_ok=False);rt=Runtime(a.home);start=time.monotonic();history=[]
    while True:
        row=rt.cycle(a.bridge,a.spread_cap_pips);history.append(row)
        if time.monotonic()-start>=a.duration_seconds:break
        time.sleep(min(a.interval_seconds,max(0,a.duration_seconds-(time.monotonic()-start))))
    data={**history[-1],"cycles":len(history),"paid_ai_calls":0,"dispatch":False}
    (a.output/"summary.json").write_text(canonical(data),encoding="utf-8")
    (a.output/"cycles.local.json").write_text(canonical(history),encoding="utf-8")
    from .evaluation import report
    evaluation = report(rt.journal, rt.ledger, time.time())
    (a.output/"selection.local.json").write_text(canonical(evaluation), encoding="utf-8")
    print(json.dumps(data,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
