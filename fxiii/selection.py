"""第2層: 現在の仮想候補・独立検証証拠からAIが選択。発注/承認経路なし。"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import math
from collections import defaultdict, Counter
from .contracts import require, finite, Usage
from .journal import canonical
from . import panel, allocation, layer_two
from .mesh import core, validation as mv

POLICY_VERSION="contextual-selection-v2"
# These are preregistered research gates, not expected profits.
CONTEXT_MIN={"closed":20,"nonoverlap_proxy":10,"days":5}
MAX_LOOKBACK_DAYS=180
MAX_OPTIONS=96

def digest(data):
    return sha256(canonical(data).encode("utf-8")).hexdigest()

def valid_source(direction):
    return isinstance(direction,str) and direction.startswith(("source/native/","source/derived/","source/forecast/","source/rrl/")) and not direction.startswith(("source/derived/risk/","source/derived/edge_counterfactual/"))

def positive(v):return finite(v) and v>0

def adequate_data(m):
    counts=m.get("counts") or {}; total=sum(counts.values())
    return total>0 and (counts.get("missing",0)+counts.get("pending",0))/total<=.1

def global_qualified(m):
    return adequate_data(m) and all(finite(m.get(k)) and m[k]>=n for k,n in {"closed":100,"nonoverlap_proxy":30,"days":20,"random_matched":100}.items()) and all(positive(m.get(k)) for k in ("lcb","policy_stress3","matched_delta","random_delta")) and finite(m.get("coverage")) and m["coverage"]>=.9

def contextual_qualified(m):
    return adequate_data(m) and all(finite(m.get(k)) and m[k]>=n for k,n in CONTEXT_MIN.items()) and all(positive(m.get(k)) for k in ("policy_stress2","policy_stress3","lcb")) and finite(m.get("coverage")) and m["coverage"]>=.9

def qualification(config, condition, state, dirty, overall, local):
    if dirty:
        return "exploratory", "dirty_aggregate"
    if not condition or condition == "unknown":
        return "exploratory", "local_regime_unknown"
    if not contextual_qualified(local):
        return "exploratory", "local_holdout_failed"
    if state == "research_candidate" and global_qualified(overall):
        return "qualified", "global_and_local_holdout_pass"
    # Require a regime fixed at registration and both local paired controls.
    regimes = {"TREND": ("trend", "relative_trend"), "RANGE": ("range", "relative_range")}
    if (condition in regimes.get(config["regime"], ())
            and finite(local.get("random_matched")) and local["random_matched"] >= CONTEXT_MIN["closed"]
            and positive(local.get("matched_delta")) and positive(local.get("random_delta"))):
        return "specialist", "registered_regime_and_local_controls_pass"
    return "exploratory", "global_or_candidate_gate_failed"

def compact_metrics(m):
    return {k:m.get(k) for k in ("closed","nonoverlap_proxy","counts","matched","days","coverage","policy_ev","policy_stress2","policy_stress3","trade_ev","trade_stress2","mid","cost","carry","carry_known","win_rate","pf","drawdown","lcb","matched_delta","random_delta","random_matched","frequency","spread","cost_sessions","signature")}

def decode_row(row,cutoff):
    """Keep opportunity evidence, mask outcomes not yet known at cutoff."""
    r=dict(row)
    for k in ("sources","features","selectors","policy_evidence","outcome","long_outcome"):
        r[k]=core.decode(r[k])
    for out,known in (("outcome","known_at"),("long_outcome","long_known_at")):
        if not finite(r.get(known)) or not r["at"]<=r[known]<=cutoff:r[out]=None
    return r

def calculate_holdout(rows,candidate,now,symbol,horizon,condition,side,tests):
    """Exact as-of rebuild; never use today's summary or archive ranking.
    Compare settled daily groups; same conservative daily non-overlap proxy.
    Portfolio reservations calculated across all symbols before context filtering.
    """
    cfg=core.decode(candidate["config"]) if isinstance(candidate["config"],str) else candidate["config"]
    reg=candidate["registered"]; first=int(reg//core.DAY)+8
    end=int(now//core.DAY)-2
    start=max(first,end-MAX_LOOKBACK_DAYS+1)
    grouped=defaultdict(list)
    for r in rows:
        day=int(r["at"]//core.DAY)
        if start<=day<=end and (day-first)%2==0 and reg<=r["at"]<=r["received_at"]<=now:
            grouped[day].append(r)
    overall=[];contextual=[]
    for day,items in sorted(grouped.items()):
        all_=mv.blank();local=mv.blank();intervals=[]
        for r,x in core.portfolio(sorted(items,key=lambda z:(z["at"],z["symbol"],z["side"],z["horizon"])),cfg):
            if x["status"]=="not_applicable":continue
            # Pending/missing retained in metrics; no future filled outcome.
            match=(r["symbol"]==symbol and r["horizon"]==horizon and r["features"].get("condition")==condition and r["side"]==side)
            mv.add(all_,r,x)
            if match:mv.add(local,r,x)
            if x["status"]=="filled" and day*core.DAY<=x["entry_at"]<=x["exit_at"]<(day+1)*core.DAY:intervals.append((x["exit_at"],x["entry_at"],match))
        last=day*core.DAY
        for end_at,start_at,match in sorted(intervals):
            if start_at>=last:
                all_["nonoverlap"]+=1;last=end_at
                if match:local["nonoverlap"]+=1
        overall.append((day,all_));contextual.append((day,local))
    return compact_metrics(mv.metrics(overall,tests)),compact_metrics(mv.metrics(contextual,tests))

@dataclass(frozen=True)
class Option:
    option_id:str
    candidate_id:str
    source:str
    side:str
    symbol:str
    horizon_seconds:int
    config:dict
    signal_evidence_id:str
    signal_reason:str
    validation_evidence_id:str
    condition:str
    global_validation:dict
    contextual_validation:dict
    spread_bp:float
    status:str
    explanation:str
    event_at:float
    # Options are never execution authorizations.

def candidates_from_ledger(ledger,obs,now):
    """Exact observation-linked current signals and evidence from NEW forward DB only.
    Collect all registered candidate exclusions; no ranking truncation silently.
    """
    obs.validate(now); exclusions=[]; options=[]
    with ledger.db() as db:
        # Consistent snapshot across current rows, historical rows, candidate registers.
        db.execute("BEGIN")
        cs=[dict(r) for r in db.execute("SELECT * FROM mv_candidates WHERE account=? AND server=? ORDER BY id",ledger.key)]
        dirty=db.execute("SELECT COUNT(*) FROM mv_dirty WHERE account=? AND server=? AND day<=?",(*ledger.key,int(now//core.DAY)-2)).fetchone()[0]
        active=[c for c in cs if c["cohort"]=="forward" and c["state"]!="parked" and c["registered"]<=obs.received]
        if len(active)>mv.MAX_CANDIDATES+16:raise ValueError("candidate_capacity_violation")
        current=[]
        for r in db.execute("SELECT * FROM mesh_events WHERE account=? AND server=? AND symbol=? AND at>=? AND at<=? AND received_at<=? ORDER BY at,side,horizon",(*ledger.key,obs.symbol,obs.received,now,now)):
            current.append(decode_row(r,now))
        if not current:
            return [],[{"candidate_id":None,"reason":"no_current_mesh_signal"}],dirty
        start=(int(now//core.DAY)-MAX_LOOKBACK_DAYS-2)*core.DAY
        # Only whole days eligible for the preregistered holdout can affect the metrics.
        first=min((int(c["registered"]//core.DAY)+8 for c in active),default=int(now//core.DAY))
        start=max(start,first*core.DAY)
        end=min(obs.received,(int(now//core.DAY)-1)*core.DAY)
        history=[decode_row(r,now) for r in db.execute("SELECT * FROM mesh_events WHERE account=? AND server=? AND at>=? AND at<? AND received_at<=? ORDER BY at,symbol,side,horizon",(*ledger.key,start,end,now))]
        for c in cs:
            cid=c["id"];cfg=core.decode(c["config"]);direction=cfg["direction"]
            def reject(reason):exclusions.append({"candidate_id":cid,"source":direction,"reason":reason})
            if c not in active:reject("not_current_forward_candidate");continue
            if not valid_source(direction):reject("reference_or_unverified_source");continue
            matched=[]
            for row in current:
                s=row["sources"].get(direction,{})
                if s.get("decision")!="accepted" or s.get("observation_id")!=obs.id or s.get("counterfactual") is True:continue
                if row["at"]<c["registered"]:continue
                if cfg["entry"] not in core.timing.policies(row["horizon"]):continue
                status,reason=core.gate(row,cfg)
                if status=="eligible":matched.append((row,s))
            if not matched:reject("no_eligible_observation_linked_signal");continue
            # More than one simultaneous side/horizon for same configuration is a
            # distinct option; don't arbitrarily select the best historical outcome.
            seen=set()
            for row,s in matched:
                ident=(row["side"],row["horizon"])
                if ident in seen:continue
                seen.add(ident)
                condition=row["features"].get("condition","unknown")
                spread=20000*(obs.ask-obs.bid)/(obs.ask+obs.bid)
                if not finite(row["selectors"].get("spread_bp")) or abs(row["selectors"]["spread_bp"]-spread)>1e-6:
                    reject("quote_cost_mismatch");continue
                try:
                    g,local=calculate_holdout(history,c,now,obs.symbol,row["horizon"],condition,row["side"],len(cs))
                except (ValueError,TypeError,KeyError,IndexError,ZeroDivisionError):
                    reject("invalid_validation_evidence");continue
                status, why = qualification(cfg, condition, c["state"], dirty, g, local)
                sid="signal:"+digest({"observation":obs.id,"at":row["at"],"side":row["side"],"horizon":row["horizon"],"source":direction,"details":s})
                hid="validation:"+digest({"as_of":now,"policy":POLICY_VERSION,"candidate":cid,"global":g,"local":local,"scope":[obs.symbol,row["horizon"],condition,row["side"]]})
                oid=digest([cid,obs.id,row["side"],row["horizon"]])[:24]
                options.append(Option(oid,cid,direction,row["side"],obs.symbol,row["horizon"],cfg,sid,str(s.get("reason","signal")),hid,condition,g,local,spread,status,why,row["at"]))
    if len(options)>MAX_OPTIONS:
        # Don't silently hide alternatives from the AI in a budget/capacity overflow.
        return [],exclusions+[{"candidate_id":None,"reason":"too_many_simultaneous_options"}],dirty
    return options,exclusions,dirty

# This strict contract is deliberately not a fixed score ranking.
RESPONSE_SCHEMA={"type":"object","additionalProperties":False,
    "properties":{"observation_id":{"type":"string"},"option_id":{"type":["string","null"]},
        "reason":{"type":"string"},"evidence_ids":{"type":"array","items":{"type":"string"}},
        "comparisons":{"type":"array","items":{"type":"object","additionalProperties":False,
            "properties":{"option_id":{"type":"string"},"reason":{"type":"string"}},"required":["option_id","reason"]}}},
    "required":["observation_id","option_id","reason","evidence_ids","comparisons"]}

def response_schema(payload):
    return layer_two.schema(RESPONSE_SCHEMA) if payload.get("policy")==layer_two.POLICY else RESPONSE_SCHEMA


class AISelector:
    def __init__(self,provider):
        self.provider=provider
        self.challenger=getattr(provider, "challenger", None)
    def select_contextual(self,payload,settings):
        return self.provider.call("L2","contextual_selection",settings,payload,response_schema(payload))

INSTRUCTIONS="""第1層の相場判断を基に、現在の局面に適する戦略を第3層の候補から比較して選択する。
単純に過去成績最大の候補を選ばない。売買原理、方向、時間軸、通貨、局面固有の成績、
取引コストと3倍ストレス、サンプル数と独立性代理、欠測、ドローダウン、比較対照を考慮。
第1層がrangeかつNEUTRALでもレンジ向け戦略が適する可能性を考慮できるが、根拠不十分ならnull。
全候補をoption_idで一度ずつ比較し、各理由、採用または見送りの理由、撤回条件と不確実性を日本語で簡潔に示す。
evidence_idsにはoutlook.evidence_idsから最低1件、採用時は採用候補のsignal_evidence_idとvalidation_evidence_idも正確に引用する。
候補IDの生成/変更、架空の証拠生成は禁止。
全て仮想研究であり、注文・ユーザー承認・リスク解除を行わない。"""

def validate_choice(raw,obs,outlook,options):
    if isinstance(outlook,layer_two.Inputs):
        require(isinstance(raw,dict) and set(raw)==set(RESPONSE_SCHEMA["properties"])|{"assessment"},
                "invalid_combined_schema")
        layer_two.validate(raw,outlook)
        raw={k:v for k,v in raw.items() if k!="assessment"}
    require(isinstance(raw,dict) and set(raw)==set(RESPONSE_SCHEMA["properties"]) and raw["observation_id"]==obs.id,"choice_schema_or_identity")
    def good(s):return isinstance(s,str) and 0<len(s.strip())<=1600
    require(good(raw["reason"]),"choice_reason_missing")
    pool={o.option_id:o for o in options}
    ident=raw["option_id"]
    require(ident is None or isinstance(ident,str) and ident in pool,"choice_unknown_option")
    comparisons=raw["comparisons"]
    require(isinstance(comparisons,list) and len(comparisons)==len(pool),"comparison_coverage")
    require(all(isinstance(r,dict) and set(r)=={"option_id","reason"} and isinstance(r["option_id"],str) and good(r["reason"]) for r in comparisons),"comparison_schema")
    require({r["option_id"] for r in comparisons}==set(pool),"comparison_identity")
    ids=raw["evidence_ids"]
    valid=set(outlook.evidence_ids)|{e for o in options for e in (o.signal_evidence_id,o.validation_evidence_id)}
    require(isinstance(ids,list) and all(isinstance(i,str) for i in ids) and len(ids)==len(set(ids)) and set(ids)<=valid and bool(set(ids)&set(outlook.evidence_ids)),"unverified_or_missing_outlook_reference")
    if ident is not None:
        o=pool[ident]
        require({o.signal_evidence_id,o.validation_evidence_id}<=set(ids),"chosen_evidence_not_cited")
    return pool.get(ident)

def independent_review(client, payload, obs, outlook, options, journal, clock):
    result = {"model": client.settings.model, "status": "unavailable"}
    try:
        now = clock()
        obs.validate(now)
        outlook.validate(obs, now)
        require(not journal.emergency(), "emergency_stop")
        raw, usage = client.call("L2", "independent_selection", client.settings, payload, response_schema(payload))
        journal.use(usage, clock())
        finished = clock()
        obs.validate(finished)
        outlook.validate(obs, finished)
        validate_choice(raw, obs, outlook, options)
        result.update(status="valid", response=raw, decided_at=finished)
    except Exception as exc:
        result["reason"] = type(exc).__name__
    return result


def run(obs,outlook,ledger,selector,settings,journal,clock,*,exploratory=False,strength=None,research_context=None,ticks=None,paper_account=None):
    """Combine independent inputs or evaluate an archived Outlook. Actual model can
    choose null even if candidates qualify. Never fall back to a mechanical pick.
    exploratory=True is an explicit paper-only experiment, not a qualified decision.
    """
    now=clock()
    result={"observation_id":obs.id,"symbol":obs.symbol,"strategy_id":None,"option_id":None,"side":None,"horizon_seconds":None,
            "reason":"no_trade","status":"no_trade","mode":"exploratory_shadow" if exploratory else "qualified_shadow",
            "policy":POLICY_VERSION,"dispatch":False,"execution":False}
    result["allocation"]=allocation.refuse("abstain")
    review={"observation_id":obs.id,"symbol":obs.symbol,"options":[],"exclusions":[],"outlook":None}
    review["research_context"] = research_context or {}
    try:
        obs.validate(now);outlook.validate(obs,now)
        independent=isinstance(outlook,layer_two.Inputs)
        if independent:
            result["policy"]=layer_two.POLICY
            review.update(layer_one=outlook.fundamental,layer_three=outlook.quantitative)
        else:
            review["outlook"]=asdict(outlook)
        layer_one=None if independent else (research_context or {}).get("layer_one")
        uncertain=not independent and (outlook.direction=="UNKNOWN" or outlook.regime=="unknown"
                                       or outlook.direction=="NEUTRAL" and outlook.regime!="range")
        if uncertain and not (exploratory is True and layer_one):
            result["reason"]="outlook_uncertain"
            try:
                opts,excluded,dirty=candidates_from_ledger(ledger,obs,now)
                review.update(options=[asdict(o) for o in opts],exclusions=excluded,dirty_days=dirty)
                result.update(considered=len(opts),permitted=0)
            except (ValueError,TypeError,KeyError):
                review["exclusions"]=[{"reason":"candidate_evidence_unavailable"}]
        else:
            opts,excluded,dirty=candidates_from_ledger(ledger,obs,now)
            review.update(options=[asdict(o) for o in opts],exclusions=excluded,dirty_days=dirty)
            permitted=[o for o in opts if o.status in ("qualified", "specialist") or exploratory is True]
            review["permitted_ids"] = [o.option_id for o in permitted]
            # Old/unqualified evidence can never produce a qualified decision.
            result["considered"]=len(opts);result["permitted"]=len(permitted)
            if not permitted and not (independent and exploratory is True):result["reason"]="no_contextually_qualified_candidate"
            elif journal.emergency():result["reason"]="emergency_stop"
            elif not settings.enabled or selector is None:result["reason"]="layer2_ai_disabled"
            else:
                payload={"policy":POLICY_VERSION,"instructions":INSTRUCTIONS,"observation":asdict(obs),"outlook":asdict(outlook),
                         "options":[asdict(o) for o in permitted],"mode":result["mode"],"as_of":now}
                if layer_one:
                    payload["layer_one"]=layer_one
                    payload["instructions"]+=" 材料とテクニカルの対立、反証、時間別見通しを評価。総合方向は参考。欠測を中立とせず、見送りも比較。"
                if research_context and research_context.get("portfolio_research"):
                    payload["portfolio_research"]=research_context["portfolio_research"]
                if strength:
                    review["currency_strength"]=payload["currency_strength"]=strength
                    payload["instructions"]+=" 通貨強弱は対象ペアを除外した差excluding_target_bpを優先し、欠測を中立扱いしない。"
                if ticks:
                    review["tick_volume"]=payload["tick_volume"]=ticks
                    payload["instructions"]+=" tick_volumeは配信元の価格更新回数。取引量や売買方向と混同せず、季節調整の有無と反証を確認する。"
                if independent:
                    payload=outlook.payload(obs,permitted,result["mode"],now,review["research_context"].get("decision_events",[]))
                    review["submitted"]=payload
                review["payload_sha256"]=digest(payload)
                try:
                    raw,usage=selector.select_contextual(payload,settings)
                    require(usage.layer=="L2" and usage.operation=="contextual_selection" and usage.model==settings.model,"usage_scope")
                    journal.use(usage,clock())
                except Exception:
                    journal.use(Usage("L2","contextual_selection",settings.model,None,None,None,"failed_or_unknown"),clock());raise
                canonical(raw)  # malformed or nonfinite responses must not break audit recording
                review["model_response"]=raw
                result["model"]=settings.model
                # The entire basis is stale if the AI response finishes too late.
                finished=clock();obs.validate(finished);outlook.validate(obs,finished)
                selected=validate_choice(raw,obs,outlook,permitted)
                if isinstance(selector, AISelector):
                    panel_data=payload
                    if independent:
                        panel_data=dict(outlook=raw["assessment"]["technical"],options=[asdict(o) for o in permitted])
                    panel.submit(selector.provider,"L2",obs,panel_data,raw["option_id"] or "PASS")
                challenger = getattr(selector, "challenger", None)
                if challenger:
                    review["independent"] = independent_review(
                        challenger, payload, obs, outlook, permitted, journal, clock)
                    finished = clock()
                    obs.validate(finished)
                    outlook.validate(obs, finished)
                result.update(reason=raw["reason"],evidence_ids=raw["evidence_ids"],comparisons=raw["comparisons"],decided_at=finished)
                if independent:
                    result["assessment"]=raw["assessment"]
                    quality=raw["assessment"]["confidence"]
                else:
                    quality=outlook.confidence
                result["allocation"]=allocation.recommendation(selected,quality,paper_account)
                if selected:
                    result.update(status="hypothetical_selection",strategy_id=selected.candidate_id,option_id=selected.option_id,
                        side=selected.side,horizon_seconds=selected.horizon_seconds,source=selected.source,qualification=selected.status,
                        valid_until=min(outlook.valid_until,obs.origin+120))
    except Exception as exc:
        result["allocation"]=allocation.refuse("invalid_decision")
        result.update(strategy_id=None,option_id=None,side=None,horizon_seconds=None,status="no_trade",reason="fail_closed:"+type(exc).__name__)
    return journal.record_selection(review, now, result, clock())
