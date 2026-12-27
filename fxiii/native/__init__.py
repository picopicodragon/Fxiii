"""旧12戦略の研究専用候補計算と独立した入口。発注I/Oを含まない。"""
from dataclasses import dataclass, asdict
import math
import statistics
from . import base, shadow
from .sizing import Contract, Limits
from ..contracts import finite, require, Observation
from ..journal import canonical

BOOKS=base.STRATEGIES+shadow.STRATEGIES
SOURCES=tuple("source/native/"+s for s in BOOKS)
FRAME_LIMITS={"M15":900,"H1":3600,"H4":14400,"D1":4*86400}

@dataclass(frozen=True)
class Settings:
    min_confidence:float
    max_spread_pips:float
    swing_days:int
    def validate(self):
        require(finite(self.min_confidence) and 0<=self.min_confidence<=1 and
                finite(self.max_spread_pips) and self.max_spread_pips>0 and
                type(self.swing_days) is int and 1<=self.swing_days<=30,"invalid_settings")


def adaptive(samples,now):
    """前向きの別台帳から認証済み経路を渡すための純粋学習ゲート。
    古い結果・前向きを混在させず、共通cutoffと30/20独立代理を保持。
    """
    out={}
    for state in ("trend","range_or_transition"):
        groups={}
        for book in shadow.FIXED:
            rows=sorted((r for r in samples if r["regime"]==state and r["strategy"]==book),key=lambda r:r["opened"])
            vals=[];until=-math.inf
            for r in rows:
                require(r.get("evidence_class")=="prospective_native" and finite(r["opened"]) and r["opened"]<=now,"invalid_adaptive_sample")
                if r["opened"]<until:continue
                if r["closed"] is None or r["closed"]>now:break
                require(finite(r["closed"]) and r["opened"]<r["closed"] and finite(r["net_r"]),"invalid_adaptive_sample")
                vals.append(r);until=r["closed"]
            groups[book]=vals
        if not all(len(v)>=30 for v in groups.values()):continue
        cutoff=max(v[29]["closed"] for v in groups.values())
        train={s:statistics.mean(x["net_r"] for x in v[:30]) for s,v in groups.items()}
        test={s:[x["net_r"] for x in v[30:] if x["opened"]>cutoff][:20] for s,v in groups.items()}
        if not all(len(v)>=20 for v in test.values()):continue
        winner=max(shadow.FIXED,key=lambda s:(train[s],s))
        actual=statistics.mean(test[winner])
        baseline=statistics.mean(statistics.mean(x) for x in test.values())
        if train[winner]>0 and actual>max(0,baseline):out[state]=winner
    return out


def validate_inputs(obs, p, ctx, model, contract, reference, conversion, settings, now):
    obs.validate(now);settings.validate();contract.validate()
    require(contract.symbol==obs.symbol and (contract.bid,contract.ask)==(obs.bid,obs.ask),"contract_observation_mismatch")
    require(p.get("market")=="open","market_unavailable")
    for name,frame in p["frames"].items():
        require(name in FRAME_LIMITS and isinstance(frame,dict),"unknown_frame")
        closed=frame["closed_at"];received=frame["received_at"]
        require(finite(closed) and finite(received) and 0<closed<=received<=obs.received<=now and now-closed<=FRAME_LIMITS[name],"stale_or_future_frame")
        require(all(finite(v) for k,v in frame.items() if k!="evidence_id"),"invalid_frame_value")
        require(frame.get("evidence_id") in obs.evidence_ids,"frame_provenance")
    require(all(x in p["frames"] for x in ("H1","H4","M15")),"required_frame_missing")
    shadow.safe_context(ctx,now)
    for kind in ("fundamental","technical"):
        v=ctx[kind]
        require(v["at"]<=obs.received and v.get("evidence_id") in obs.evidence_ids and finite(v.get("confidence")) and 0<=v["confidence"]<=1,"context_provenance")
    if model:
        require(model.get("evidence_id") in obs.evidence_ids and finite(model.get("close_utc")) and 0<=now-model["close_utc"]<=300 and model["close_utc"]<=obs.received and finite(model.get("predicted_bp")),"model_provenance")
    require(reference and reference.get("basis") in ("assume_daily","confirmed_daily") and reference.get("evidence_id") in obs.evidence_ids and finite(reference.get("registered_at")) and 0<=now-reference["registered_at"]<48*3600 and reference["registered_at"]<=obs.received,"carry_unknown")
    if obs.symbol=="AUDUSD":
        require(conversion.get("evidence_id") in obs.evidence_ids and finite(conversion.get("quote_age_seconds")) and 0<=conversion["quote_age_seconds"]<=120 and finite(conversion.get("bid")) and finite(conversion.get("ask")) and 0<conversion["bid"]<=contract.quote_to_jpy<=conversion["ask"],"conversion_unknown")


def evaluate(book, side, obs, p, ctx, contract, limits, reference, conversion, settings, now,
             *, prior=None, model=None, anchor=None, adaptive_samples=()):
    """旧候補の条件・シナリオ・仮想ロットを返す。結果は非発注、実成績でない。
    旧条件前に新方式の時点証拠検査を適用。候補なしと証拠不明を区別する。
    """
    result={"strategy":book,"source":"source/native/"+book,"symbol":obs.symbol,
            "side":side,"eligible":False,"execution_enabled":False}
    try:
        require(book in BOOKS and side in ("BUY","SELL"),"unknown_book")
        validate_inputs(obs,p,ctx,model,contract,reference,conversion,settings,now)
        if book=="F_PULLBACK":
            for name in ("M15","H1","H4","D1"):
                r=p["pullback_prior"][name];f=p["frames"][name]
                require(finite(r.get("closed_at")) and finite(r.get("received_at")) and 0<r["closed_at"]<f["closed_at"] and r["closed_at"]<=r["received_at"]<=obs.received and r.get("evidence_id") in obs.evidence_ids,"prior_closed_bar_missing")
        if prior:
            require(finite(prior.get("observed_at")) and prior["observed_at"]<obs.received and prior.get("evidence_id") in obs.evidence_ids,"prior_provenance")
        if anchor is not None:
            require(isinstance(anchor,dict) and anchor.get("evidence_id") in obs.evidence_ids and finite(anchor.get("at")) and 0<anchor["at"]<=obs.received and finite(anchor.get("price")) and anchor["price"]>0,"anchor_provenance")
        if book in base.STRATEGIES:
            val=base.evaluate(book,obs.symbol,side,p,contract,ctx,model,reference,conversion,settings,limits,now)
        else:
            selected=adaptive(adaptive_samples,now).get(shadow.regime(p)) if book=="L_ADAPTIVE" else None
            if book=="L_ADAPTIVE" and selected is None:
                return dict(result,decision="missing",reason="adaptive_independent_evidence_missing")
            if book=="K_PROPAGATION" and anchor is not None:
                require(ctx["fundamental"]["at"]<=anchor["at"]<=ctx["fundamental"]["at"]+120,"anchor_time_mismatch")
            val=shadow.candidate(book,obs.symbol,side,p,ctx,prior or {},model,contract,reference,conversion,settings,limits,now,anchor=None if anchor is None else anchor["price"],selected=selected)
        # The transplanted functions can report failures caused by missing fields.
        # Preserve old reason; only an explicit positive candidate becomes accepted.
        if val.get("eligible"):
            selected=val.get("selected_strategy",book)
            deadline=val.get("exit_target",now+val["hours"]*3600)
            if book=="B_LEAD":deadline=model["close_utc"]+3600
            require(finite(deadline) and deadline>now,"expired_deadline")
            return {**val,**result,"eligible":True,"decision":"accepted","deadline":deadline,"selected_strategy":selected,
                        "evidence_class":"native_hypothesis_not_validated"}
        return {**val,**result,"decision":"not_admitted","reason":val.get("reason","unknown_native_rejection")}
    except (ValueError,KeyError,TypeError,ArithmeticError,AttributeError) as exc:
        return dict(result,decision="missing",reason=str(exc) if isinstance(exc,ValueError) else type(exc).__name__)


def mesh_source(result):
    """方向軸への接続。旧recorded/と区別、未承認や欠測をacceptedにしない。"""
    if not result.get("eligible") or result.get("decision")!="accepted":return {}
    require(result["source"] in SOURCES and result["execution_enabled"] is False,"native_result_invalid")
    return {result["source"]:{"decision":"accepted","reason":"native_candidate",
                              "native_deadline":result["deadline"],"legacy_sizing_parity":"formula_only"}}
