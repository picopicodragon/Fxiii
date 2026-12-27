"""第1層 → 第2層の可換な判断経路。失敗は例外情報のみを監査する。"""
from dataclasses import asdict
from .contracts import Selection, Usage

def decide(obs, candidates, analyst, selector, settings1, settings2, journal, now):
    try:
        obs.validate(now)
        journal.decision("INPUT",asdict(obs),now)
        if not settings1.enabled: raise ValueError("layer1_disabled")
        try:
            outlook,usage=analyst.outlook(obs,settings1)
            if usage.layer!="L1" or usage.model!=settings1.model: raise ValueError("usage_scope")
            journal.use(usage,now)
        except Exception:
            journal.use(Usage("L1","outlook",settings1.model,None,None,None,"failed_or_unknown"),now)
            raise
        outlook.validate(obs,now)
        journal.decision("L1",asdict(outlook),now)
        permitted=tuple(c for c in candidates if c.eligible())
        if not permitted or outlook.direction in ("NEUTRAL","UNKNOWN") or outlook.regime=="unknown" or not settings2.enabled:
            result=Selection(obs.id,None,"no_eligible_strategy_or_uncertain_outlook")
        else:
            try:
                result,usage=selector.select(obs,outlook,permitted,settings2)
                if usage.layer!="L2" or usage.model!=settings2.model: raise ValueError("usage_scope")
                journal.use(usage,now)
            except Exception:
                journal.use(Usage("L2","selection",settings2.model,None,None,None,"failed_or_unknown"),now)
                raise
            result.validate(obs,{c.id for c in permitted})
    except Exception as exc:
        result=Selection(obs.id,None,"fail_closed:"+type(exc).__name__)
    journal.decision("L2",{**asdict(result),"dispatch":False},now)
    return result
