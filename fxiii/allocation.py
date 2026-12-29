"""L2 virtual allocation and independent portfolio admission. No broker writes."""
from dataclasses import dataclass
from math import floor, isfinite
from .contracts import pair, finite


@dataclass(frozen=True)
class Contract:
    size: float
    minimum: float
    maximum: float
    step: float
    margin_rate: float


# Fixed assumptions for research, never implied account settings.
PAPER=Contract(100000,.01,1.,.01,.10)
LIMITS=dict(risk=.0025,combined=.005,currency=.75,gross=1.5,margin=.20,
            daily_loss=.02,drawdown=.08,positions=3)


def refuse(reason):
    return dict(lots=0.,reason=reason,dispatch=False,execution=False)


def allocate(symbol,price,conversion,stop_bp,cost_bp,equity,peak,opening,positions,
             contract,*,mode="adaptive",quality=1.,complete=False):
    """JPY per unit of quote currency; positions are reserved gross values, no netting."""
    if complete is not True or not isinstance(contract,Contract):
        return refuse("account_or_contract_unknown")
    values=(price,conversion,stop_bp,equity,peak,opening,contract.size,contract.minimum,
            contract.maximum,contract.step,contract.margin_rate)
    if (not pair(symbol) or not all(finite(x) and x>0 for x in values)
            or not finite(cost_bp) or cost_bp<0 or not finite(quality) or not 0<quality<=1
            or not isinstance(positions,(tuple,list)) or peak<max(equity,opening)
            or contract.maximum<contract.minimum or mode not in ("fixed","risk","adaptive")):
        return refuse("invalid_inputs")
    for p in positions:
        if (not isinstance(p,dict) or not pair(p.get("symbol"))
                or any(not finite(p.get(k)) or p[k]<=0 for k in ("gross","margin","risk"))):
            return refuse("unknown_exposure")
    if len(positions)>=LIMITS["positions"] or any(p["symbol"]==symbol for p in positions):
        return refuse("position_limit")
    gross=sum(p["gross"] for p in positions)
    margin=sum(p["margin"] for p in positions)
    risk=sum(p["risk"] for p in positions)
    lot=contract.size*price*conversion
    per_loss=lot*(stop_bp+cost_bp)/10000
    if not all(isfinite(x) and x>0 for x in (lot,per_loss,lot*contract.margin_rate)):
        return refuse("invalid_contract")
    daily=equity-opening*(1-LIMITS["daily_loss"])
    dd=equity-peak*(1-LIMITS["drawdown"])
    if min(daily,dd)<=risk:
        return refuse("loss_limit")
    weight=quality*(.5 if equity<peak*.96 else 1.) if mode=="adaptive" else 1.
    target=.01 if mode=="fixed" else equity*LIMITS["risk"]*weight/per_loss
    if mode=="adaptive":
        target=min(target,equity*LIMITS["currency"]*weight/lot)
    caps=dict(target=target,contract=contract.maximum,
              stop=equity*LIMITS["risk"]/per_loss,
              risk=(min(equity*LIMITS["combined"],daily,dd)-risk)/per_loss,
              leverage=(equity*LIMITS["gross"]-gross)/lot,
              margin=(equity*LIMITS["margin"]-margin)/(lot*contract.margin_rate))
    for c in (symbol[:3],symbol[3:]):
        used=sum(p["gross"] for p in positions if c in (p["symbol"][:3],p["symbol"][3:]))
        caps[c]=(equity*LIMITS["currency"]-used)/lot
    bound=min(caps,key=caps.get)
    maximum=caps[bound]
    if maximum<contract.minimum:
        return refuse("below_minimum:"+bound)
    lots=contract.minimum+floor((maximum-contract.minimum)/contract.step+1e-10)*contract.step
    lots=round(lots,10)
    if lots<contract.minimum or lots>maximum+1e-10:
        return refuse("rounding")
    return dict(symbol=symbol,lots=lots,gross=lots*lot,margin=lots*lot*contract.margin_rate,
                risk=lots*per_loss,leverage=(gross+lots*lot)/equity,limit=bound,
                reason="paper_only",execution=False,dispatch=False)


def recommendation(option,confidence,account=None):
    # No account snapshot is inferred from the market-only observer.
    if option is None:
        return refuse("abstain")
    if not account:
        return refuse("account_or_contract_unknown")
    if option.config.get("exit") not in ("BRACKET","STOP_ATR"):
        return refuse("stop_unknown")
    if not finite(confidence) or not 0<confidence<=1:
        return refuse("confidence_unknown")
    return allocate(option.symbol,quality=confidence,**account)
