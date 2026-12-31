"""Untimed paper exits. Distances and P&L in basis points of entry notional."""
from dataclasses import dataclass, field
from math import isfinite, floor

from .native import exits as native
from .mesh import core, trailing, rrl
from .exit_replay import edge_reason

# One implementation per distinct condition. Pure time controls keep only protection.
ALIASES = {**native.UNTIMED_VARIANTS, **{v:v for v in native.THESIS_VARIANTS},
           "TRAIL20_NO_TIME":"TRAIL20", "TIME":"PROTECT", "RANDOM_TIME":"PROTECT",
           "DELAY_TIME":"PROTECT", "REVERSE":"PROTECT", "KEEP":"PROTECT"}
for name in core.EXITS:
    if name.startswith("NATIVE/"):
        ALIASES[name] = name.split("/")[1].removesuffix("_NO_TIME")

MESH = ("STOP_ATR","TARGET_ATR","BRACKET","TRAIL20","TRAIL30","BREAKEVEN","STAGNATION")
EDGE = ("RULE","RANDOM_RULE","HALF")
RESEARCH = ("fixed","breakeven","trailing","tight","wide")
EXITS = ("PROTECT", "ATR_BRACKET", "BARRIER", *trailing.VARIANTS,
         *native.PRE_VARIANTS, *native.THESIS_VARIANTS, *MESH,
         *("V2/"+a for a in native.EXIT_ARMS if a!="TIME"), *core.HOLDS[1:],
         *EDGE, *RESEARCH, "UNIFIED", "UNIVERSE_TARGET","UNIVERSE_TRAIL",
         "UNIVERSE_THESIS","VOLUME_THESIS","ROLLOVER","RRL_EXIT")


# Explicit research-only arm. Keep the default legacy menu stable.
SWITCH = "EARLY_SWITCH"


def catalogue(names):
    if not isinstance(names,(tuple,list)) or not names:
        raise ValueError("exit_set")
    canonical = tuple(dict.fromkeys(ALIASES.get(n,n) for n in names))
    if not set(canonical)<=set((*EXITS,SWITCH)):
        raise ValueError("unknown_exit")
    return canonical


def required(name):
    if name in native.THESIS_VARIANTS:
        return ("mood",) if name=="TR-20-MOOD-REV" else (
            ("fundamental","mood") if "MOOD" in name else ("fundamental",))
    if name in EDGE:
        return ("edge","thesis")
    return {"V2/THESIS":("thesis",), "ROLLOVER":("rollover","spread"),
            "RRL_EXIT":("rrl",), "UNIVERSE_TARGET":("spread",),
            "UNIVERSE_THESIS":("universe",),"VOLUME_THESIS":("volume_thesis",),
            "AI_REVERSE":("ai",),"FUND_REVERSE":("fundamental",),
            "FUND_CONF_WEAK":("fundamental",),"FUND_NEUTRAL":("fundamental",),
            "TECH_REVERSE":("technical",),"MOOD_REVERSE":("mood",),
            "ACTIVITY_WEAK":("activity","slope"), "RELATIVE_OPPOSED":("relative",)
            }.get(name,())


def observed(context, at):
    # Dated evidence is an offline input. Reject future or stale records.
    if context and (type(context.get("at")) is not int or not 0<=at-context["at"]<3600):
        raise ValueError("context_clock")
    for k in ("fundamental","technical"):
        f=context.get(k)
        if f and (not f.get("server_verified") or f.get("assessment")!="sufficient"
                  or not 0<=at-f["at"]<7200 or not 0<=f["confidence"]<=1):
            raise ValueError("unverified_context")
    return context


def hold_exit(name, start, now, entry, at, side):
    other = "SELL" if side==1 else "BUY"
    own = "BUY" if side==1 else "SELL"
    trend = start.get("trend")==side and now.get("trend")==-side
    reverse = (start.get("relative") or 0)*side>0 and (now.get("relative") or 0)*side<0
    ai = own in start.get("ai",()) and other in now.get("ai",())
    if name=="THESIS_LOST":
        return trend or reverse or ai
    if name=="ACTIVITY_WEAK":
        return now["activity"]<.8 and now["slope"]<0
    if name=="MOOD_REVERSE":
        return now["mood"]["state"]==("down" if side==1 else "up")
    if name.startswith(("FUND_","TECH_")):
        info=now["technical" if name=="TECH_REVERSE" else "fundamental"]
        if not entry<info["at"]<=at:
            return False
        if name=="FUND_CONF_WEAK":
            return info["confidence"]<.6
        direction="NEUTRAL" if name=="FUND_NEUTRAL" else other
        return info["direction"]==direction and info["confidence"]>=.65
    return {"TREND_OPPOSED":trend,"RELATIVE_OPPOSED":reverse,"AI_REVERSE":ai}.get(name,False)


@dataclass
class Position:
    symbol: str
    side: int
    entry: float
    opened: int
    atr: float
    stop: float
    target: float
    cost: float
    arm: str
    initial: dict
    lots: float = 1.
    peak: float = 0.
    trough: float = 0.
    price_peak: float = 0.
    prev: float = 0.
    declines: int = 0
    armed: bool = False
    line: float | None = None
    part_at: int | None = None
    realized: float = 0.
    remaining: float = 1.
    reason: str | None = None
    last: int = field(init=False)
    decision: int | None = None
    window_gaps: int = 0
    entry_delay: int = 0
    gap_minutes: int = 0
    adverse_bp: float | None = None
    branch: str | None = None

    def __post_init__(self):
        self.arm=catalogue([self.arm])[0]
        if (self.side not in (-1,1) or not all(isfinite(x) and x>0 for x in
            (self.entry,self.atr,self.stop,self.target,self.lots)) or not isfinite(self.cost)
                or self.cost<0 or self.stop>=self.entry or self.target>=self.entry):
            raise ValueError("position")
        self.last=self.opened
        self.prev=-self.cost
        self.peak=-self.cost
        observed(self.initial,self.opened)
        if self.arm=="V2/PARTIAL" and round(self.lots*100)%2:
            raise ValueError("partial_lot_step")
        if any(self.initial.get(k) is None for k in required(self.arm)):
            raise ValueError("entry_evidence")

    def reduce(self, at, net, fraction, reason):
        if fraction<=0:
            return
        self.realized+=fraction*net
        self.remaining=max(0.,self.remaining-fraction)
        if self.remaining<1e-9:
            self.remaining=0.
            self.reason=reason
        else:
            self.part_at=at
        return dict(at=at,reason=reason,fraction=fraction,remaining=self.remaining,
                    **({"branch":self.branch} if self.arm==SWITCH else {}),
                    bp=net*fraction,closed=bool(self.reason),peak=self.peak,mae=self.trough)

    def bar(self, at, o, h, l, close, ctx, *, gap=0):
        """One completed M1. Protective barrier first, moving exits on observed close."""
        if (self.reason or at<=self.last or not all(isfinite(x) for x in (o,h,l,close))
                or not 0<l<=min(o,close)<=max(o,close)<=h):
            raise ValueError("bar_order_or_price")
        self.last=at
        a=self.arm
        side=self.side
        unit=10000/self.entry
        atr=self.atr*unit
        risk=self.stop*unit
        stop=risk
        target=None
        if a in ("ATR_BRACKET","TP-00",*RESEARCH):
            target=self.target*unit
        if a=="tight":
            stop*=.75
        if a=="wide":
            stop*=1.25
        if a=="BARRIER":
            stop=target=atr
        if a in MESH:
            stop=2*atr-self.cost
            if a in ("BRACKET","TARGET_ATR"):
                target=1.5*atr+self.cost
        if a=="UNIFIED":
            stop=25-self.cost
        if a.startswith(("UNIVERSE_","VOLUME_")):
            stop=30-self.cost
        if a.startswith("V2/") or a in EDGE:
            stop=risk-self.cost
        # The protective stop is never relaxed for a target-only legacy control.
        opening=side*(o-self.entry)*unit
        worst=side*((l if side==1 else h)-self.entry)*unit
        best=side*((h if side==1 else l)-self.entry)*unit
        move=side*(close-self.entry)*unit
        if stop<=0:
            raise ValueError("cost_exceeds_stop")
        if gap:
            self.gap_minutes+=gap
            if self.adverse_bp is None:
                # Separate sensitivity only. Preserve preceding partial realizations.
                self.adverse_bp=self.realized+self.remaining*(min(-stop,opening)-self.cost)
        cause=None
        if worst<=-stop+1e-9:
            move=min(-stop,opening)
            cause="stop"
        elif target is not None and best>=target-1e-9:
            move=target
            cause="target"
        net=move-self.cost
        self.peak=max(self.peak,net)
        self.trough=min(self.trough,net)
        self.declines=self.declines+1 if net<self.prev else 0
        self.prev=net
        if cause:
            return self.reduce(at,net,self.remaining,cause)

        observed(ctx,at-1)
        if any(ctx.get(k) is None for k in required(a) if k not in ("edge","rollover")):
            raise ValueError("exit_evidence")
        if a == SWITCH:
            # Protective stop above always has priority. At first confirmed
            # half-ATR gain lock the branch once, with no retroactive fills.
            if self.branch is None:
                if move < .5*atr:
                    return None
                self.branch = "TR-20" if move >= atr else "PRE-BE"
            a = self.branch
        if a in trailing.VARIANTS or a in native.PRE_VARIANTS or a in native.THESIS_VARIANTS:
            direction="BUY" if side==1 else "SELL"
            args=(direction,self.entry,self.entry-side*self.stop,self.entry+side*self.target,close)
            if a in native.PRE_VARIANTS:
                result=native.pre_advance(*args,self.atr,a,self.armed,self.price_peak)
            else:
                result=trailing.advance(*args,native.THESIS_VARIANTS.get(a,a),
                                        self.atr,self.armed,self.price_peak)
            self.armed,self.price_peak,self.line,cause=result
            if not cause and a in native.THESIS_VARIANTS:
                cause=native.thesis_reason(dict(variant=a,side=direction,symbol=self.symbol,
                    opened=self.opened),{self.symbol:ctx},{self.symbol:ctx.get("mood",{})},at)
        elif a.startswith("V2/"):
            arm=a[3:]
            p=dict(risk=risk,arm=arm,entry_at=self.opened,deadline=None,
                   part_at=self.part_at,regime=self.initial.get("regime","mixed"),
                   thesis_at=ctx["at"] if ctx.get("thesis") and ctx["at"]>self.opened else None)
            cause=native.partial_exit_reason(p,at,net,self.peak,self.declines)
            if not cause and arm=="PARTIAL" and self.part_at is None and net>=risk:
                self.peak=net
                return self.reduce(at,net,.5,"half")
        elif a in EDGE:
            detail=self.initial["edge"]
            pos=dict(risk=risk,deadline=None,arm=a,side=side,book=detail["book"],
                     thesis_at=ctx["at"] if ctx["thesis"] and ctx["at"]>self.opened else None)
            cause=edge_reason(pos,detail,at,close,net,self.peak,self.entry)
        elif a in core.HOLDS:
            if hold_exit(a,self.initial,ctx,self.opened,at,side):
                cause=a
        elif a=="RRL_EXIT":
            data=ctx["rrl"]
            if len(data["weights"])!=len(data["x"])+1:
                raise ValueError("rrl_shape")
            left,_=rrl.decision(data["weights"],data["x"],self.remaining,exit_only=True)
            units=round(self.lots*100)
            keep=floor(left*units)/units
            return self.reduce(at,net,self.remaining-keep,"rrl")
        elif a=="ROLLOVER":
            r=self.initial["rollover"]
            if at>=r["exit_target"] and ctx["spread"]<=r["exit_spread_cap"]:
                cause="rollover_spread"
        elif a=="UNIVERSE_TARGET":
            if net>=max(5,2*(self.initial["spread"]+1)):
                cause="target"
        elif a=="UNIVERSE_THESIS" and ctx["universe"]*side<=0:
            cause="thesis"
        elif a=="VOLUME_THESIS" and ctx["volume_thesis"] and ctx["at"]>self.opened:
            cause="thesis"
        elif a=="UNIFIED" and self.peak>=40 and net<=self.peak-15:
            cause="trail"
        elif a=="breakeven" and self.peak+self.cost>=risk and move<=0:
            cause="breakeven"
        elif a=="trailing" and self.peak+self.cost>=risk and self.peak-net>=risk:
            cause="trail"
        elif a in ("TRAIL20","TRAIL30","UNIVERSE_TRAIL"):
            gate=5 if a=="UNIVERSE_TRAIL" else max(5,.5*atr)
            if self.peak>=gate and net<=self.peak*(.7 if a=="TRAIL30" else .8):
                cause="trail"
        elif a=="BREAKEVEN" and self.peak>=atr and net<=0:
            cause="breakeven"
        elif a=="STAGNATION" and at-self.opened>=1800 and self.peak<.2*atr:
            cause="stagnation"
        if cause:
            return self.reduce(at,net,self.remaining,cause)
