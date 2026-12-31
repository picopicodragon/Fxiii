"""L1 alternatives and L2 decisions. No quotes from the execution interval enter here."""
from collections import Counter
from dataclasses import dataclass
from math import exp
from random import Random

from . import mt4_bars as mt
from .episode_market import View

METHODS = ("trend","turn","protect","observe")
SCENARIOS = ("continue","reverse","range","shock")
CONTROLS = ("cash","bracket","random","price","now","half","delayed","opposite","counter","freeze")
QUESTIONS = (
    "shadow feedback", "failed opposition", "currency rotation", "scenario mixture",
    "recovery after stop", "intraday resizing", "management transition", "value of waiting",
    "ordered deterioration", "decision rule switching",
)


@dataclass(frozen=True)
class Rule:
    name: str
    omit: int = 0
    threshold: float = .24
    switch: float = .38
    trail: float = .85
    feedback: float = .65
    wait: int = 1
    size: float = .44


def designs(n):
    if type(n) is not int or not 1 <= n <= 512:
        raise ValueError("rounds")
    rules = [Rule("full"),*(Rule("off%d"%i,i) for i in range(1,11)),
             *(Rule(name) for name in (*CONTROLS,*METHODS))]
    rng = Random(519)
    for i in range(n):
        rules.append(Rule("search%03d"%(i+1),0,rng.uniform(.08,.52),rng.uniform(.2,.95),
                          rng.uniform(.48,1.5),rng.uniform(.15,1.25),
                          rng.choice([1,2,3]),rng.uniform(.25,.65)))
    return rules


def strengths(views):
    totals, counts = Counter(),Counter()
    for s,v in views.items():
        for c,sign in ((s[:3],1),(s[3:],-1)):
            totals[c] += sign*v.breadth
            counts[c] += 1
    return totals,counts


def theme(views, previous):
    totals,n = strengths(views)
    if previous:
        c,direction = previous
        if n[c]>=2 and direction*totals[c]/n[c] >= .15:
            return previous
        return None
    leaders = [(abs(totals[c])/n[c],c,1 if totals[c]>0 else -1) for c in n if n[c]>=2]
    if leaders:
        score,c,side = max(leaders)
        if score >= .4:
            return c,side
    return None


@dataclass(frozen=True, slots=True)
class Route:
    symbol: str
    side: int
    fx: float
    peer: float
    view: View


def routes(views, anchor):
    c,d = anchor
    totals,n = strengths(views)
    rows = []
    for s,v in views.items():
        a,b = s[:3],s[3:]
        if c not in (a,b):
            continue
        side = d if a==c else -d
        # Both currency means exclude this pair. A single-link leg has no peer vote.
        peer = ((totals[a]-v.breadth)/max(1,n[a]-1) -
                (totals[b]+v.breadth)/max(1,n[b]-1))*side/2
        fx = 1. if b=="JPY" else views[b+"JPY"].mark if b+"JPY" in views else 0.
        if b=="MXN" and "USDJPY" in views:
            fx = views["USDJPY"].mark/v.mark
        rows.append(Route(s,side,fx,peer,v))
    return rows


@dataclass(frozen=True, slots=True)
class Evidence:
    route: Route
    probabilities: tuple
    regime: str
    drive: float
    rebound: float
    urgency: float
    order: float
    cost: float


def outlook(r, fee, omit=0):
    v,s = r.view,r.side
    broad = s*(3*v.h4+2*v.day+v.week)/6
    short = s*(v.hour+v.fast)/2
    flow = s*v.flow if omit not in (1,-1) else 0
    fail = s*v.reversal if omit not in (2,-1) else 0
    order = s*v.order if omit not in (9,-1) else 0
    surprise = float(v.surge and omit!=-1)
    drive = .5*broad+.4*r.peer+.1*short
    rebound = fail + .3*max(0, -s*v.hour)*max(0, s*v.fast)*surprise
    if omit in (2,-1):
        rebound = 0.
    x = drive+.35*flow+.4*order+.4*rebound
    logits = (1.6*x, -1.6*x, .5-abs(x)-.5*abs(short), 1.25*surprise-.8)
    weights = [exp(z) for z in logits]
    total = sum(weights)
    probs = tuple(z/total for z in weights)
    regime = SCENARIOS[weights.index(max(weights))]
    if omit==4:
        probs = (1.,0.,0.,0.) if broad>0 else (0.,1.,0.,0.)
        regime = SCENARIOS[probs.index(1.)]
    return Evidence(r,probs,regime,drive,rebound,flow,order,fee*v.mark/(10000*v.width))


def method(rule, e, learned):
    if rule.name in METHODS:
        return rule.name
    if rule.omit==10:
        return "trend"
    default = dict(zip(SCENARIOS,METHODS))[e.regime]
    if e.regime=="shock":
        return "protect"
    if e.rebound>.25 and rule.omit!=2:
        return "turn"
    return learned.get(e.regime,default)


def evaluate(e, rule, mode):
    p,q,r,h = e.probabilities
    # Scenario-conditioned utility proxies in units of H4 range, not calibrated returns.
    trend = p-q-.18*r-.45*h
    turn = .35*p-.55*q+.3*r-.3*h+e.rebound
    bonus = {"trend":trend, "turn":turn, "protect":trend-h, "observe":trend-.3}[mode]
    return (e.drive+bonus*.6+rule.feedback*e.urgency+.7*e.rebound+
            .8*e.order-e.cost)


@dataclass(frozen=True, slots=True)
class Action:
    kind: str
    evidence: Evidence | None = None
    mode: str = ""
    score: float = 0.
    fraction: float = 0.
    style: str = ""
    reason: str = ""


def review(at, menu, state, rule, learned, final=False):
    """State is one policy's own past, including stops and realized losses."""
    pos = state.position
    if final:
        return Action("exit" if pos else "pass",reason="thesis_end")
    if rule.name=="cash":
        return Action("pass",reason="cash")
    if rule.name in ("bracket","random","opposite","freeze") and state.entries:
        return Action("hold" if pos else "pass",reason="unchanged")
    ranked = []
    for e in menu:
        mode = method(rule,e,learned)
        score = evaluate(e,rule,mode)
        if rule.name in ("bracket","opposite"):
            score = e.drive
        if rule.name=="random":
            score = Random(str(at)+e.route.symbol).random()
        ranked.append((score,e.route.symbol,mode,e))
    if not ranked:
        state.waiting = None
        return Action("hold" if pos else "pass",reason="missing")
    ranked.sort(reverse=True)
    score,symbol,mode,e = ranked[0]
    v = e.route.view
    if rule.name in ("bracket","random","opposite"):
        return Action("open",e,mode,score,1.,"bracket","control")
    target = rule.threshold
    if not pos:
        if state.stopped:
            if rule.omit==5:
                return Action("pass",reason="stop_lock")
            s,price,side = state.stopped
            if not any(sym==s and side*(ev.route.view.mark-price)>0 for _,sym,_,ev in ranked):
                return Action("wait",reason="recover")
        if score < target or (v.volume<3 and rule.name!="price"):
            state.waiting = None
            return Action("pass",e,mode,score,reason="weak" if score<target else "ticks")
        wait = rule.wait
        if rule.omit==8 or rule.name in ("now","half"):
            wait = 0
        elif rule.name!="delayed" and (score>target+.55 or e.rebound>.2):
            wait = 0
        if wait:
            old = state.waiting
            count = old[1]+1 if old and old[0]==symbol and at-old[2]<=3600 else 0
            state.waiting = symbol,count,at
            if count<wait or v.fast*e.route.side<0:
                return Action("wait",e,mode,score,reason="confirm")
        size = .5 if rule.name=="half" else rule.size if rule.omit!=6 else 1.
        style = "turn" if mode=="turn" or e.rebound>.2 else "trend"
        return Action("open",e,mode,score,size,"bracket" if rule.name=="freeze" else style,"reentry" if state.stopped else "entry")
    held = next((a for a in ranked if a[1]==pos.symbol),None)
    if held is None:
        return Action("hold",reason="missing_held")
    old,_,how,own = held
    mark = own.route.view
    profit = pos.side*(mark.mark-pos.price)/pos.width
    if rule.name=="counter" and pos.side!=own.route.side:
        return Action("exit" if mark.fast*pos.side<0 else "hold",own,how,old,reason="counter_end")
    if rule.name=="counter" and mark.hour==-pos.side and mark.fast*pos.side<-.5 and old<0:
        return Action("flip",own,how,old,.25,"turn","countertrend")
    if (rule.omit!=3 and symbol!=pos.symbol and score>=target and score-old>rule.switch
            and old<target and (v.volume>=3 or rule.name=="price") and e.route.fx):
        return Action("rotate",e,mode,score,rule.size if rule.omit!=6 else 1.,"trend","stronger_peer")
    if old < -target or (own.order<-.5 and old<target):
        return Action("exit",own,how,old,reason="refuted")
    style = pos.style
    if rule.omit!=7:
        if how=="protect" or profit>=1 and old<target+.3:
            style = "protect"
        elif old>target and mark.h4==pos.side and profit>.25:
            style = "swing"
        elif style=="turn" and mark.hour==pos.side:
            style = "trend"
    if rule.omit!=6:
        if pos.size>.35 and mark.fast*pos.side<-.5 and old<target:
            return Action("reduce",own,how,old,.5,style,"pullback")
        if pos.size<.7 and profit>.35 and old>target+.4 and mark.fast*pos.side>0:
            return Action("add",own,how,old,.3,style,"confirmed")
    return Action("hold",own,how,old,0.,style,"manage")


def trigger(at, menu, last, state):
    # Include signal changes between native H4 reviews and post-stop opportunities.
    signature = tuple((e.route.symbol,e.regime,e.probabilities[3]>.25,
                       e.order,e.rebound>.2) for e in menu)
    return (not last or signature!=last or mt.broker_time(at)%3600==0
            or bool(state.stopped or state.waiting)), signature
