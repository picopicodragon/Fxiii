"""Offline comparisons. Scores express relative utilities, not expected cash returns."""
from dataclasses import dataclass, replace
from math import tanh
from random import Random
from typing import NamedTuple

from . import activity_inputs as inputs, episode_policy as old
from .episode_policy import Action
from . import timeframes as tf


@dataclass(frozen=True,slots=True)
class Rule:
    name: str
    mask: str = "full"
    threshold: float = .19
    switch: float = .35
    trail: float = .9
    size: float = .44
    pulse: float = .7
    follow: float = .55
    delay: int = 1
    uncertainty: float = .7
    macro_weight: float = .35
    center: str = "auto"
    timing: bool = True


def designs(rounds):
    if type(rounds) is not int or not 1<=rounds<=512:
        raise ValueError("rounds")
    rules = [Rule(k,k) for k in inputs.MASKS]
    rules += [Rule(k) for k in (
        "no_cost_gate","no_switch","no_shock","no_order","no_recovery",
        "same_recovery","other_recovery","no_size","late_size","no_exit","no_direction",
        "mid_only","bid_only","ask_only","no_boundary","freeze","cash","reverse",
        "now","wait","random","clock","legacy","legacy_fixed")]
    rules += [Rule("quant_only",macro_weight=0),Rule("macro_emphasis",macro_weight=.7),
              Rule("conflict_wait"),Rule("conflict_fade")]
    rules += [Rule("fixed_"+k,center=k) for k in tf.CENTERS]
    rules.append(Rule("no_timing",timing=False))
    rng = Random(520)
    weights = Random(521)
    for i in range(rounds):
        rules.append(Rule("search%03d"%(i+1),threshold=rng.uniform(.07,.36),
                          switch=rng.uniform(.14,.86),trail=rng.uniform(.45,1.6),
                          size=rng.uniform(.27,.65),pulse=rng.uniform(.1,1.3),
                          follow=rng.uniform(-.45,1.),delay=rng.choice([0,1,2]),
                          uncertainty=rng.uniform(0,1.5),macro_weight=weights.uniform(0,.8)))
    return rules


class Candidate(NamedTuple):
    ev: old.Evidence
    alternative: old.Evidence
    state: str
    forecasts: tuple
    pressure: float
    direction: float
    spread: float
    cost: float
    failure: bool
    support: float
    phase: str
    source: object
    macro: float | None = None
    macro_risk: float | None = None
    timing: tf.Timing = tf.Timing(None,None,None)


def candidates(menu,ctx,model,mask,timings=None):
    volume,frames,network,life = inputs.MASKS[mask]
    out = []
    for e in menu:
        r = e.route
        v = r.view
        c = ctx.get(r.symbol)
        if not c:
            continue
        forecast = inputs.forecasts(c,model,(volume,frames,network,life))
        large,mid,bid,ask,expected,n = forecast
        width = 10000*v.width/v.mark
        # Remove shared evidence: peer is a leave-one-out mean, never a vote count.
        support = r.side*r.peer
        trend = (3*v.h4+2*v.day+v.week)/6
        # The old fast, flow and reversal fields pool lower scales. Never vote with them.
        direction = .65*trend+.2*v.hour+.15*tanh(c.mid/width)
        if network:
            direction = .8*direction+.2*support
        pressure = (large-.16)+.18*tanh(expected/width-1)
        if volume and frames:
            pressure += .055*c.multi+.04*tanh(c.late)-.025*c.turn
        if network and c.ready:
            pressure += .04*tanh(c.peers)
        if life:
            pressure += .05*int(c.age>=2)-.04*c.quiet
        if volume and c.v>.5 and c.w<-.2:
            pressure *= .5
        shock = c.w>.5
        state = "shock" if shock else "range" if abs(direction)<.23 else (
            "reverse" if v.hour*trend<0 else "continue")
        phase = "normal" if not life else "quiet" if c.quiet else "sustained" if c.age>=2 else "burst" if shock else "normal"
        opposite = replace(e,route=replace(r,side=-r.side,peer=-r.peer))
        out.append(Candidate(e,opposite,state,tuple(forecast),pressure,direction,
                             c.spread,c.spread/width,volume and abs(v.order)>.25,support,phase,c,timing=(
                                 timings[r.symbol] if timings is not None else tf.Timing(None,None,None))))
    return out


def material_pressure(x,rule):
    if not rule.macro_weight or x.macro is None:
        return None
    return -x.macro if rule.name=="macro_contrary" else x.macro


def timeframe_phase(x):
    v = x.ev.route.view
    return x.timing.phase(v.week,v.day,v.h4,v.hour)


def center(x,rule):
    if rule.center != "auto":
        return rule.center
    v = x.ev.route.view
    return tf.center(dict(W1=v.week,D1=v.day,H4=v.h4,H1=v.hour),
                     material_pressure(x,rule),
                     x.macro_risk if rule.macro_weight else None)


def timing(x,side,rule):
    if not rule.timing:
        return "disabled"
    return x.timing.entry(side)


def pending(x,side,rule):
    return timing(x,side,rule) in ("pullback","wait_setup","wait_execution")


def rank(x,rule):
    c = x.source
    wide,mid,bid,ask,expected,n = x.forecasts
    hint = {"bid_only":bid,"ask_only":ask}.get(rule.name,mid)
    diff = abs(bid-ask) if rule.name not in ("bid_only","ask_only","mid_only") else 0.
    observed = {"bid_only":c.bid,"ask_only":c.ask}.get(rule.name,c.mid)
    unit = x.ev.route.view.width*10000/x.ev.route.view.mark
    direction = x.direction+.12*(tanh(observed/unit)-tanh(c.mid/unit))
    focus = center(x,rule)
    v = x.ev.route.view
    if focus == "D1":
        direction = .5*direction+.35*v.day+.15*v.week
    elif focus == "H1":
        direction = .5*direction+.35*v.hour+.15*v.h4
    edge = rule.follow*direction+1.2*(hint-.5)
    if rule.name!="no_shock" and x.state=="shock":
        # An isolated burst is a reason to revisit direction or wait.
        if rule.mask in ("price","own","frames","no_activity"):
            edge *= .75
        elif x.support*x.direction<=0:
            edge *= -.55
        elif x.phase=="sustained":
            edge += .12*x.support
    # L2 is the first consumer of both sources. Never convert missing news to a vote.
    pressure = material_pressure(x,rule)
    if pressure is not None:
        conflict = edge*pressure<0
        weight = rule.macro_weight
        if conflict and rule.name=="conflict_fade":
            weight = .8
        elif x.state=="shock":
            weight *= .5
        edge = (1-weight)*edge+weight*pressure
        if conflict and rule.name=="conflict_wait":
            edge = 0.
            return -1.,x.ev,x
    cost = x.cost+rule.uncertainty*diff
    if c.hour//4 in (0,5) and rule.name!="no_boundary":
        cost += .12
    if x.macro_risk is not None:
        cost += rule.macro_weight*x.macro_risk*.35
    side = 1 if edge>=0 else -1
    if rule.name=="no_direction":
        side = x.ev.route.side
    if rule.name=="reverse":
        side = -side
    e = x.ev if side==x.ev.route.side else x.alternative
    score = abs(edge)+rule.pulse*x.pressure-cost
    return score,e,x


def review(at,menu,b,rule,terminal):
    decision = decide(at,menu,b,rule,terminal)
    if not decision.evidence or not rule.macro_weight:
        return decision
    symbol = decision.evidence.route.symbol
    risk = next((x.macro_risk for x in menu if x.ev.route.symbol==symbol),None)
    if risk is not None:
        if decision.kind in ("open","rotate","flip","add") and rule.name!="no_size":
            return replace(decision,fraction=decision.fraction*(1-risk*rule.macro_weight))
        if decision.kind=="hold" and b.position and risk>=.8 and rule.name!="no_exit":
            return replace(decision,style="protect",reason="event_risk")
    return decision


def decide(at,menu,b,rule,terminal):
    pos = b.position
    if terminal:
        return Action("exit" if pos else "pass",reason="thesis_end")
    if rule.name=="cash":
        return Action("pass",reason="cash")
    if rule.name=="freeze" and b.entries:
        return Action("hold" if pos else "pass",reason="unchanged")
    if not menu:
        b.waiting = None
        return Action("hold" if pos else "pass",reason="missing")
    ranked = [rank(x,rule) for x in menu]
    # The sign of the directional contrast determines the preferred side.
    ranked.sort(key=lambda z:(z[0],z[1].route.symbol),reverse=True)
    if rule.name=="random":
        Random(at+520).shuffle(ranked)
    if not pos and b.stopped:
        stopped,price,side = b.stopped
        parent = next((x for x in menu if x.ev.route.symbol==stopped),None)
        if not parent:
            return Action("wait",reason="recover")
        mark = parent.ev.route.view.mark
        liquidation = mark if side>0 else mark*(1+parent.spread/10000)
        if (liquidation-price)*side<=0:
            return Action("wait",reason="recover")
        if rule.name=="no_recovery" or (inputs.MASKS[rule.mask][2] and parent.support*side<=0):
            return Action("pass",reason="thesis_failed")
        if rule.name in ("same_recovery","other_recovery"):
            ranked = [row for row in ranked if (row[1].route.symbol==stopped)==(rule.name=="same_recovery")]
    eligible = [r for r in ranked if r[1].route.fx]
    if not eligible:
        return Action("hold" if pos else "pass",reason="unpriced")
    # Keep every candidate in the comparison, including delayed entries.
    ready = [row for row in eligible if row[0]>=rule.threshold
             and not pending(row[2],row[1].route.side,rule)]
    score,e,x = (ready or eligible)[0]
    s = e.route.symbol
    style = "turn" if x.state in ("range","reverse") else "trend"
    if not pos:
        if not ready and score>=rule.threshold:
            b.waiting = None
            return Action("wait",e,x.state,score,reason=timing(x,e.route.side,rule))
        if score<rule.threshold:
            b.waiting = None
            return Action("pass",e,x.state,score,reason="edge")
        old_wait = b.waiting
        count = old_wait[1]+1 if old_wait and old_wait[0]==(s,e.route.side) and at-old_wait[2]<=3600 else 0
        b.waiting = ((s,e.route.side),count,at)
        extra = int(x.failure and rule.name!="no_order")
        wait = 0 if rule.name=="now" else 2 if rule.name=="wait" else rule.delay+extra
        if count<wait:
            return Action("wait",e,x.state,score,reason="confirm")
        return Action("open",e,x.state,score,rule.size,style,"reentry" if b.stopped else "entry")
    own = next((r for r in ranked if r[1].route.symbol==pos.symbol),None)
    if not own:
        return Action("hold",reason="missing_held")
    keep,held,h = own
    aligned = held.route.side==pos.side
    # Holding pays no second entry spread. Avoid acting on raw score differences.
    carry = keep+h.cost if aligned else -max(0.,keep+h.cost)
    hurdle = rule.switch+(0 if rule.name=="no_cost_gate" else h.cost+x.cost+.04)
    profit = (held.route.view.mark-pos.price)*pos.side/pos.width
    if (ready and rule.name!="no_switch" and s!=pos.symbol and score>=rule.threshold
            and score-carry>hurdle and (not inputs.MASKS[rule.mask][2] or
            ((x.support-h.support)*e.route.side>0 and x.support*e.route.side>0))):
        return Action("rotate",e,x.state,score,rule.size,style,"peer_change")
    if not aligned and keep>rule.threshold and (h.state=="reverse" or held.route.view.h4==-pos.side):
        if ready and s==pos.symbol and keep-carry>hurdle:
            return Action("flip",held,h.state,keep,rule.size,"turn","reverse")
        return Action("exit",held,h.state,keep,reason="refuted")
    style = pos.style
    v = held.route.view
    if rule.name!="no_exit":
        if v.h4 == v.day == -pos.side:
            return Action("exit",held,h.state,keep,reason="structure_lost")
        if rule.timing and profit>.45 and h.timing.short == -pos.side:
            return Action("hold",held,h.state,carry,style="protect",reason="short_pullback")
        if profit>.45 and (h.phase=="quiet" or h.failure and rule.name!="no_order"):
            style = "protect"
        elif aligned and h.phase=="sustained" and profit>.25:
            style = "swing"
    kind = "hold"
    if rule.name!="no_size":
        if v.hour == -pos.side and v.h4 != pos.side and pos.size>.3 and rule.name!="no_exit":
            kind = "reduce"
        elif profit>.45 and aligned and pos.size<=rule.size and h.pressure>.06:
            kind = "add"
        elif profit<-.3 and pos.size>.3 and carry<rule.threshold:
            kind = "reduce"
        if rule.name=="late_size":
            requested,b.later = b.later,kind
            kind = requested if requested in ("add","reduce") else "hold"
    if kind=="add" and pending(h,pos.side,rule):
        kind = "hold"
    return Action(kind,held,h.state,carry,.2,style,"manage")
