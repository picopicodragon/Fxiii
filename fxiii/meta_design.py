"""Bounded decision language shared by archive screening and full paper replay."""
from collections import Counter
from math import isfinite
from typing import NamedTuple

# All numerical features are known before the current hour's return.
FEATURES = ("lower", "recent", "slow", "ewma", "pool", "rules", "strength",
            "momentum", "breadth", "volume", "request", "stability")
SPLITS = ("always", "trend", "shock", "activity", "conflict", "turn", "volatile")
BASE = dict(split="always", yes=[4, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1],
            no=[4, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1], pause=24, margin=.1)


def validate(program):
    if not isinstance(program, dict) or set(program) != set(BASE):
        raise ValueError("design_fields")
    if (program["split"] not in SPLITS or type(program["pause"]) is not int
            or program["pause"] not in (1, 6, 24, 72, 168)
            or type(program["margin"]) not in (int, float)
            or program["margin"] not in (0, .1, .5)):
        raise ValueError("design_operator")
    for name in ("yes", "no"):
        weights = program[name]
        if (not isinstance(weights, list) or len(weights) != len(FEATURES)
                or not all(type(v) is int and -8 <= v <= 8 for v in weights)
                or not any(weights)):
            raise ValueError("design_weights")
    if program["split"] == "always" and program["yes"] != program["no"]:
        raise ValueError("unused_branch")
    return program


def rule_evidence(rules, facts):
    # One envelope per sign, never a vote per redundant/nested rule.
    pos = neg = 0.
    count = 0
    for r in rules:
        if all(facts.get(k) == v for k, v in r["when"].items()):
            pos = max(pos, r["score"])
            neg = min(neg, r["score"])
            count += 1
    return dict(positive=pos, negative=neg, matches=count,
                conflict=bool(pos and neg), balance=pos + neg)


class View(NamedTuple):
    i: int
    x: tuple
    regimes: tuple
    ready: bool
    stop: str
    reduce: bool
    valid: int
    room: float
    activity_missing: bool


def view(i, sig, minimum, rules):
    f = sig["facts"]
    w = sig["windows"]
    def window(days):
        return w[days] if days in w else w[str(days)]
    stat = window(20)
    evidence = rule_evidence(rules, f)
    alarms = sum((stat.get("cusum", 0) >= 4, stat.get("p_bad", 0) > .85,
                  stat.get("p_change", 0) > .8 and stat.get("ewma", 0) < 0,
                  stat.get("streak", 0) >= 3))
    manual = sig["manual"]
    volume = f.get("volume")
    flags = (True, f.get("regime") == 1, f.get("shock") == 1,
             volume == 1, evidence["conflict"], f.get("turn") == 1,
             f.get("volatility") == 1)
    stop = ("manual" if manual == "stop" else "cost" if f["cost_room"] <= 0
            else "risk" if alarms >= 2 else "")
    ready = (stat["n"] >= minimum and stat["days"] >= 2
             and stat["gaps"] * 9 <= stat["n"])
    def bound(n):
        if n is None:
            return 0.
        if not isfinite(n):
            raise ValueError("nonfinite_feature")
        return min(4., max(-4., n))
    x = tuple(map(bound, (
        stat.get("lower"), window(5).get("lower"), window(60).get("lower"),
        stat.get("ewma"), sig["pool"], evidence["balance"], f.get("strength"),
        f.get("momentum"), (f.get("breadth") or 0) * f["side"], volume,
        int(manual == "use"), -alarms)))
    return View(i, x, flags, ready, stop, manual == "reduce" or sig["crowded"]
                or flags[4], sig["last_valid"], f["room"], volume is None)


def score(program, row):
    branch = row.regimes[SPLITS.index(program["split"])]
    weights = program["yes" if branch else "no"]
    return sum(a*b for a, b in zip(weights, row.x)) / sum(map(abs, weights))


class Selector:
    """No settlement or order authority. A watch rank never grants allocation."""
    def __init__(self, program, switch):
        self.program = validate(program)
        self.switch = switch
        self.stops = {}
        self.states = {}
        self.confirmed = {}
        self.stats = Counter()

    def choose(self, at, rows, previous):
        ranked = []
        decisions = {}
        for r in rows:
            i = r.i
            prior = self.states.get(i, "research")
            edge = score(self.program, r)
            cost = self.switch if previous is not None and i != previous else 0.
            reason = r.stop
            if r.room <= cost and not reason:
                reason = "switch_cost"
            if reason:
                self.stops[i] = at
                self.confirmed.pop(i, None)
            restarting = i in self.stops
            # Positive votes alone cannot turn a losing history into an entry.
            support = max(r.x[0], min(r.x[1], r.x[3]))
            if not reason:
                branch = "yes" if r.regimes[SPLITS.index(self.program["split"])] else "no"
                if r.activity_missing and (self.program["split"] == "activity"
                        or self.program[branch][FEATURES.index("volume")]):
                    reason = "volume_missing"
                elif not r.ready:
                    reason = "support"
                elif restarting and at-self.stops[i] < 3600*self.program["pause"]:
                    reason = "cooldown"
                elif restarting and r.valid <= self.stops[i]:
                    reason = "stale"
                elif edge <= 0 or support <= 0:
                    reason = "edge"
                elif restarting and (r.x[1] <= 0 or r.x[3] <= 0):
                    reason = "recovery"
                elif restarting and r.valid <= self.confirmed.get(i, r.valid):
                    self.confirmed.setdefault(i, r.valid)
                    reason = "confirm"
            if reason and reason != "confirm":
                self.confirmed.pop(i, None)
            if not reason:
                state = "normal" if prior in ("trial", "normal") else "trial"
                self.confirmed.pop(i, None)
                self.stops.pop(i, None)
            elif reason in ("manual", "cost", "switch_cost", "risk", "cooldown"):
                state = "stopped"
            elif prior in ("normal", "trial") and reason == "edge":
                state = "stopped"
                self.stops[i] = at
            else:
                state = "review" if restarting else "waiting"
            self.states[i] = state
            scale = (1. if state == "normal" else .5) if not reason else 0.
            if r.reduce:
                scale *= .5
            decisions[i] = dict(state=state, previous=prior, score=edge, scale=scale,
                alarm=state == "stopped", ready=r.ready, offered=not reason,
                restart=restarting, reason=reason or "eligible", conflict=r.regimes[4],
                activity_missing=r.activity_missing)
            ranked.append((-edge, i))
            self.stats[reason or "eligible"] += 1
            self.stats["conflicts"] += int(r.regimes[4])
        eligible = []
        for rank, (_, i) in enumerate(sorted(ranked), 1):
            decisions[i]["rank"] = rank
            if decisions[i]["offered"]:
                eligible.append(i)
        self.stats["multiple_proposals"] += int(len(ranked) > 1)
        self.stats["competition"] += int(len(eligible) > 1)
        pick = eligible[0] if eligible else None
        if previous in eligible and (decisions[pick]["score"] - decisions[previous]["score"]
                                     <= self.program["margin"]):
            pick = previous
        return pick, decisions
