"""Synthetic information channel. Only View objects may influence trading.

No provider, prompt, headline or recorded forecast is reproduced here.
"""
from collections import deque
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite, log
import re
from statistics import median
from struct import unpack

from . import SYMBOLS
from .decision import ROLL_RESERVE_BP, friction
from .forecast import LABEL
from .market import NOON

FACTORS = ("direction", "tail", "transition", "veto", "confidence", "delay", "network", "reverse")
H4 = 14400


@dataclass(frozen=True)
class Profile:
    name: str
    direction: float
    large_hit: float
    transition_recall: float
    false_alarm: float
    loss_recall: float
    delay_minutes: int
    winner_veto: float = .20
    focus: float = .50
    recognition: float = 1.
    threshold: float = .50
    day_share: float = .25
    unavailable: float = 0.
    network: float = .25
    reverse: bool = True

    @property
    def ordinary(self):
        return (self.direction - .2 * self.large_hit) / .8


def presets():
    return [asdict(p) for p in (
        Profile("A", .55, .65, .60, .15, .40, 60),
        Profile("B", .60, .70, .70, .10, .55, 30),
        Profile("C", .65, .80, .80, .05, .70, 5),
    )]


def experiment(profiles, repeats, ablate=(), monthly_ai_jpy=0, ridge_weight=0.):
    """Validate before reading the archive and again before replay."""
    if type(ridge_weight) not in (int, float) or not 0 <= ridge_weight < 1:
        raise ValueError("ridge share must be in [0, 1)")
    if type(monthly_ai_jpy) is not int or monthly_ai_jpy < 0:
        raise ValueError("invalid virtual AI fee")
    if type(repeats) is not int or not 1 <= repeats <= 1024:
        raise ValueError("explicit virtual repeat count required (1..1024)")
    if not isinstance(ablate, (list, tuple)) or any(x not in FACTORS for x in ablate) or len(set(ablate)) != len(ablate):
        raise ValueError("unknown or repeated ablation")
    if not isinstance(profiles, list) or not profiles or len(profiles)*repeats*(2+len(ablate)+2*bool(ridge_weight)) > 4096:
        raise ValueError("virtual experiment size")
    validated = {}
    for item in profiles:
        if not isinstance(item, dict):
            raise ValueError("profile schema")
        try:
            p = Profile(**item)
        except TypeError as exc:
            raise ValueError("profile schema") from exc
        if (not isinstance(p.name, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,23}", p.name)
                or p.name in validated or type(p.reverse) is not bool
                or type(p.delay_minutes) is not int or not 0 <= p.delay_minutes <= 360):
            raise ValueError("profile name, timing or reversal")
        for key, value in asdict(p).items():
            if key not in ("name", "delay_minutes", "reverse"):
                if type(value) not in (int, float) or not 0 <= value <= 1 or not isfinite(value):
                    raise ValueError("probability: " + key)
        if not 0 <= p.ordinary <= 1 or p.direction < .5 or p.threshold < .5:
            raise ValueError("infeasible directional probabilities")
        validated[p.name] = asdict(p)
    return dict(profiles=list(validated.values()), repeats=repeats, ablate=list(ablate),
                monthly_ai_jpy=monthly_ai_jpy, ridge_weight=ridge_weight)


def variants(profile, ablate, ridge_weight=0.):
    yield "full", profile
    yield "blind", profile
    if ridge_weight:
        yield "ai_only", profile
        yield "daily_ridge", profile
    for factor in ablate:
        if factor == "delay":
            p = replace(profile, delay_minutes=0)
        elif factor == "reverse":
            p = replace(profile, reverse=False)
        elif factor == "network":
            p = replace(profile, network=0.)
        elif factor == "confidence":
            p = replace(profile, focus=0., threshold=.5)
        elif factor == "tail":
            p = replace(profile, large_hit=profile.direction)
        else:
            p = profile
        yield "without_" + factor, p


def windows(days, enabled):
    """Buffer one session only for explicitly counterfactual plans."""
    if not enabled:
        for current in days:
            yield current, None
        return
    iterator = iter(days)
    current = next(iterator, None)
    while current is not None:
        following = next(iterator, None)
        yield current, following
        current = following


def bar(session, symbol, begin):
    grid, rows = session.path(symbol, begin, begin+H4)
    if rows is None or not len(rows) or not {"ticks", "bh"}.issubset(rows.dtype.names):
        return None
    import numpy as np
    times = rows["t"]
    if (len(grid)-len(rows) > 5 or len(rows) > len(grid) or times[0]-grid[0] > 300
            or grid[-1]-times[-1] > 300 or (np.diff(times) > 360).any() or (rows["ticks"] <= 0).any()):
        return None
    return log(float(rows["bh"].max()) / float(rows["bl"].min())) * 10000, int(rows["ticks"].sum())


def active(history, current):
    if current is None or len(history) != 30 or None in history:
        return None
    scale = median(x[0] for x in history)
    if scale <= 0:
        return None
    return current[0] >= 1.5*scale and current[1] >= 1.25*median(x[1] for x in history)


class Activity:
    def __init__(self):
        self.history = {s: deque(maxlen=30) for s in SYMBOLS}

    def labels(self, session):
        labels = {}
        for s, history in self.history.items():
            prior = None
            for start in range(0, 86400, H4):
                if not len(session.grid) or session.grid[0] >= session.zero+start+H4 or session.grid[-1] < session.zero+start:
                    continue
                item = bar(session, s, start)
                if start == NOON-H4:
                    prior = active(history, item)
                elif start == NOON and prior is False:
                    labels[s] = active(history, item)
                history.append(item)
        return labels


@dataclass(frozen=True)
class Outcome:
    move_bp: float | None
    cost_bp: float | None
    transition: bool | None


def outcomes(quotes, following, labels):
    future = following.snapshot(NOON-60, close=True)
    truth = {}
    for s, q in quotes.items():
        end = future.get(s)
        move = log(end.mid / q.mid) * 10000 if end else None
        cost = (friction(q)+friction(end))/2 + ROLL_RESERVE_BP if end else None
        truth[s] = Outcome(move, cost, labels.get(s))
    return truth


@dataclass(frozen=True)
class View:
    side: int
    confidence: float | None
    alarm: bool
    warning: bool
    expected_bp: float
    abstain: str


def draws(seed, trial, day, symbol):
    raw = sha256(f"virtual1/{seed}/{trial}/{day}/{symbol}".encode()).digest()
    return tuple(v / 2**32 for v in unpack(">8I", raw))


def conditional(probability, focus, high):
    # A quarter of predictions carry more information. Preserve the marginal.
    up = focus * min(1-probability, 3*probability)
    return probability + (up if high else -up/3)


def signal(profile, mode, sigma, truth, u, shared):
    """Perturb labels. Never expose whether tomorrow's quotes exist."""
    if u[0] < profile.unavailable:
        return None
    high = u[1] < .25
    # The underlying skill group never changes with recognition. Only its report
    # can be confused. A blind guess has the same one-quarter high prior.
    bits = int(u[7] * 2**32)
    reported = high if (bits >> 2) < profile.recognition * 2**30 else (bits & 3) == 0
    confidence = conditional(profile.direction, profile.focus, reported)
    coin = shared if u[2] < profile.day_share else u[3]
    blind = mode == "blind"
    move = truth.move_bp
    side = 1 if u[4] < .5 else -1
    if not blind and mode != "without_direction" and move:
        hit = profile.large_hit if abs(move) >= 1.28*sigma else profile.ordinary
        correct = coin < conditional(hit, profile.focus, high)
        side = 1 if (move > 0) == correct else -1
    event = truth.transition
    alarm_p = .1*profile.transition_recall + .9*profile.false_alarm
    if not blind and event is not None:
        alarm_p = profile.transition_recall if event else profile.false_alarm
    alarm = mode != "without_transition" and u[5] < alarm_p
    veto_p = .5*(profile.loss_recall + profile.winner_veto)
    if not blind and move is not None:
        veto_p = profile.loss_recall if side*move < truth.cost_bp else profile.winner_veto
    warning = mode != "without_veto" and u[6] < veto_p
    edge = max(0., 2*confidence-1) * sigma * .8 * (1.35 if alarm else 1.)
    abstain = "loss_warning" if warning else "low_confidence" if confidence < profile.threshold else ""
    return View(side, confidence, alarm, warning, side*edge, abstain)


def integrate(views, symbols, forecast, weight, mode, fusion="blend"):
    """Use only known panel predictions. Preserve vetoes even under disagreement."""
    if not symbols or mode == "ai_only" or (mode != "daily_ridge" and not weight):
        return views
    if fusion not in ("blend", "confirm", "attenuate"):
        raise ValueError("unknown integration method")
    if not views and mode != "daily_ridge":
        return views
    ridge = forecast.predictions["ridge"]
    technical = {s: (ridge[s[:3]]-ridge[s[3:]])/LABEL for s in symbols}
    if mode == "daily_ridge":
        return {s: View(1 if edge > 0 else -1 if edge < 0 else 0, None, False, False,
                        edge, "" if edge else "flat_forecast") for s, edge in technical.items()}
    result = {}
    for s, v in views.items():
        edge = (1-weight)*v.expected_bp + weight*technical[s]
        if v.abstain:
            result[s] = v
        elif fusion == "confirm":
            result[s] = v if v.side*technical[s] > 0 else replace(v, abstain="technical_conflict")
        elif fusion == "attenuate":
            scale = 1. if v.side*technical[s] > 0 else 1.-weight
            result[s] = replace(v, expected_bp=v.expected_bp*scale)
        elif v.side*edge <= 0:
            result[s] = replace(v, abstain="technical_conflict")
        else:
            result[s] = replace(v, expected_bp=edge)
    return result


def combine(views, weight):
    """Other simultaneous forecasts can temper an edge, never invert a veto."""
    if not weight:
        return views
    totals, counts = {}, {}
    for s, v in views.items():
        if not v.abstain:
            for c, sign in ((s[:3], 1), (s[3:], -1)):
                totals[c] = totals.get(c, 0.) + sign*v.expected_bp
                counts[c] = counts.get(c, 0) + 1
    result = dict(views)
    for s, v in views.items():
        a, b = s[:3], s[3:]
        if v.abstain or min(counts[a], counts[b]) < 2:
            continue
        cross = ((totals[a]-v.expected_bp)/(counts[a]-1) -
                 (totals[b]+v.expected_bp)/(counts[b]-1))
        edge = (1-weight)*v.expected_bp + weight*cross
        if edge*v.side <= 0:
            result[s] = replace(v, abstain="currency_conflict")
        else:
            result[s] = replace(v, expected_bp=edge)
    return result
