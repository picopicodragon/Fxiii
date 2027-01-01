"""Frozen correlation designs and descriptive, campaign-wide screening rules."""
from hashlib import sha256
import json
import math
import re
import statistics

from .contracts import finite, pair, require
from .mt4_bars import SECONDS

CAP = 96
ROLES = ("explore", "deepen", "combine", "refute", "alternative", "synthesize")
FEATURES = {"peak", "trough", "surge", "quiet", "stall", "up", "down", "high", "low"}
OUTCOMES = {"rise", "fall", "move", "return", "high", "low"}
SAFETY = dict(execution=False, dispatch=False, promotable=False, independent=False)


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return sha256(encode(obj).encode()).hexdigest()


def slot(n):
    require(type(n) is int and 1 <= n <= CAP, "round_limit")
    return dict(number=n, generation=(n-1)//24+1, cycle=(n-1)//6+1,
                role=ROLES[(n-1)%6], reset=n > 1 and (n-1)%24 == 0)


def unique(items, allowed):
    return (isinstance(items, list) and items and all(allowed(x) for x in items)
            and len(items) == len(set(items)))


def exact(obj, keys):
    require(isinstance(obj, dict) and set(obj) == set(keys.split()), "fields")


def narrative(obj, keys):
    for k in keys.split():
        require(isinstance(obj[k], str) and 0 < len(obj[k].strip()) <= 4000, k)


def normalize(spec):
    """One predeclared contrast. No code, paths, or inferred parameter grids."""
    exact(spec, "source pairs frame train check given signal outcome horizon match bands inside")
    src, tf = spec["source"], spec["frame"]
    require(isinstance(src, str) and re.fullmatch(r"H|R|P[0-9]{4,6}", src), "source")
    require(unique(spec["pairs"], pair) and len(spec["pairs"]) <= 36, "pairs")
    require(tf in SECONDS, "frame")
    for name in ("train", "check"):
        require(unique(spec[name], lambda v: type(v) is int and 1 <= v <= 3), "periods")
    require(max(spec["train"]) < min(spec["check"]), "overlap")
    require(spec["bands"] == [] or unique(spec["bands"], lambda x: type(x) is int and 0 <= x <= 2),
            "rate_bands")
    require(spec["match"] in ("pair", "hour", "hour_range"), "match")
    require(spec["inside"] is None or (spec["inside"] in ("M5","M15","H1","H4","D1")
            and SECONDS[tf] < SECONDS[spec["inside"]]), "inside")
    require(spec["outcome"] in OUTCOMES, "outcome")
    h = spec["horizon"]
    require(type(h) is int and 0 <= h <= 48 and (h or spec["outcome"] in ("high","low")), "horizon")
    for k in ("given", "signal"):
        require(isinstance(spec[k], list) and len(spec[k]) <= 10, k)
        for item in spec[k]:
            exact(item, "frame kind lag threshold")
            kind, lag, value = item["kind"], item["lag"], item["threshold"]
            require(item["frame"] in SECONDS and kind in FEATURES, "feature")
            require(type(lag) is int and 0 <= lag <= 12, "lag")
            if kind in ("surge", "quiet", "stall"):
                require(finite(value) and 0 < value <= 100, "threshold")
            else:
                require(value is None, "no_threshold")
    items = spec["given"] + spec["signal"]
    require(spec["signal"] and len(set(map(encode, items))) == len(items), "signals")
    return {k: sorted(v, key=encode) if isinstance(v, list) else v for k,v in spec.items()}


def validate(config, previous, blind):
    exact(config, "round approach hypotheses")
    require(type(config["round"]) is int and config["round"] == len(previous)+1, "stale_plan")
    narrative(config, "approach")
    tests = config["hypotheses"]
    require(isinstance(tests, list) and 1 <= len(tests) <= 64, "test_count")
    parents = {str(old["number"])+"/"+h["id"] for old in previous
               for h in old["plan"]["hypotheses"]}
    ids, seen = set(), set()
    for h in tests:
        exact(h, "id parent claim reason reject_if direction min_effect min_obs design")
        name = h["id"]
        require(isinstance(name, str) and re.fullmatch("[a-zA-Z0-9_-]{1,48}", name)
                and name not in ids, "id")
        ids.add(name)
        require(h["parent"] is None or (not blind and h["parent"] in parents), "parent")
        narrative(h, "claim reason reject_if")
        require(type(h["direction"]) is int and h["direction"] in (-1, 1), "direction")
        require(finite(h["min_effect"]) and h["min_effect"] >= 0, "effect")
        require(type(h["min_obs"]) is int and h["min_obs"] >= 30, "size")
        h["design"] = normalize(h["design"])
        key = digest(h["design"])
        require(key not in seen, "duplicate_design")
        seen.add(key)
    return config


def pool(parts, periods):
    """Weight each calendar quarter equally, clustering all currencies together."""
    blocks = {}
    for part in parts:
        for row in part:
            if row["period"] in periods:
                acc = blocks.setdefault(row["quarter"], [0, 0, 0., 0.])
                for i, key in enumerate(("events", "controls", "treated_sum", "expected_sum")):
                    acc[i] += row[key]
    if not blocks:
        return dict(quarters=0, events=0, controls=0, delta=None, se=None)
    a, b, left, right = zip(*blocks.values())
    changes = [(u-v)/w for u,v,w in zip(left,right,a)]
    n = len(changes)
    return dict(quarters=n, events=sum(a), controls=sum(b), delta=statistics.mean(changes),
                se=statistics.stdev(changes)/math.sqrt(n) if n > 1 else None)


def evaluate(h, parts, count):
    d = h["design"]
    train, check = (pool(parts, d[k]) for k in ("train","check"))
    by_period = {str(i): pool(parts,[i]) for i in d["train"]+d["check"]}
    # One fixed family budget for each round, including failures and repetitions.
    budget = 0.05 / (CAP*count)
    enough = all(min(g["events"], g["controls"]) >= h["min_obs"] and g["quarters"] >= 12
                 for g in (train, check)) and all(g["events"] for g in by_period.values())
    consistent = enough and all(h["direction"]*g["delta"] > h["min_effect"] for g in by_period.values())
    p = None
    if enough and check["se"] > 0:
        z = (h["direction"]*check["delta"] - h["min_effect"]) / check["se"]
        p = math.erfc(z / math.sqrt(2))/2
    return dict(id=h["id"], design=digest(d), train=train, check=check, periods=by_period,
                p_approx=p, budget=budget, consistent=bool(consistent),
                screen=bool(consistent and p is not None and p <= budget), **SAFETY)
