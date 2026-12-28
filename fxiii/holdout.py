"""事前登録した同一観測集合での研究用反証。取引権限は生成しない。"""
from collections import defaultdict
from statistics import mean

from .contracts import finite, pair, require
from .native import shadow
from .mesh import core, rrl


def paired_native(samples, now):
    """同一局面、銘柄、方向、リスク単位、費用規則ごとに呼び出す。"""
    opportunities = defaultdict(dict)
    scope = None
    for row in samples:
        book = row["strategy"]
        identity = row["observation_id"]
        current = (row["regime"], row["symbol"], row["side"], row["risk_unit"], row["cost_policy"])
        require(row["evidence_class"] == "prospective_native" and book in shadow.FIXED
                and pair(row["symbol"]) and row["side"] in ("BUY", "SELL")
                and all(isinstance(v, str) and v for v in (*current, identity))
                and (scope is None or scope == current), "invalid_common_scope")
        scope = current
        require(book not in opportunities[identity], "duplicate_arm")
        require(finite(row["opened"]) and finite(row["deadline"])
                and 0 < row["opened"] <= now and row["opened"] < row["deadline"], "invalid_window")
        opportunities[identity][book] = row

    complete = []
    for identity, arms in opportunities.items():
        if set(arms) != set(shadow.FIXED):
            continue
        windows = {(r["opened"], r["deadline"]) for r in arms.values()}
        if len(windows) != 1:
            continue
        opened, deadline = windows.pop()
        if deadline > now or any(not finite(r.get("known_at")) or r["known_at"] > now for r in arms.values()):
            continue
        if any(not finite(r.get("closed")) or not finite(r.get("net_r"))
               or not opened < r["closed"] <= deadline or r["closed"] > r["known_at"]
               for r in arms.values()):
            continue
        complete.append((opened, identity, max(deadline, *(r["known_at"] for r in arms.values())), arms))

    independent = []
    until = 0
    for opened, identity, end, arms in sorted(complete):
        if opened > until:
            independent.append((identity, arms))
            until = end
    result = {"observed": len(opportunities), "common": len(complete),
              "nonoverlap": len(independent), "winner": None, "execution": False}
    if len(independent) < shadow.TRAIN + shadow.HOLDOUT:
        return result
    train = independent[:shadow.TRAIN]
    test = independent[shadow.TRAIN:shadow.TRAIN + shadow.HOLDOUT]
    training = {b: mean(a[b]["net_r"] for _, a in train) for b in shadow.FIXED}
    leader = max(shadow.FIXED, key=lambda b: (training[b], b))
    actual = mean(a[leader]["net_r"] for _, a in test)
    baseline = mean(a[b]["net_r"] for _, a in test for b in shadow.FIXED)
    result.update(leader=leader, holdout_ids=[key for key, _ in test],
                  leader_r=actual, equal_weight_r=baseline, delta_r=actual - baseline)
    if training[leader] > 0 and actual > max(0, baseline):
        result["winner"] = leader
    return result


def block_summary(values):
    if not values:
        return {"blocks": 0, "mean_bp": None, "without_best_bp": None}
    remaining = list(values)
    remaining.remove(max(remaining))
    return {"blocks": len(values), "mean_bp": mean(values),
            "without_best_bp": mean(remaining) if remaining else None}


def rrl_review(rows, start, now):
    """One registered model and symbol, including every scheduled observation."""
    days = defaultdict(list)
    seen = set()
    scope = None
    holdout = warm = 0
    for row in rows:
        current = (row["model"], row["symbol"])
        at = row["at"]
        identity = row["observation_id"]
        require(current[0] in rrl.MODELS and pair(current[1]) and scope in (None, current)
                and isinstance(identity, str) and identity and identity not in seen
                and finite(at) and start <= at <= now, "invalid_rrl_schedule")
        scope = current
        seen.add(identity)
        if rrl.phase_for(start, int(at // 3600)) != "holdout":
            continue
        holdout += 1
        if (not finite(row.get("trained_at")) or not start <= row["trained_at"] < at
                or type(row.get("training_count")) is not int or row["training_count"] < rrl.MIN_TRAIN):
            continue
        warm += 1
        if (not finite(row.get("known_at")) or not at < row["known_at"] <= now
                or not finite(row.get("stress3")) or not finite(row.get("momentum_stress3"))):
            continue
        absolute = row["stress3"]
        days[int(at // core.DAY)].append((absolute, absolute - row["momentum_stress3"]))
    report = {"scheduled": len(seen), "holdout": holdout, "warm": warm,
              "matched": sum(map(len, days.values())), "execution": False}
    for index, name in enumerate(("vs_flat", "vs_momentum")):
        weekly = defaultdict(list)
        daily = []
        for day, observations in days.items():
            value = mean(x[index] for x in observations)
            daily.append(value)
            weekly[(day + 3) // 7].append(value)
        report[name] = {"daily": block_summary(daily),
                        "weekly": block_summary([mean(v) for v in weekly.values()])}
    return report


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from .journal import canonical

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    require(finite(data["as_of"]), "invalid_cutoff")
    if data["kind"] == "native":
        result = paired_native(data["rows"], data["as_of"])
    else:
        require(data["kind"] == "rrl" and finite(data["start"]) and data["start"] <= data["as_of"],
                "invalid_review")
        result = rrl_review(data["rows"], data["start"], data["as_of"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "holdout.local.json").write_text(canonical(result), encoding="utf-8")
