"""固定原本 exit_research_v2 / edge_study の既登録仮想経路を照合。"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path

from .contracts import finite, require
from .journal import canonical
from .legacy_archive import connect, frozen
from .market_feed import expected_session
from .mesh import economics
from .mesh.entry import point, pay
from .native.exits import exit_path


def gap_allowed(last, at):
    if at - last <= 120:
        return True
    if at - last > 3 * 86400 or "open" in (expected_session(last + 61), expected_session(at - 61)):
        return False
    return all(expected_session(t) != "open" for t in range(int(last) + 90, int(at) - 60, 60))


def edge_reason(position, detail, at, mid, net, peak, base):
    risk = position["risk"]
    if net <= -risk:
        return "stop"
    if position["deadline"] is not None and at >= position["deadline"]:
        return "time"
    arm = position["arm"]
    trail = peak >= risk and peak - net >= risk / 2
    if arm == "TRAIL" and trail:
        return "trail"
    if arm not in ("RULE", "RANDOM_RULE", "HALF"):
        return None
    if position["thesis_at"] is not None and at > position["thesis_at"]:
        return "thesis"
    shift = base - detail["ref"] if arm == "RANDOM_RULE" and "ref" in detail else 0
    side = position["side"]
    if "target" in detail:
        target = detail["target"] + shift
        if arm == "HALF":
            target = (target + base) / 2
        if side * (mid - target) >= 0:
            return "target"
    if "line" in detail and side * (mid - detail["line"] - shift) < 0:
        return "invalidated"
    if position["book"].startswith("GAP/") and trail:
        return "gap_reversal"
    if position["book"].startswith("MONTH/") and net >= risk:
        return "hedge_target"
    return None


def edge_path(position, quotes):
    detail = json.loads(position["detail"])
    first = quotes[0]
    base = economics.middle(first)
    pip = .01 if position["symbol"].endswith("JPY") else .0001
    if (first["ask"] - first["bid"]) / pip > 2.5 and "SPREAD" not in detail.get("flags", []):
        return {"status": "missing"}
    last = first["at"]
    peak = 0.
    for quote in quotes[1:]:
        at = quote["at"]
        if not gap_allowed(last, at):
            return {"status": "missing"}
        last = at
        mid = economics.middle(quote)
        price = position["side"] * (mid - base) * 10000 / base
        spread = (first["ask"] - first["bid"] + quote["ask"] - quote["bid"]) * 5000 / base
        net = price - spread - 1
        peak = max(peak, net)
        reason = edge_reason(position, detail, at, mid, net, peak, base)
        if reason:
            return dict(status="closed", reason=reason, exit_at=at, price_bp=price, spread_bp=spread)
    return {"status": "pending"}


def reconcile(position, quotes, table):
    if position["status"] != "closed":
        return "recorded_" + position["status"]
    if not quotes or not all(economics.valid(q) for q in quotes):
        return "quote_history_missing"
    first = quotes[0]
    if (first["at"] - position["at"] > 120 or first["at"] >= position["deadline"]
            or (first["at"], first["bid"], first["ask"]) !=
               (position["entry_at"], position["bid"], position["ask"])):
        return "entry_unconfirmed"
    if table == "edge_paths":
        result = edge_path(position, quotes)
    else:
        result = exit_path(position["symbol"], "BUY" if position["side"] == 1 else "SELL",
                           position["risk"], position["deadline"], quotes, arm=position["arm"],
                           regime=position["regime"], thesis_at=position["thesis_at"],
                           recorded_thesis_absent=position["thesis_at"] is None)
    if result["status"] != "closed":
        return result.get("reason", result["status"])
    if (result["exit_at"] != position["exit_at"] or result["reason"] != position["reason"]
            or not all(finite(position[k]) and math.isclose(result[k], position[k], abs_tol=1e-8)
                       for k in ("price_bp", "spread_bp"))):
        return "exit_mismatch"
    return "matched"


def delay_control(position, quotes):
    """Fixed deadline, common opportunity, identical friction, no inferred carry."""
    at = position["at"]
    deadline = position["deadline"]
    if deadline <= at + 120 or not all(economics.valid(q) for q in quotes):
        return None
    end = point(quotes, deadline)
    starts = [point(quotes, at + delay, strict=delay == 0) for delay in (0, 60, 120)]
    pip = .01 if position["symbol"].endswith("JPY") else .0001
    if not end or any(not q or q["at"] >= end["at"] or (q["ask"] - q["bid"]) / pip > 2.5
                      for q in starts):
        return None
    if any(b["at"] - a["at"] > 120 for a, b in zip(quotes, quotes[1:]) if b["at"] <= end["at"]):
        return None
    side = "BUY" if position["side"] == 1 else "SELL"
    return [pay(q, end, side, "fixed_deadline")["ev"] for q in starts]


def run(snapshot, output):
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("version") == 1 and manifest.get("status") == "snapshot_verified"
            and not manifest.get("errors"), "unverified_snapshot")
    records = {r["name"]: r for r in manifest["databases"]}
    for name in ("fxii.sqlite3", "nextgen-research.sqlite3"):
        frozen(snapshot / name, records[name])
    partitions = []
    with closing(connect(snapshot / "fxii.sqlite3")) as source, closing(
            connect(snapshot / "nextgen-research.sqlite3")) as paths:
        keys = paths.execute("""SELECT account,server FROM ex2_positions UNION
                                SELECT account,server FROM edge_paths ORDER BY 1,2""")
        for index, key in enumerate(keys, 1):
            partition = {"partition": f"partition-{index:03d}"}
            history = defaultdict(list)
            times = defaultdict(list)
            for quote in source.execute("""SELECT symbol,at,bid,ask FROM ai_quality_quotes
                                          WHERE account=? AND server=? ORDER BY at""", tuple(key)):
                times[quote["symbol"]].append(quote["at"])
                history[quote["symbol"]].append(dict(quote))
            for table in ("ex2_positions", "edge_paths"):
                counts = defaultdict(Counter)
                delays = []
                for position in paths.execute(f"SELECT * FROM {table} WHERE account=? AND server=?", tuple(key)):
                    symbol = position["symbol"]
                    start = bisect_right(times[symbol], position["at"])
                    stop = bisect_right(times[symbol], position["deadline"] + 120)
                    quotes = history[symbol][start:stop]
                    status = reconcile(position, quotes, table)
                    counts[position["arm"]][status] += 1
                    if position["arm"] == "TIME":
                        values = delay_control(position, quotes)
                        if values is not None:
                            delays.append(values)
                partition[table] = dict(counts)
                partition[table + "_delay"] = {
                    "scheduled": sum(counts["TIME"].values()), "matched": len(delays),
                    "mean_price_net_bp": {str(delay): sum(row[i] for row in delays) / len(delays)
                                          if delays else None for i, delay in enumerate((0, 60, 120))}}
            partitions.append(partition)
    result = {"partitions": partitions, "execution": False, "evidence_class": "archived_exit_only"}
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(canonical(result), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.snapshot, args.output)
