"""第2層の確定判断と同じ観測の仮想経路を、判断後に照合する。"""
from collections import Counter, defaultdict
import json
from statistics import mean

from .contracts import finite
from .mesh import core
from .selection import decode_row, digest


def outcome(db, key, decision, option, cutoff):
    row = db.execute(
        """SELECT * FROM mesh_events WHERE account=? AND server=? AND symbol=?
           AND side=? AND at=? AND horizon=? AND received_at<=?""",
        (*key, decision["symbol"], option["side"], option["event_at"],
         option["horizon_seconds"], decision["decided_at"]),
    ).fetchone()
    if row is None:
        return {"status": "missing_event"}
    event = decode_row(row, cutoff)
    signal = event["sources"].get(option["source"], {})
    if signal.get("observation_id") != decision["observation_id"]:
        return {"status": "identity_mismatch"}
    config = option["config"]
    result = core.compose(event, config)
    if result["status"] == "filled":
        known = event["long_known_at" if config["exit"] in core.LONG_EXITS else "known_at"]
        if not decision["decided_at"] < result["entry_at"] <= result["exit_at"] <= known:
            return {"status": "invalid_fill_time"}
        carry = result["nominal_carry_bp"]
        result["with_carry_bp"] = result["ev"] + carry if finite(carry) else None
    return result


def compare(decision, options, results):
    """Compare within a common deadline, direction and risk rule only."""
    selected = decision["option_id"]
    groups = defaultdict(list)
    for option in options:
        config = option["config"]
        horizon = option["horizon_seconds"]
        deadline = max(horizon, core.DAY) if config["exit"] in core.LONG_EXITS else horizon
        groups[option["event_at"], option["side"], horizon, deadline, config["risk"]].append(option)
    comparisons = []
    for group in groups.values():
        ids = sorted(o["option_id"] for o in group)
        if selected is not None and selected not in ids:
            continue
        if any(results[i]["status"] not in ("filled", "cancelled") for i in ids):
            comparisons.append({"ids": ids, "status": "incomplete"})
            continue
        values = {i: results[i]["ev"] for i in ids}
        actual = values[selected] if selected else 0.
        control = min(ids, key=lambda i: digest([decision["observation_id"], i]))
        scores = {o["option_id"]: o["contextual_validation"].get("policy_stress2") for o in group}
        ranked = min(ids, key=lambda i: (-scores[i], i)) if all(map(finite, scores.values())) else None
        carry_net = {i: 0. if results[i]["status"] == "cancelled" else results[i]["with_carry_bp"]
                     for i in ids}
        carry_complete = all(map(finite, carry_net.values()))
        comparisons.append({
            "ids": ids, "status": "matched", "price_net_bp": actual,
            "delta_vs_flat_bp": actual, "delta_vs_equal_weight_bp": actual - mean(values.values()),
            "delta_vs_random_bp": actual - values[control],
            "delta_vs_past_leader_bp": actual - values[ranked] if ranked else None,
            "delta_vs_option_bp": {i: actual - v for i, v in values.items() if i != selected},
            "price_order": sorted(ids, key=lambda i: (-values[i], i)),
            "carry_inclusive_order": sorted(ids, key=lambda i: (-carry_net[i], i)) if carry_complete else None,
            "avoided_bp": mean(max(0., -v) for v in values.values()) if selected is None else None,
            "missed_bp": mean(max(0., v) for v in values.values()) if selected is None else None,
        })
    return comparisons


def report(journal, ledger, cutoff, *, latest_only=False):
    rows = []
    counts = Counter()
    with journal.connect() as audit, ledger.db() as db:
        db.execute("BEGIN")
        order = "ORDER BY d.id DESC LIMIT 1" if latest_only else "ORDER BY d.id"
        pairs = audit.execute("""
            SELECT d.id, d.payload, r.payload AS review FROM decisions d
            LEFT JOIN decisions r ON r.id=d.id-1 AND r.layer='L2_REVIEW'
            WHERE d.layer='L2' AND d.at<=?
        """ + order, (cutoff,))
        for pair in pairs:
            decision = json.loads(pair["payload"])
            review = json.loads(pair["review"] or "{}")
            if "decided_at" not in decision:
                counts["no_valid_model_decision"] += 1
                continue
            ids = set(review.get("permitted_ids", []))
            options = [o for o in review.get("options", []) if o["option_id"] in ids]
            selected = decision["option_id"]
            if (review.get("observation_id") != decision["observation_id"]
                    or not ids or len(options) != len(ids)
                    or selected is not None and selected not in ids):
                counts["unpaired"] += 1
                continue
            counts["selected" if selected else "model_abstained"] += 1
            results = {o["option_id"]: outcome(db, ledger.key, decision, o, cutoff) for o in options}
            independent = review.get("independent", {})
            comparison = None
            if independent.get("status") == "valid":
                alternative = independent["response"]["option_id"]
                comparison = {"model": independent["model"], "selected": alternative,
                              "agreed": selected == alternative,
                              "comparisons": compare(dict(decision, option_id=alternative), options, results)}
            rows.append({"decision_id": pair["id"], "observation_id": decision["observation_id"],
                         "independent": comparison,
                         "mode": decision["mode"], "model": decision["model"], "selected": selected,
                         "outlook": review["outlook"], "results": results,
                         "comparisons": compare(decision, options, results)})
    return {"as_of": cutoff, "counts": dict(counts), "decisions": rows, "execution": False}
