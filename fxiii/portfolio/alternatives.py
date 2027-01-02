"""Matched decision diagnostics. Shadow probes never feed the policy or change equity."""
from collections import Counter, defaultdict

from .account import Book, Position
from .decision import Intent, fill_terms, rate
from .market import NOON


def probe(row, resources, session, tomorrow, fills, second, stress, swaps, rules):
    """One isolated entry up to the next decision. Never assume a missing quote fills."""
    symbol, edge = row["symbol"], row["expected_bp"]
    side = 1 if edge > 0 else -1
    intent = Intent("enter", "probe", symbol, side, row["units"], row["stop_bp"],
                    row["reference"], abs(edge), row["risk_scale"])
    terms, status = fill_terms(intent, fills, *resources, stress, days=1)
    result = dict(symbol=symbol, reason=row["reason"], status=status)
    if not terms:
        return result
    # No access to the real book after the decision. Same sizing, clock,
    # entry restrictions, rollover, conversion and protective stop logic.
    b = Book("probe", stress, resources[0], 0, rules=rules)
    basis = terms["units"]*terms["entry"]*rate(symbol, fills, -1)
    b.position = Position(**terms, opened=session.zero+second, basis=basis)
    result["units"] = terms["units"]
    b.guard(session, second, 86400)
    if b.position:
        b.rollover(session.day, swaps)
        b.guard(tomorrow, 0, NOON)
    if b.position and not b.position.due:
        # Use the final observed tick of the decision minute on both legs.
        t = tomorrow.zero+NOON-60
        q = tomorrow.at(symbol, t, close=True) if t in tomorrow.grid else None
        if q:
            value = b.mark(tomorrow.snapshot(NOON-60, close=True))
            if value is not None:
                result.update(status="marked", net_jpy=value-b.capital)
    if b.trades:
        trade, = b.trades
        result.update(status=trade["reason"], net_jpy=trade["net_jpy"])
    elif "net_jpy" not in result:
        result["status"] = "unpriced"
    result["reserve"] = bool(b.flags["missing_swap"])
    result["uncertain"] = bool(b.flags["unobserved_position"] or b.flags["uncertain_stop_windows"]
                               or b.flags["unresolved_hold"] or b.flags["indirect_support"])
    return result


class Comparisons:
    def __init__(self):
        self.rows = defaultdict(Counter)

    def observe(self, decision, session, tomorrow, fills, second, stress, swaps, rules):
        ctx = decision["entry_context"]
        if ctx is None or tomorrow is None:
            return None
        eligible = [r for r in decision["alternatives"] if r.get("feasible")]
        chosen = next((r for r in eligible if r["reason"] == "chosen"
                       or r["reason"].startswith("unfilled_")), None)
        other = min((r for r in eligible if r["reason"] == "alternative"),
                    key=lambda r:r["rank"], default=None)
        veto = max((r for r in eligible if r["reason"] in
                    ("loss_warning", "expected_loss", "cash_preferred", "low_confidence",
                     "technical_conflict", "currency_conflict")),
                   key=lambda r:(r["cash_per_bp"]*r["edge_bp"],r["symbol"]), default=None)
        if other is None and veto is None:
            return None

        def evaluate(row):
            return probe(row, ctx, session, tomorrow, fills, second, stress, swaps, rules)

        current = evaluate(chosen) if chosen else dict(status="cash", net_jpy=0.)
        result = {"policy": current}
        for label, row in (("alternative", other), ("rejected", veto)):
            if row is None:
                continue
            candidate = evaluate(row)
            result[label] = candidate
            tag = ("entry" if chosen else "cash") + "/" + row["reason"]
            c = self.rows[tag]
            c["scheduled"] += 1
            c["policy_"+current["status"]] += 1
            c["probe_"+candidate["status"]] += 1
            if "net_jpy" not in current or "net_jpy" not in candidate:
                c["not_comparable"] += 1
                continue
            delta = current["net_jpy"] - candidate["net_jpy"]
            c["paired"] += 1
            c["policy_better"] += int(delta > 0)
            c["alternative_better"] += int(delta < 0)
            c["delta_jpy"] += delta
            c["regret_jpy"] += max(0., -delta)
            c["avoided_jpy"] += max(0., -candidate["net_jpy"])
            c["missed_jpy"] += max(0., candidate["net_jpy"])
            if current.get("uncertain") or candidate.get("uncertain"):
                c["path_uncertain"] += 1
            elif current.get("reserve") or candidate.get("reserve"):
                c["assumed_swap"] += 1
            else:
                c["observed_swap_or_no_roll"] += 1
                c["observed_delta_jpy"] += delta
        return result

    def report(self):
        return {name: dict(c, mean_delta_jpy=c["delta_jpy"]/c["paired"] if c["paired"] else None)
                for name,c in self.rows.items()}
