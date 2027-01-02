"""Paired counterfactual portfolios. No orders, AI client or automatic promotion."""
from collections import Counter, defaultdict
from dataclasses import asdict
from math import ceil
from statistics import fmean, median
from types import SimpleNamespace

from . import ARMS
from .account import Book
from .evaluation import paired, score
from .market import FILL, NOON
from .opportunity import Payoff, measures
from .alternatives import Comparisons
from .virtual import Activity, Profile, combine, draws, experiment, integrate, outcomes, signal, variants


def ratio(a, b):
    return a/b if b else None


def assess(counts, view, fact, sigma):
    """Predictive diagnostics are kept separate from cash and realised trades."""
    counts["eligible"] += 1
    if view is None:
        counts["unavailable"] += 1
        return
    counts["predicted"] += 1
    counts[view.abstain or "participating"] += 1
    if fact.transition is None:
        counts["event_unscored"] += 1
    else:
        tag = "transition" if fact.transition else "non_event"
        counts[tag] += 1
        counts[tag+"_alarm"] += int(view.alarm)
    move = fact.move_bp
    if move is None:
        counts["price_unscored"] += 1
        return
    pnl = move*view.side - fact.cost_bp
    tag = "loss" if pnl < 0 else "profit"
    counts[tag+"_bp"] += abs(pnl)
    if view.warning:
        counts[tag+"_veto_bp"] += abs(pnl)
    if not move:
        counts["unchanged"] += 1
        return
    hit = int(view.side*move > 0)
    counts["absolute_bp"] += abs(move)
    counts["correct_bp"] += abs(move)*hit
    counts["brier_sum"] += (hit-view.confidence)**2
    groups = ["all", "large" if abs(move) >= 1.28*sigma else "ordinary"]
    if view.confidence >= .70:
        groups.append("high")
    if not view.abstain:
        groups.append("accepted")
    for tag in groups:
        counts[tag] += 1
        counts[tag+"_hit"] += hit


def diagnostics(c):
    return dict(counts=dict(c), **{k+"_accuracy": ratio(c[k+"_hit"], c[k])
                                  for k in ("all", "large", "ordinary", "high", "accepted")},
                weighted_accuracy=ratio(c["correct_bp"], c["absolute_bp"]),
                brier=ratio(c["brier_sum"], c["all"]),
                coverage=ratio(c["predicted"], c["eligible"]),
                transition_recall=ratio(c["transition_alarm"], c["transition"]),
                false_alarm=ratio(c["non_event_alarm"], c["non_event"]),
                loss_amount_avoided=ratio(c["loss_veto_bp"], c["loss_bp"]),
                profit_amount_missed=ratio(c["profit_veto_bp"], c["profit_bp"]))


def distribution(values):
    measured = sorted(v for v in values if v is not None)
    result = dict(n=len(measured), missing=len(values)-len(measured))
    if measured:
        result.update(mean=fmean(measured), median=median(measured),
                      p05=measured[ceil(.05*len(measured))-1], p95=measured[ceil(.95*len(measured))-1])
    return result


def study_results(books, scores, learners, samples, missed, comparisons):
    """Aggregates survive batch compaction. Supplemental marks cannot qualify a trial."""
    counts, risk, gaps = Counter(), Counter(), Counter()
    for model, book in zip(learners, books, strict=True):
        counts.update(model.totals())
        risk.update(book.risk.stats)
        gaps.update({k:v for k,v in book.counts.items() if k.startswith(
            ("missing_", "gap_trigger_", "bid_stop_", "short_gap_", "unresolved_", "cross_held_"))})
    risk.pop("max_loss_streak", None)
    def metric(key):
        return distribution([s["risk"][key] for s in scores])
    unresolved = sum(bool(b.flags or b.pending_fx or b.position and b.position.due)
                     for b in books)
    marks = [r["auxiliary_mark"] for r in scores if r["auxiliary_mark"]]
    bounded = [r["scenario_net_jpy"] if r["scenario_net_jpy"] is not None else
               r["auxiliary_mark"]["net_jpy"] if r["auxiliary_mark"] else None for r in scores]
    return dict(uncertain_quotes=dict(gaps), unresolved=unresolved,
                with_auxiliary_jpy=distribution(bounded),
                auxiliary_only_jpy=distribution([x["net_jpy"] for x in marks]),
                auxiliary_age_minutes=distribution([x["age_minutes"] for x in marks]),
                skill=measures(counts), direct=dict(samples), by_reason=dict(missed),
                paired_candidates=comparisons.report() if comparisons else {},
                risk=dict(totals=dict(risk), underwater_days=metric("longest_underwater_priced_days"),
                          net_per_exposed_day=metric("net_per_exposed_day"),
                          net_per_notional_bp=metric("net_per_notional_bp"),
                          streak=distribution([b.risk.stats["max_loss_streak"] for b in books]),
                          blocked_days=distribution([b.counts["no_feasible_edge"] for b in books])))


def short_curve(book):
    # Full paths are streamed to the sealed audit. Score only requires endpoints.
    if len(book.curve) > 2:
        del book.curve[1]


class Suite:
    def __init__(self, plan, stresses):
        self.plan = plan
        self.config = experiment(**plan["virtual_ai"])
        self.monthly = plan["policy"]["monthly_service_jpy"] + self.config["monthly_ai_jpy"]
        if self.monthly > plan["policy"]["monthly_limit_jpy"] or self.monthly >= plan["capital"]:
            raise ValueError("virtual AI budget or capital exceeded")
        self.weight = self.config["ridge_weight"]
        self.cells = plan.get("_cells", {})
        self.enhanced = any("gap_policy" in v for v in self.cells.values())
        self.learners = {}
        self.review = defaultdict(Comparisons)
        self.counts = defaultdict(Counter)
        self.stresses = stresses
        self.repeats = self.config["repeats"]
        self.activity = Activity()
        self.arms = {}
        self.books = {}
        self.curves = defaultdict(list)
        self.skills = defaultdict(Counter)
        self.actions = defaultdict(Counter)
        self.opportunities = defaultdict(lambda: defaultdict(Counter))
        self.days = Counter()
        for row in self.config["profiles"]:
            profile = Profile(**row)
            modes = variants(profile, self.config["ablate"], self.weight)
            if self.cells:
                modes = [(m, profile) for m in ("full", "blind", "daily_ridge", "gap_stop")]
            for mode, p in modes:
                name = p.name + "/" + mode
                self.arms[name] = mode, p
                monthly = plan["policy"]["monthly_service_jpy"] if mode == "daily_ridge" else self.monthly
                for k in stresses:
                    self.books[name, k] = [
                        Book("virtual/"+name, k, plan["capital"], monthly, gap_stop=(mode=="gap_stop"),
                             rules=self.cells[p.name] if self.enhanced else None)
                        for _ in range(self.repeats)]
                    if self.enhanced:
                        self.learners[name, k] = [Payoff(k) for _ in range(self.repeats)]

    def step(self, today, following, forecast, quotes, swaps, write):
        day = today.day.isoformat()
        labels = self.activity.labels(today)
        if day < self.plan["start"]:
            return
        # Never liquidate at the evaluation boundary or use later quotes.
        if day == self.plan["last"]:
            facts = {}
            self.days["right_censored"] += 1
        elif following is None or following.day.isoformat() > self.plan["last"]:
            raise ValueError("incomplete virtual schedule")
        elif forecast.reason != "ready":
            self.days[forecast.reason] += 1
            facts = {}
        else:
            self.days["ready"] += 1
            facts = outcomes(quotes, following, labels)
        seed = self.plan["seed"]
        closes = today.snapshot(int(today.grid[-1]-today.zero), close=True) if len(today.grid) else {}
        fills = {}
        for trial in range(self.repeats):
            shared = draws(seed, trial, day, "common")[0]
            draw = draws(seed, trial, day, "ranking")[0] if self.enhanced else 0.
            noise = {s: draws(seed, trial, day, s) for s in facts}
            for name, (mode, profile) in self.arms.items():
                raw = {} if mode == "daily_ridge" else {
                    s: signal(profile, mode, forecast.sigma[s], fact, noise[s], shared)
                    for s, fact in facts.items()}
                views = combine({s: v for s, v in raw.items() if v}, profile.network)
                cell = self.cells.get(profile.name, {})
                views = integrate(views, facts.keys(), forecast, cell.get("ridge_weight", self.weight),
                                  mode, cell.get("fusion", "blend"))
                if mode != "daily_ridge":
                    for s, fact in facts.items():
                        assess(self.skills[name], views.get(s), fact, forecast.sigma[s])
                clock = FILL + profile.delay_minutes*60
                if clock not in fills:
                    fills[clock] = today.snapshot(clock)
                self.record(today, day, forecast, quotes, swaps, write, trial, name, views,
                            facts, clock, fills[clock], closes, profile.reverse,
                            following if day < self.plan["last"] else None, draw)
        for key, books in self.books.items():
            values = [b.curve[-1]["equity"] for b in books]
            self.curves[key].append(dict(day=day, equity=None if None in values else fmean(values)))

    def record(self, today, day, forecast, quotes, swaps, write, trial, name, views,
               facts, clock, fills, closes, reverse, following, draw):
        probes = {}
        detail, settlements = [], {}
        for k in self.stresses:
            key = name, k
            book = self.books[key][trial]
            estimates = None
            if self.enhanced:
                model = self.learners[key][trial]
                model.mature(today.day, quotes)
                estimates = model.predict(views)
            decision = book.step(today, forecast, quotes, swaps, views=views, fill_second=clock,
                                 reverse=reverse, fill_quotes=fills, last_quotes=closes,
                                 estimates=estimates, draw=draw)
            if self.enhanced:
                model.remember(today.day, views, fills, estimates)
                if name.endswith("/full"):
                    contrast = self.review[key].observe(decision, today, following, fills, clock, k,
                                                         swaps, book.rules)
                    if contrast:
                        probes[str(k)] = contrast
            short_curve(book)
            if self.cells and decision["equity"] is None:
                book.counts["unpriced_days"] += 1
            if book.trades:
                settlements[str(k)] = book.drain_settlements()
            self.actions[key][decision["intent"]["action"]+"/"+decision["result"]] += 1
            for row in decision["alternatives"]:
                s = row["symbol"]
                c = self.opportunities[key][row["reason"]]
                c["count"] += 1
                if s not in views or facts[s].move_bp is None:
                    c["unscored"] += 1
                else:
                    gain = views[s].side*facts[s].move_bp - k*facts[s].cost_bp
                    c["proxy_bp"] += gain
                    c["positive"] += int(gain > 0)
                    if self.enhanced:
                        c["profit_bp"] += max(0., gain)
                        c["loss_bp"] += max(0., -gain)
                        if decision["entry_context"] and row.get("feasible"):
                            a = self.counts[key]
                            group = "chosen" if row["reason"] == "chosen" else "bypassed"
                            a[group] += 1
                            a[group+"_gain_bp"] += max(0., gain)
                            a[group+"_loss_bp"] += max(0., -gain)
                            if "gain_bp" in row:
                                a[group+"_estimates"] += 1
                                a[group+"_expected_gain_bp"] += row["gain_bp"]
                                a[group+"_expected_loss_bp"] += row["loss_bp"]
            if trial == 0:
                detail.append(decision)
            else:
                detail.append([decision["equity"], decision["intent"]["action"],
                               decision["intent"]["symbol"], decision["result"]])
        record = dict(virtual=name, day=day, trial=trial, fill_second=clock, books=detail)
        if settlements:
            record["settlements"] = settlements
        if probes:
            record["matched"] = probes
        if trial == 0:
            record["signals"] = {s: asdict(v) for s, v in views.items()}
        write(record)

    def finish(self, accounts, goal, ledger):
        results, contrasts = {}, {}
        for key, books in self.books.items():
            name, k = key
            tag = name + "/" + str(k)
            scores = [score(b, goal) for b in books]
            if self.cells:
                for b, row in zip(books, scores):
                    gap = b.streamed["gap_net"]
                    service = b.costs["service_jpy"]
                    row.update(unpriced_days=b.counts["unpriced_days"],
                               gap_closed=b.streamed["gap_closed"], gap_net_jpy=gap,
                               closed_ex_gap_jpy=row["winning_jpy"]+row["losing_jpy"]-gap-service)
            ledger["virtual/"+tag] = dict(mean_curve=self.curves[key],
                                          settlements="decisions.local.jsonl.gz",
                                          trials=[dict(trial=i, summary=r) for i, r in enumerate(scores)])
            nets = [r["scenario_net_jpy"] for r in scores]
            results[tag] = dict(
                monthly_cost_jpy=books[0].service, net_jpy=distribution(nets),
                positive_fraction=sum(x is not None and x > 0 for x in nets)/self.repeats,
                win_rate=distribution([r["win_rate"] for r in scores]),
                closed=distribution([r["closed"] for r in scores]),
                drawdown=distribution([b.max_dd for b in books]),
                annual_percent=distribution([r["scenario_cagr_pct"] for r in scores]),
                goal_gap=distribution([r["gap_to_objective_pct_points"] for r in scores]),
                trades_missing=sum(not r["closed"] for r in scores),
                incomplete=sum(bool(b.flags or b.position or b.pending_fx or b.locked) for b in books),
                actions=dict(self.actions[key]),
                opportunities={reason: dict(v) for reason, v in self.opportunities[key].items()})
            if self.enhanced:
                results[tag]["study"] = study_results(
                    books, scores, self.learners[key], self.counts[key], results[tag]["opportunities"],
                    self.review.get(key))
        frontier = []
        for row in self.config["profiles"]:
            prefix = row["name"] + "/"
            full = prefix+"full"
            positive = True
            for k in self.stresses:
                tag = full+"/"+str(k)
                result = results[tag]
                nets = result["net_jpy"]
                positive &= bool(nets.get("median", 0) > 0 and not nets["missing"] and not result["trades_missing"])
                curve = SimpleNamespace(curve=self.curves[full, k])
                comparisons = {arm: paired(curve, accounts[arm, k], self.plan["seed"]) for arm in ARMS}
                for other in self.arms:
                    if other == full or not other.startswith(prefix):
                        continue
                    control = SimpleNamespace(curve=self.curves[other, k])
                    stats = paired(curve, control, self.plan["seed"])
                    diffs = []
                    for a, b in zip(self.books[full, k], self.books[other, k]):
                        x, y = a.curve[-1]["equity"], b.curve[-1]["equity"]
                        diffs.append(x-y if x is not None and y is not None else None)
                    stats["trial_delta_jpy"] = distribution(diffs)
                    comparisons[other] = stats
                contrasts[tag] = comparisons
            if positive:
                frontier.append(row["name"])
        return dict(synthetic=True, independent=False, execution=False, dispatch=False,
                    system_cost_jpy_month=self.monthly,
                    budget_remaining_jpy_month=self.plan["policy"]["monthly_limit_jpy"]-self.monthly,
                    status="sensitivity_only", config=self.config, days=dict(self.days),
                    decision_rules=self.cells,
                    diagnostics={name: diagnostics(self.skills[name]) for name in self.arms
                                 if self.arms[name][0] != "daily_ridge"},
                    results=results, full_minus_control=contrasts,
                    positive_median_at_all_costs=frontier,
                    incomplete_months=bool(self.plan["coverage"]["missing_by_month"]),
                    holding_limit=False, proxy_horizon_weekdays=1, event_horizon_h4=1)
