"""Offline, frozen alternatives for the second layer. No order interfaces."""
from collections import Counter, defaultdict
from math import sqrt
from random import Random

from . import mt4_bars as mt

BASE = "ATR_BRACKET"
# Independent common random numbers across candidate-sampler seeds and variants.
CONTROL_SEED = 514
PRIMARY = ("context", "edge", "paired", "recent", "confirm")
AXES = ("cost", "volume", "alignment", "reversal", "session", "symbol", "regime", "vote", "cost_volume")
SHADOW = ("blind", "single", "edge", "paired", "recent", "confirm", "passed", "runner")


def options(raw, arms):
    if (not isinstance(raw, dict) or set(raw)-{"primary", "axes", "days"}
            or raw.get("primary") not in PRIMARY or BASE not in arms):
        raise ValueError("decision_protocol")
    axes = raw.get("axes", list(AXES))
    days = raw.get("days", 5)
    if (not isinstance(axes, list) or not axes or any(k not in AXES for k in axes)
            or len(set(axes)) != len(axes) or type(days) is not int or not 3 <= days <= 60):
        raise ValueError("decision_features")
    return dict(primary=raw["primary"], axes=sorted(axes), days=days)


def features(at, row, side, fee):
    """Use confirmed inputs shared by all aliases of a physical path."""
    width = row["atr"] * 10000 / row["price"]
    ratio = row["volume"].get("H1")
    rel = row["relative"]
    frames = row["frames"]
    strength = "?" if rel is None else "+" if side*rel > 0 else "-" if side*rel < 0 else "0"
    direction = "+" if side*row["slow"] > 0 else "-" if side*row["slow"] < 0 else "0"
    fast = "+" if side*row["fast"] > 0 else "-" if side*row["fast"] < 0 else "0"
    facts = dict(cost="small" if width <= fee else "mid" if width <= 3*fee else "wide",
                volume="missing" if ratio is None else "thin" if ratio < .7 else
                       "low" if ratio <= 1 else "high" if ratio <= 1.5 else "surge",
                alignment="missing" if set(frames) != set(mt.SECONDS) else
                          "aligned" if mt.aligned(frames, side, "aligned") else "other",
                reversal=direction+fast+strength, session=mt.broker_time(at)//28800 % 3,
                regime=row["regime"], width=width)
    facts["cost_volume"] = facts["cost"]+"/"+facts["volume"]
    return facts


def daily(rows, minimum, days, recent):
    """One mean per broker day. Recent weights use only dates in training."""
    if len(rows) < days or sum(v[0] for v in rows.values()) < minimum:
        return None
    last = max(rows)
    weights = [(2**(-(last-day)/20) if recent else 1., total/n)
               for day, (n, total) in rows.items()]
    mass = sum(w for w, _ in weights)
    effective = mass**2 / sum(w*w for w, _ in weights)
    if effective < days-1e-8:
        return None
    mean = sum(w*y for w, y in weights)/mass
    error = sqrt(sum(w*(y-mean)**2 for w, y in weights)/mass/(effective-1))
    return dict(days=len(rows), effective=effective, mean=mean, error=error, lower=mean-2*error)


class Trial:
    def __init__(self, cfg, minimum, fee, seed, frozen=None):
        self.cfg, self.minimum, self.fee = cfg, minimum, fee
        self.model = None if frozen is None else {tuple(k): v for k, v in frozen}
        self.seed = seed
        self.rows = defaultdict(dict)
        self.reasons = Counter()
        self.margins = Counter()
        self.audit_rows = defaultdict(Counter)
        self.mix = defaultdict(Counter)
        self.totals = defaultdict(Counter)
        self.joint = defaultdict(dict)
        self.deltas = defaultdict(Counter)
        self.observations = 0
        self.states = {}
        self.transitions = Counter()
        self.previous_edges = set()
        self.last_at = None
        self.attribution = defaultdict(Counter)

    def keys(self, rep, arm, f):
        yield rep, arm, "all", "*"
        for axis in self.cfg["axes"]:
            if axis != "vote" or axis in f:
                yield rep, arm, axis, f[axis]

    def learn(self, key, group):
        if self.model is not None:
            raise ValueError("frozen")
        # Once per physical path, never multiply by the number of strategies.
        if not any(tag[-1] for tag in group["entries"]):
            return
        at, _, _, rep = key
        day = mt.broker_time(at)//86400
        labels = group["usable"]
        for arm, bp in labels.items():
            indices = list(self.keys(rep, arm, group["facts"]))
            if "vote" in self.cfg["axes"]:
                indices.extend((rep, arm, "vote", v) for v in sorted(group["votes"]))
            for index in indices:
                self.add(index, day, bp)
                if arm != BASE and BASE in labels:
                    self.add(("pair", *index), day, bp-labels[BASE])

    def add(self, index, day, value):
        row = self.rows[index].setdefault(day, [0, 0.])
        row[0] += 1
        row[1] += value

    def export(self):
        result = []
        for index, rows in self.rows.items():
            stats = {name: daily(rows, self.minimum, self.cfg["days"], recent)
                     for name, recent in (("full", False), ("recent", True))}
            if stats["full"]:
                result.append([index, stats])
        return result

    def score(self, rep, arm, facts, window="full", paired=False):
        # Shrink each feature to the unconditional estimate. Use the largest
        # supported contrast only; correlated votes never stack.
        def get(index):
            k = ("pair", *index) if paired else index
            return self.model.get(k, {}).get(window)
        keys = iter(self.keys(rep, arm, facts))
        base = get(next(keys))
        if not base:
            return None
        best = (0., "all", 0., base["lower"])
        for k in keys:
            cell = get(k)
            if not cell:
                continue
            weight = cell["effective"]/(cell["effective"]+20)
            change = max(0., abs(cell["mean"]-base["mean"])-2*(cell["error"]+base["error"]))
            if change:
                best = max(best, (weight*change, k[2], weight,
                              (1-weight)*base["lower"]+weight*cell["lower"]))
        return dict(axis=best[1], weight=best[2], lower=best[3], support=best[0])

    def choose(self, study, at, eligible, available, facts, choices, tags, prior):
        self.observations += 1
        rng = Random(f"blind/{self.seed}/{at}")
        jitter = {}
        edges = set()
        primary = self.cfg["primary"]
        ranks = defaultdict(dict)
        switch_fee = study.cfg["switch_bp"]

        def submit(name, offer, arm, score, info, switch=None):
            path = (offer.symbol, offer.side, study.reps[offer.i], arm)
            if switch is None:
                switch = switch_fee if prior.get(name) not in (None, (offer.i, arm)) else 0.
            # Resolve ties once per distinct path, independently of alias count.
            if path not in jitter:
                cfg = study.panel[offer.i]
                shape = (cfg["delay"], cfg["stop"], cfg["target"])
                jitter[path] = Random(f"ties/{self.seed}/{at}/{offer.symbol}/{offer.side}/{shape}/{arm}").random()
            rank = (score, jitter[path], -offer.i, offer.symbol, offer.side, arm)
            table = ranks[name]
            if path not in table or table[path]["rank"] < rank:
                table[path] = dict(offer=offer.__dict__, arm=arm, rank=rank, switch=switch, basis=info)

        unique = {}
        estimates = {}
        for k, offer in eligible.items():
            s, side, i = k
            rep = study.reps[i]
            f = facts[s, side]
            if "vote" in self.cfg["axes"]:
                f = dict(f, vote=study.panel[i]["signal"]+"/"+offer.relation)
            vote = {"agree": 1, "oppose": -1}.get(offer.relation, 0)
            if study.panel[i]["policy"] == "contrarian":
                vote = -vote
            for arm in available[s]:
                if arm == BASE:
                    cfg = study.panel[i]
                    unique.setdefault((s, side, cfg["delay"], cfg["stop"], cfg["target"]), offer)
                    submit("single", offer, arm, vote, {"axis": "vote"})
                path = s, side, rep, arm, f.get("vote")
                if path not in estimates:
                    estimates[path] = (self.score(rep, arm, f), self.score(rep, arm, f, "recent"),
                                       self.score(rep, arm, f, paired=True) if arm != BASE else None)
                full, recent, delta = estimates[path]
                for name, item in (("edge", full), ("recent", recent), ("paired", full), ("confirm", full)):
                    switch = switch_fee if prior.get(name) not in (None, (i, arm)) else 0.
                    score = item["lower"]-switch if item else None
                    target = study.panel[i]["target"]*f["width"]
                    if arm == "BARRIER":
                        target = f["width"]
                    reason = ("insufficient" if item is None else
                              "target_cost" if arm in (BASE, "TP-00", "BARRIER") and
                              target <= self.fee+switch else
                              "paired" if name == "paired" and arm != BASE and
                              (delta is None or delta["lower"] <= switch) else
                              "nonpositive" if score <= 0 else "qualified")
                    if name == "confirm" and reason == "qualified":
                        identity = (i, s, side, arm)
                        edges.add(identity)
                        if self.last_at != at-3600 or identity not in self.previous_edges:
                            reason = "await_confirmation"
                    self.reasons[name+"/"+reason] += 1
                    info = dict(estimate=item, reason=reason, delta=delta if name == "paired" else None)
                    if reason == "qualified":
                        submit(name, offer, arm, score, info, switch)
                    if name == primary and item:
                        submit("alternative", offer, arm, score, info, switch)
                if primary == "context":
                    tag = tags[k]
                    item = study.model["scores"].get((tag, arm))
                    if item and "lower" in item:
                        switch = switch_fee if prior.get(primary) not in (None, (i, arm)) else 0.
                        submit("alternative", offer, arm, item["lower"]-switch, dict(axis="context"), switch)

        self.previous_edges, self.last_at = edges, at
        if unique:
            offer = unique[rng.choice(sorted(unique))]
            submit("blind", offer, BASE, 0., {"axis": "random"})
        for name in ("blind", "single", "edge", "paired", "recent", "confirm"):
            if ranks[name]:
                choices[name] = max(ranks[name].values(), key=lambda c: c["rank"])
        current = choices.get(primary)
        state = "outside" if not eligible else "waiting"
        if current:
            o = current["offer"]
            ranks["alternative"].pop((o["symbol"], o["side"], study.reps[o["i"]], current["arm"]), None)
            state = "use"
        if ranks["alternative"]:
            choices["runner" if current else "passed"] = max(
                ranks["alternative"].values(), key=lambda c: c["rank"])
        elif current is None and "single" in choices:
            # No supported score at all: still precommit one falsifiable alternative.
            c = choices["single"]
            order = (c["offer"]["i"], c["arm"])
            cost = switch_fee if prior.get(primary) not in (None, order) else 0.
            choices["passed"] = dict(c, switch=cost, basis=dict(reason="no_estimate", axis="vote"))
        for name in SHADOW:
            if name in choices and name not in ("runner", "passed"):
                c = choices[name]
                study.previous[name] = (c["offer"]["i"], c["arm"])
            elif name not in choices:
                study.methods[name]["pass"] += 1
        last = self.states.get("last")
        self.transitions[(last or "start")+"/"+state] += 1
        self.states["last"] = state
        for name, c in choices.items():
            self.mix[name][str(c["offer"]["i"])] += 1
            estimate = c.get("basis", {}).get("estimate")
            if estimate:
                self.attribution[name][estimate["axis"]] += 1
        if "blind" in choices:
            self.joint[at] = dict.fromkeys(choices)

    def audit(self, key, group, arm, status, net, touched):
        # Distinct physical paths only. Keep diagnostics out of model inputs.
        at, symbol, side, rep = key
        f = group["facts"]
        scope = "eligible" if any(t[-1] for t in group["entries"]) else "outside"
        band = (scope, f["cost"], f["volume"], arm)
        row = self.audit_rows[band]
        row[status] += 1
        if net is None:
            return
        row["net"] += net
        row["wins"] += int(net > 0)
        if not touched:
            row["clean"] += 1
            row["clean_bp"] += net
        row["day/"+str(mt.broker_time(at)//86400)] += net
        row["pair/"+symbol] += net

    def opportunities(self):
        output = []
        for (scope, cost, volume, arm), row in sorted(self.audit_rows.items()):
            n = row["closed"]
            item = dict(scope=scope, cost=cost, volume=volume, exit=arm,
                        closed=n, wins=row["wins"], missing_entry=row["missing_entry"],
                        unresolved=row["unresolved"], censored=row["censored"],
                        clean=row["clean"], clean_bp=row["clean_bp"])
            if n:
                item.update(mean=row["net"]/n, net_bp=row["net"], stress3_bp=row["net"]-2*n*self.fee)
                for name in ("day", "pair"):
                    values = [v for k, v in row.items() if k.startswith(name+"/")]
                    item[name+"_count"] = len(values)
                    item["without_best_"+name+"_bp"] = row["net"]-max(values) if len(values)>1 else None
            output.append(item)
        return output

    def finish(self, at, name, choice, bp, status):
        row = self.totals[name]
        if bp is not None:
            day = str(mt.broker_time(at)//86400)
            symbol = choice["offer"]["symbol"]
            row["net"] += bp
            row["stress"] += bp - 2*(self.fee+choice["switch"])
            row["day/"+day] += bp
            row["pair/"+symbol] += bp
        else:
            row[status] += 1
        pair = self.joint.get(at)
        if pair is not None:
            pair[name] = bp if bp is not None else "missing"
            if None not in pair.values():
                for method, value in pair.items():
                    if method == "blind":
                        continue
                    stat = self.deltas[method]
                    if "missing" in (value, pair["blind"]):
                        stat["missing"] += 1
                    else:
                        stat.update(n=1, delta_bp=value-pair["blind"])
                del self.joint[at]

    def report(self):
        if self.joint:
            raise ValueError("unmatched_choices")
        rows = {}
        for name, counts in self.mix.items():
            row = self.totals[name]
            def without(prefix):
                values = [v for k,v in row.items() if k.startswith(prefix)]
                return row["net"]-max(values) if len(values)>1 else None
            complete = not any(row[k] for k in ("missing_entry", "unresolved", "censored"))
            rows[name] = dict(mix=counts, share=max(counts.values())/sum(counts.values()),
                              complete=complete, stress3_bp=row["stress"],
                              per_decision_bp=row["net"]/self.observations if complete else None,
                              without_best_day_bp=without("day/"), without_best_pair_bp=without("pair/"))
        return dict(primary=self.cfg["primary"], control_seed=self.seed, observations=self.observations,
                    diagnostics=rows, reasons=self.reasons, vs_blind=dict(self.deltas),
                    opportunities=self.opportunities(),
                    transitions=self.transitions, cost_bands=self.margins, drivers=dict(self.attribution))
