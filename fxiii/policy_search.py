"""Mine decision programs from a single sealed, previously used dynamic-2 replay."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite, log, sqrt
from random import Random
from statistics import fmean
import gzip
import json

from . import meta_design as design, meta_models as models

VERSION = "selection-1"


def identity(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def read_result(folder, summary, plan):
    """Yield proposals separately from labels. Never backfill a missing return."""
    config = plan["meta"]
    if not config["tune"]:
        raise ValueError("need_training_tuning_validation")
    rules = summary["meta"]["rules"]
    ids = {str(i) for i, _ in plan["candidates"]}
    embargo = config["embargo"]*3600
    validation = models.mt.utc_time(models.mt.period_range(plan["spec"]["validation"])[0])
    tune = models.mt.utc_time(models.mt.period_range(config["tune"])[0])
    phases = Counter()
    last = None
    with gzip.open(folder/"meta.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            at, phase, month = row["at"], row["phase"], row["period"]
            if (last is not None and at-last < 3600 or month not in plan["spec"]["plans"]
                    or month != datetime.fromtimestamp(
                        models.mt.broker_time(at), timezone.utc).strftime("%Y%m")):
                raise ValueError("archive_clock")
            last = at
            expected = ("validation" if at >= validation else
                        "training" if at+3600 <= tune-embargo else
                        "tuning" if at >= tune and at+3600 <= validation-embargo else "purge")
            if phase != expected:
                raise ValueError("archive_phase")
            phases[phase] += 1
            if phase == "purge":
                continue
            inputs, shadows = row["inputs"], row["shadows"]
            if (inputs.keys() != shadows.keys() or set(inputs) | set(map(str, row["unavailable"])) != ids
                    or len(inputs)+len(row["unavailable"]) != len(ids)):
                raise ValueError("archive_universe")
            views = []
            labels = {}
            for k, sig in inputs.items():
                if sig["last_valid"] >= at:
                    raise ValueError("unclosed_observation")
                # A rule fitted at the training boundary is unknown inside training.
                found = () if phase == "training" else rules.get(k, ())
                views.append(design.view(int(k), sig, config["minimum"], found))
                z = shadows[k]
                if z["status"] == "filled":
                    net = z["net"] * 10000 / plan["initial"]
                    stress = z["stress_bp"]
                    if not isfinite(net) or not isfinite(stress) or stress > net + 1e-7:
                        raise ValueError("broken_label")
                    labels[int(k)] = (net, stress, tuple(sorted({
                        cur for leg in z["legs"] for cur in (leg["symbol"][:3], leg["symbol"][3:])})))
                elif z["status"] not in ("refused", "missing"):
                    raise ValueError("unknown_path")
            controls = {name: row["accounts"][name]["chosen"] for name in
                        ("combined", "ensemble", "fixed", "random") if "accounts" in row}
            yield phase, (at, views, labels, controls)
    if (not all(phases[p] for p in ("training", "tuning", "validation"))
            or phases["validation"] != summary["diagnostics"]["validation_hours"]
            or sum(phases.values())-phases["validation"] != summary["diagnostics"]["training_hours"]):
        raise ValueError("incomplete_archive")


class Evidence:
    """After the choice, pair missed gains with avoided losses under the same veto."""
    def __init__(self):
        self.groups = {}
        self.unresolved = Counter()

    def observe(self, at, views, labels, pick, states, previous, switch, fee):
        for r in views:
            if r.i == pick:
                continue
            state = states[r.i]
            reason = state["reason"] if not state["offered"] else "ranking"
            if r.i not in labels or (pick is not None and pick not in labels):
                self.unresolved[reason] += 1
                continue

            def alternative(i):
                if i is None:
                    return 0., 0.
                net, stress, _ = labels[i]
                if previous is not None and i != previous:
                    cost = max(0., net-stress)*switch/(2*fee)
                    return net-cost, stress-3*cost
                return net, stress

            actual, adverse = alternative(pick)
            net, stress = alternative(r.i)
            delta, stressed = net-actual, stress-adverse
            # One case per sign per context. Never add simultaneous alternatives to P&L.
            kind = ("missed" if min(net,stress,delta,stressed) > 0
                    else "protected" if max(delta,stressed) < 0 else "mixed")
            context = (reason, "pass" if pick is None else "trade",
                       "trend" if r.regimes[1] else "range",
                       "conflict" if r.regimes[4] else "clear")
            group = self.groups.setdefault("/".join(context), dict(counts=Counter(), cases={}))
            group["counts"][kind] += 1
            if kind == "mixed":
                continue
            magnitude = min(abs(delta),abs(stressed))
            if magnitude > group["cases"].get(kind,{}).get("size",0):
                group["cases"][kind] = dict(at=at, candidate=r.i, picked=pick, previous=previous,
                    size=magnitude, delta=delta, stress_delta=stressed, candidate_net=net,
                    features=dict(zip(design.FEATURES,r.x)), state=state,
                    picked_state=states.get(pick), last_valid=r.valid)

    def report(self):
        pairs = []
        for context,g in sorted(self.groups.items()):
            if "missed" not in g["cases"]:
                continue
            reason = context.split("/")[0]
            pairs.append(dict(context=context, opposite="protected" in g["cases"],
                action="audit_only" if reason in ("risk","cost","switch_cost","manual",
                       "volume_missing","support","cooldown","stale","confirm","recovery")
                       else "test_ranking_or_edge",
                question="What pre-decision evidence separates the two outcomes?",
                reject_if="Fails to retain avoided losses or raise paired stressed account net"))
        return dict(groups=self.groups, unresolved=self.unresolved, questions=pairs,
                    counting="alternatives_not_account_returns")


class Screen:
    """Single choice per timestamp on fixed-notional shadows, never account P&L."""
    def __init__(self, fee, switch, program=None):
        self.policy = design.Selector(program, switch) if program else None
        self.fee, self.switch = fee, switch
        self.last = None
        self.counts = Counter()
        self.days = Counter()
        self.traded = set()
        self.months = Counter()
        self.currencies = Counter()
        self.touch = Counter()
        self.errors = Counter()
        self.examples = {}
        self.peak = 0.
        self.evidence = None

    def step(self, observation, control=None):
        at, views, labels, controls = observation
        previous = self.last
        if self.policy:
            pick, states = self.policy.choose(at, views, previous)
        else:
            pick = controls.get(control)
            states = {}
        # Everything below this line is post-decision attribution.
        if self.evidence is not None:
            self.evidence.observe(at, views, labels, pick, states, previous, self.switch, self.fee)
        day = models.mt.broker_time(at)//86400
        c = self.counts
        c["hours"] += 1
        self.days[day] += 0
        c["missing_alternatives"] += len(views)-len(labels)
        if pick is not None and pick not in labels:
            c["unknown"] += 1
            return
        net, stress, currencies = labels.get(pick, (0., 0., ()))
        if pick is not None:
            if previous is not None and previous != pick:
                # Sensitivity at the SAME notional. Recompute lots only in full replay.
                extra = max(0., net-stress) * self.switch / (2*self.fee)
                net -= extra
                stress -= 3*extra
                c["switches"] += 1
                if previous in labels:
                    c["hold_pairs"] += 1
                    c["vs_hold"] += net-labels[previous][0]
            self.last = pick
            self.traded.add(day)
            c["n"] += 1
            for cur in currencies:
                self.currencies[cur] += net
                self.touch[cur] += 1
        c["net"] += net
        c["stress"] += stress
        self.peak = max(self.peak, c["net"])
        c["drawdown"] = max(c["drawdown"], self.peak-c["net"])
        self.days[day] += net
        if pick is not None:
            self.months[datetime.fromtimestamp(day*86400, timezone.utc).strftime("%Y%m")] += net
        if not self.policy:
            return net, stress
        # Observed best vs pass is a hindsight reference, not a training feature.
        if len(views) != len(labels):
            c["partial_hours"] += 1
            return net, stress
        best = max(labels, key=lambda i:(labels[i][0], -i), default=None)
        ideal = max(0., labels[best][0]) if best is not None else 0.
        c["complete_hours"] += 1
        c["hindsight"] += ideal
        c["regret"] += ideal-net
        if ideal > 0 and pick != best:
            kind = "ranking" if pick is not None else states[best]["reason"]
        elif net < 0:
            kind = "loss"
        else:
            return net, stress
        self.errors[kind] += 1
        if ideal-net > self.examples.get(kind, {}).get("gap", 0.):
            self.examples[kind] = dict(at=at, picked=pick, best=best if ideal else None,
                                       gap=ideal-net, state=states.get(best if ideal else pick))
        return net, stress

    def report(self, tests, minimum, complexity=0):
        c = self.counts
        daily = list(self.days.values())
        n = len(daily)
        if not n:
            raise ValueError("empty_slice")
        avg = fmean(daily)
        se = sqrt(sum((x-avg)**2 for x in daily)/(n*(n-1))) if n > 1 else 0.
        lower = avg - sqrt(2*log(40*tests))*se - .001*complexity
        tail = c["net"] - max(daily)
        month = c["net"] - max(self.months.values(), default=0.)
        currency = c["net"] - max(self.currencies.values(), default=0.)
        residual = c["n"] - max(self.touch.values(), default=0)
        flags = dict(missing=c["unknown"] > 0, sparse=c["n"] < minimum or len(self.traded) < 4,
                     loss=c["net"] <= 0, cost=c["stress"] <= 0, concentration=tail <= 0,
                     adjusted=lower <= 0)
        return dict(values=dict(c), days=len(self.traded), lower=lower, no_best_day=tail,
                    no_best_month=month, no_best_currency=currency, residual=residual,
                    eligible=not any(flags.values()), blockers=[k for k,v in flags.items() if v],
                    vetoes=self.errors, examples=self.examples,
                    funnel=self.policy.stats if self.policy else {})


def weights(rows):
    """Diagonal least squares on utility vs pass and within-hour centred differences."""
    size = len(design.FEATURES)
    numerator, denominator = [0.]*size, [1.]*size
    for at, views, labels, _ in rows:
        known = [r for r in views if r.i in labels]
        if not known:
            continue
        xbar = [fmean(col) for col in zip(*(r.x for r in known))]
        y = [min(8., max(-8., fmean(labels[r.i][:2]))) for r in known]
        ybar = fmean(y)
        for r, v in zip(known, y):
            for j, x in enumerate(r.x):
                dx = x-xbar[j]
                numerator[j] += (x*v + dx*(v-ybar))/len(known)
                denominator[j] += (x*x + dx*dx)/len(known)
    beta = [x/v for x,v in zip(numerator, denominator)]
    peak = max(map(abs, beta))
    return [round(8*x/peak) for x in beta] if peak else design.BASE["yes"][:]


def initial(rows, proposals):
    programs = [design.BASE, *proposals]
    for j, split in enumerate(design.SPLITS):
        if j and not any(r.regimes[j] for _, rs, _, _ in rows for r in rs):
            continue
        def branch(on):
            return weights((at, [v for v in vs if v.regimes[j] == on], labels, ctrl)
                           for at, vs, labels, ctrl in rows)
        a = branch(True)
        programs.append(dict(split=split, yes=a, no=branch(False) if j else a[:],
                             pause=24, margin=.1))
    return programs


def repair(program, rows, switch):
    """Try one bounded correction from completed training mistakes, including passes."""
    learner = design.Selector(program, switch)
    changes = {k:[0.]*len(design.FEATURES) for k in ("yes","no")}
    split = design.SPLITS.index(program["split"])
    last = None
    for at, views, labels, _ in rows:
        picked, states = learner.choose(at, views, last)
        if picked in labels:
            last = picked
        if len(labels) != len(views):
            continue
        available = {r.i:r for r in views if states[r.i]["reason"] in ("eligible","edge")}
        reward = {i:fmean(labels[i][:2]) for i in available}
        reward[None] = 0.
        best = max(reward, key=reward.get)
        gap = min(8., reward[best]-reward[picked])
        if gap <= 0:
            continue
        for i, sign in ((best,1),(picked,-1)):
            if i is not None:
                row = available[i]
                delta = changes["yes" if row.regimes[split] else "no"]
                for j,x in enumerate(row.x):
                    delta[j] += sign * x * gap
    proposal = program.copy()
    for name, delta in changes.items():
        scale = max(map(abs,delta))
        if scale:
            new = [max(-8,min(8,w+round(3*x/scale))) for w,x in zip(program[name],delta)]
            if any(new):
                proposal[name] = new
    if not split:
        proposal["no"] = proposal["yes"][:]
    return proposal


def mutate(a, b, rng, splits):
    split = rng.choice(splits)
    vectors = []
    for p in (a,b):
        w = p[rng.choice(("yes","no"))][:]
        w[rng.randrange(len(w))] = rng.choice((-8,-4,-1,0,1,4,8))
        vectors.append(w if any(w) else p["yes"][:])
    return dict(split=split, yes=vectors[0], no=vectors[1],
                pause=rng.choice((1,6,24,72,168)), margin=rng.choice((0,.1,.5)))


def complexity(program):
    vectors = [program["yes"]]
    if program["split"] != "always":
        vectors.append(program["no"])
    return len(vectors)-1 + sum(sum(bool(v) for v in w) for w in vectors)


def evolve(rows, cfg, fee, seed, proposals):
    if len(rows) < 8:
        raise ValueError("short_training")
    boundary = len(rows)*2//3
    fit, screen = rows[:boundary], rows[boundary:]
    rng = Random(seed)
    population = {}
    trial_bound = len(design.SPLITS)+1+len(proposals)+26
    splits = [s for j,s in enumerate(design.SPLITS) if j and
              any(r.regimes[j] for _,vs,_,_ in fit for r in vs)] or ["trend"]

    def evaluate(program, parents, generation):
        key = identity(program)
        if key in population:
            return
        arm = Screen(fee, cfg["switch_bp"], program)
        for row in screen:
            arm.step(row)
        result = arm.report(trial_bound, cfg["minimum"], complexity(program))
        population[key] = dict(id=key, program=program, parents=parents, generation=generation,
                               training=result)

    def ordered():
        def quality(key):
            report = population[key]["training"]
            v = report["values"]
            return (not v.get("unknown"), v.get("n",0) >= cfg["minimum"],
                    report["lower"], v.get("stress",0), key)
        return sorted(population,key=quality,reverse=True)

    for p in initial(fit, proposals):
        evaluate(p, [], 0)
    for generation in (1,2):
        elite = ordered()[:5]
        parent = elite[0]
        evaluate(repair(population[parent]["program"], screen, cfg["switch_bp"]),
                 [parent], "repair_"+str(generation))
        for _ in range(12):
            x,y = rng.choices(elite,k=2)
            evaluate(mutate(population[x]["program"],population[y]["program"],rng,splits),
                     [x,y], generation)
    return population, ordered(), trial_bound

def contract(spec):
    # Cost, universe, split, feature inputs and manual hints must all match.
    meta = {k:v for k,v in spec["meta"].items() if k not in ("discovery","offset","grid")}
    return identity({**spec, "meta":meta, "hypothesis":None})


def discover(folder, home, proposals=()):
    from . import codex_research as book, dynamic_l2 as d
    folder = folder.resolve()
    if not isinstance(proposals, (list,tuple)) or len(proposals) > 8:
        raise ValueError("bounded_hypotheses")
    for p in proposals:
        design.validate(p)
    packet = book.dynamic_review(folder)
    summary = packet["summary"]
    plan = book.read(folder.parent/"plan.json")
    if (not packet["meta_review"] or plan["version"] != "dynamic-2"
            or plan["execution"] is not False or summary["meta"]["dispatch"] is not False
            or summary["meta"]["independent"] is not False):
        raise ValueError("need_offline_meta")
    spec, cfg = plan["spec"], plan["meta"]
    if not any(n["id"] == spec["hypothesis"] and n["kind"] == "hypothesis"
               for n in book.notebook(home)):
        raise ValueError("unknown_parent")
    fee = plan["fee"] + cfg["slippage_bp"]
    switch = cfg["switch_bp"]
    def arm(program=None):
        return Screen(fee, switch, program)
    # Keep a bounded chronological training suffix. No future labels participate
    # in the choice of mutations or in the final tuning lock.
    from collections import deque
    rows = deque()
    units = 0
    population = None
    tuning = {}
    frozen = None
    assessment = {}
    paired = {}
    phases = Counter()
    for phase,row in read_result(folder, summary, plan):
        phases[phase] += 1
        if phase == "training":
            rows.append(row)
            units += len(row[1])
            while units > 100000 or len(rows) > 8192:
                units -= len(rows.popleft()[1])
        elif phase == "tuning":
            if population is None:
                population, order, bound = evolve(list(rows), cfg, fee, spec["seed"], proposals)
                train_span = [rows[0][0], rows[-1][0]]
                rows.clear()
                tests = bound + summary["meta"]["tests"]
                tuning = {k:arm(population[k]["program"]) for k in order}
            for item in tuning.values():
                item.step(row)
        else:
            if frozen is None:
                if not tuning:
                    raise ValueError("empty_tuning")
                for k,item in tuning.items():
                    report = item.report(tests,cfg["minimum"],complexity(population[k]["program"]))
                    population[k]["tuning"] = report
                qualified = [k for k in order if population[k]["tuning"]["eligible"]]
                winner = max(qualified, key=lambda k:population[k]["tuning"]["lower"],
                             default=None)
                # A failed screen may still be falsified as a labelled challenger.
                frozen = winner or order[0]
                assessment = {k:arm() for k in ("pass","fixed","random","ensemble","combined")}
                assessment["challenger"] = arm(population[frozen]["program"])
                assessment["challenger"].evidence = Evidence()
                assessment["reference"] = arm(design.BASE)
                # One-factor removals of families of predictors, never re-select.
                for j, feature in enumerate(design.FEATURES):
                    p = population[frozen]["program"]
                    w = {s:[0 if i == j else v for i,v in enumerate(p[s])] for s in ("yes","no")}
                    if any(p[s][j] for s in w) and all(any(v) for v in w.values()):
                        assessment["without_"+feature] = arm(dict(p, **w))
            values = {name:item.step(row,name) for name,item in assessment.items()}
            candidate = values.pop("challenger")
            for name,control in values.items():
                delta = paired.setdefault(name, Counter())
                if candidate is None or control is None:
                    delta["unpaired"] += 1
                    continue
                delta.update(hours=1, net=candidate[0]-control[0],
                             stress=candidate[1]-control[1],
                             better=int(candidate[0]>control[0]),
                             worse=int(candidate[0]<control[0]))
    if frozen is None:
        raise ValueError("no_validation")
    validation = {k:item.report(tests,cfg["minimum"]) for k,item in assessment.items()}
    cases = validation["challenger"]["examples"]
    questions = [dict(reason=k, example=v, parent=spec["hypothesis"],
                      question="Would the alternative survive fees, a different day and currency?",
                      reject_if="No paired uplift over pass and incumbent on a fresh full replay")
                 for k,v in sorted(cases.items())]
    return dict(version=VERSION, engine=d.fingerprint(), source=summary["plan"],
                source_code=plan["code"], summary=packet["sha256"], trace=summary["meta"]["trace"],
                hypothesis=spec["hypothesis"], contract=contract(spec), phases=phases,
                features=design.FEATURES, splits=design.SPLITS, training_span=train_span,
                seed=spec["seed"], codex_proposals=[identity(p) for p in proposals],
                trials=bound, population=population, frozen=frozen, selected=winner or "pass",
                counterexamples=assessment["challenger"].evidence.report(),
                validation=validation, paired=paired, questions=questions, independent=False, execution=False,
                dispatch=False, unit="fixed_notional_account_bp", requires_full_replay=True)


def publish(home, report):
    home.mkdir(parents=True, exist_ok=True)
    key = identity(report)
    path = home/("design-"+key+".json")
    raw = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if path.read_bytes() != raw:
        raise ValueError("design_changed")
    return key


def restore(home, spec, notes):
    from . import dynamic_l2 as d
    key = spec["meta"]["discovery"]
    if not isinstance(key,str) or len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("design_id")
    data = json.loads((home/("design-"+key+".json")).read_bytes())
    if (identity(data) != key or data["version"] != VERSION or data["engine"] != d.fingerprint()
            or data["contract"] != contract(spec) or data["execution"] is not False
            or data["dispatch"] is not False or data["independent"] is not False):
        raise ValueError("design_contract")
    parents = {n["id"]:n["parent"] for n in notes}
    cursor = parents[spec["hypothesis"]]
    while cursor and cursor != data["hypothesis"]:
        cursor = parents.get(cursor)
    if not cursor:
        raise ValueError("new_child_hypothesis_required")
    program = design.validate(data["population"][data["frozen"]]["program"])
    if identity(program) != data["frozen"]:
        raise ValueError("design_program")
    return dict(program=program, trials=data["trials"], source=data["source"],
                challenger_only=data["selected"]=="pass")
