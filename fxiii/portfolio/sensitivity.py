"""Paired sensitivity designs. A cell is one predeclared set of assumptions."""
from itertools import combinations, product
from math import prod

from .virtual import experiment, presets
from .quality import POLICIES
from .risk import SIZING
from .opportunity import ALERTS, RANKINGS

DECISIONS = dict(gap_policy=POLICIES, sizing=SIZING, alert=ALERTS, ranking=RANKINGS)

# A higher value means a more demanding capability, except on the negative axes.
SKILL = {"direction": 1, "large_hit": 1, "transition_recall": 1, "loss_recall": 1,
         "recognition": 1, "false_alarm": -1, "winner_veto": -1,
         "delay_minutes": -1, "unavailable": -1}
FUSIONS = ("blend", "confirm", "attenuate")


def template():
    base = dict(presets()[1], ridge_weight=.5, fusion="blend")
    return dict(base=base, levels=dict(
        direction=[.50, .55, .60, .65, .70, .75, .80],
        large_hit=[.50, .60, .70, .80, .90, .95],
        recognition=[0., .25, .50, .75, 1.],
        loss_recall=[0., .25, .40, .55, .70, .90],
        winner_veto=[0., .10, .20, .35, .50],
        transition_recall=[0., .40, .60, .70, .80, .95],
        false_alarm=[0., .05, .10, .15, .30],
        delay_minutes=[0, 5, 15, 30, 60, 120, 240],
        ridge_weight=[0., .25, .50, .75, .90], fusion=list(FUSIONS)),
        crosses=[["direction", "recognition"], ["recognition", "loss_recall"],
                 ["direction", "loss_recall"], ["transition_recall", "false_alarm"]],
        min_positive=.75, min_priced=.95)


def decision_template():
    """Include single changes, loss/winner trade-offs, and joint policy comparisons."""
    d = template()
    d["base"].update(gap_policy="evidence", sizing="fixed", alert="warning", ranking="expected")
    d["levels"] = dict(direction=d["levels"]["direction"],
                       loss_recall=[0., .40, .55, .70, .90, .95],
                       winner_veto=d["levels"]["winner_veto"],
                       delay_minutes=[0, 30, 120], **{k:list(v) for k,v in DECISIONS.items()})
    d["crosses"] = [["loss_recall","winner_veto","alert"], ["direction","loss_recall"],
                    ["sizing","ranking","alert"], ["gap_policy","sizing"],
                    ["direction","sizing"], ["gap_policy","ranking"],
                    ["delay_minutes","alert"]]
    return d


def _validate(row):
    p = row.copy()
    for name, choices in DECISIONS.items():
        if name in p and p.pop(name) not in choices:
            raise ValueError("unknown decision policy: " + name)
    method = p.pop("fusion")
    weight = p.pop("ridge_weight")
    if method not in FUSIONS:
        raise ValueError("fusion")
    experiment([p], 1, ridge_weight=weight)


def expand(design):
    if not isinstance(design, dict) or set(design) != set(template()):
        raise ValueError("sensitivity design schema")
    base, levels, crosses = (design[k] for k in ("base", "levels", "crosses"))
    fields = set(template()["base"])
    if not isinstance(base, dict) or set(base) not in (fields, fields | set(DECISIONS)):
        raise ValueError("complete reference profile required")
    _validate(base)
    for key in ("min_positive", "min_priced"):
        x = design[key]
        if type(x) not in (int, float) or not 0 < x <= 1:
            raise ValueError("invalid screening fraction")
    if not isinstance(levels, dict) or not levels or set(levels) - (set(base)-{"name"}):
        raise ValueError("sensitivity axes")
    if not isinstance(crosses, list) or len(crosses) > 128:
        raise ValueError("crosses")
    axes = {}
    for axis, values in sorted(levels.items()):
        if not isinstance(values, list) or not 1 <= len(values) <= 256:
            raise ValueError("invalid levels")
        axes[axis] = [base[axis]]
        seen = []
        for value in values:
            _validate({**base, axis: value})
            if value in seen:
                raise ValueError("repeated level")
            seen.append(value)
            if value != base[axis]:
                axes[axis].append(value)
        if len(axes[axis]) < 2:
            raise ValueError("axis does not vary")
    groups = [(k,) for k in axes]
    for group in crosses:
        if (not isinstance(group, list) or not 2 <= len(group) <= 5 or
                any(not isinstance(k, str) or k not in axes for k in group)
                or len(group) != len(set(group)) or tuple(sorted(group)) in groups):
            raise ValueError("invalid crossed axes")
        groups.append(tuple(sorted(group)))
    cells = {(): {}}
    for group in groups:
        if prod(len(axes[k]) for k in group) > 4096:
            raise ValueError("split large factorial designs")
        for vals in product(*(axes[k] for k in group)):
            changes = tuple((k, v) for k, v in zip(group, vals) if v != base[k])
            if changes not in cells:
                row = {**base, **dict(changes)}
                _validate(row)
                cells[changes] = dict(changes)
                if len(cells) > 4096:
                    raise ValueError("split large sensitivity plans")
    return {f"S{i:04}": dict(changes=changes, settings={**base, **changes})
            for i, changes in enumerate(cells.values())}


def configuration(design, repeats, monthly_ai_jpy=0):
    cells = expand(design)
    experiment([presets()[0]], repeats, monthly_ai_jpy=monthly_ai_jpy)
    size = min(16, 1024//repeats)
    return dict(design=design, repeats=repeats, monthly_ai_jpy=monthly_ai_jpy,
                cells=len(cells), batch_size=size, batches=(len(cells)+size-1)//size)


def normalize(config):
    if not isinstance(config, dict):
        raise ValueError("invalid experiment")
    if "design" not in config:
        return experiment(**config)
    fixed = configuration(config["design"], config["repeats"], config["monthly_ai_jpy"])
    if fixed != config:
        raise ValueError("inconsistent sensitivity plan")
    return fixed


def batch_plan(plan, cells):
    config = plan["virtual_ai"]
    profiles, rules = [], {}
    for name, cell in cells.items():
        p = dict(cell["settings"], name=name)
        rules[name] = {k: p.pop(k) for k in ("ridge_weight", "fusion", *DECISIONS) if k in p}
        profiles.append(p)
    batch = experiment(profiles, config["repeats"], monthly_ai_jpy=config["monthly_ai_jpy"])
    return dict(plan, virtual_ai=batch, _cells=rules)


def effects(cells, vectors):
    """Mixed finite differences from the same trial in every corner."""
    from .simulation import distribution
    index = {tuple(sorted(c["changes"].items())): k for k, c in cells.items()}
    result = {}
    for key, name in index.items():
        if not key:
            continue
        corners = [(index[part], (-1)**(len(key)-n)) for n in range(len(key)+1)
                   for part in combinations(key, n)]
        diffs = [None if None in row else sum(v*sign for v, (_, sign) in zip(row, corners))
                 for row in zip(*(vectors[k] for k, _ in corners), strict=True)]
        result[name] = dict(order=len(key), corners=dict(corners), delta_jpy=distribution(diffs),
                            positive=sum(x is not None and x > 0 for x in diffs))
    return result


def frontier(cells, eligible):
    """Nondominated tested profiles within identical non-skill settings."""
    groups = {}
    for name in eligible:
        p = cells[name]["settings"]
        key = tuple(sorted((k, v) for k, v in p.items() if k not in SKILL))
        point = tuple(p[k]*sense for k, sense in SKILL.items())
        group = groups.setdefault(key, {})
        if any(all(a <= b for a, b in zip(q, point)) for q in group.values()):
            continue
        for other, q in list(group.items()):
            if all(a <= b for a, b in zip(point, q)):
                del group[other]
        group[name] = point
    return sorted(name for g in groups.values() for name in g)

def assess_cell(rows, design):
    """Compare matched trials. A missing outcome is never a successful trial."""
    from .simulation import distribution
    nets = {m: [r["scenario_net_jpy"] for r in group] for m, group in rows.items()}
    main = rows["full"]
    trials = len(main)
    result = {}
    issues = []
    for mode, values in nets.items():
        delta = [None if x is None or y is None else x-y
                 for x, y in zip(nets["full"], values, strict=True)]
        positive = sum(v is not None and v > 0 for v in values)
        stats = distribution(values)
        paired = distribution(delta)
        result[mode] = dict(net_jpy=stats, positive=positive, full_minus_jpy=paired,
                            locked=sum(r["locked"] for r in rows[mode]),
                            unpriced_days=distribution([r["unpriced_days"] for r in rows[mode]]),
                            missing_swap_trials=sum("missing_swap" in r["limitations"] for r in rows[mode]),
                            terminal_positions=sum(bool(r["open_position"]) for r in rows[mode]),
                            gap_count=distribution([r["gap_closed"] for r in rows[mode]]),
                            gap_net_jpy=distribution([r["gap_net_jpy"] for r in rows[mode]]),
                            closed_ex_gap_jpy=distribution([r["closed_ex_gap_jpy"] for r in rows[mode]]))
        if mode in ("full", "gap_stop"):
            if stats["n"]/trials < design["min_priced"]:
                issues.append(mode+"_coverage")
            if stats.get("median", 0) <= 0 or positive/trials < design["min_positive"]:
                issues.append(mode+"_profit")
            if any(r["locked"] or not r["closed"] for r in rows[mode]):
                issues.append(mode+"_locked_or_no_trade")
        elif paired["n"]/trials < design["min_priced"] or paired.get("median", 0) <= 0:
            issues.append(mode+"_control")
    gaps = result["full"]["closed_ex_gap_jpy"]
    if gaps.get("median", 0) <= 0:
        issues.append("closed_ex_gap_nonpositive")
    result.update(reasons=issues, incomplete=sum(bool(r["limitations"] or r["open_position"]
                                                      or r["awaiting_conversion"]) for r in main))
    return result


def collect(cells, ledger, stresses, design):
    """Extract only compact data needed for comparisons across batches."""
    for name, cell in cells.items():
        cell["costs"] = {}
        for k in stresses:
            rows = {}
            for mode in ("full", "blind", "daily_ridge", "gap_stop"):
                book = ledger[f"virtual/{name}/{mode}/{k}"]
                if [r["trial"] for r in book["trials"]] != list(range(len(book["trials"]))):
                    raise ValueError("unpaired trials")
                rows[mode] = [r["summary"] for r in book["trials"]]
            result = assess_cell(rows, design)
            cell["costs"][str(k)] = result
            result["vectors"] = {m: [r["scenario_net_jpy"] for r in rows[m]]
                                 for m in ("full", "gap_stop")}
            result["vectors"]["closed_ex_gap"] = [r["closed_ex_gap_jpy"] for r in rows["full"]]


def analyze(cells, stresses, design):
    contrasts = {}
    for k in map(str, stresses):
        data = {name: c["costs"][k].pop("vectors") for name, c in cells.items()}
        contrasts[k] = {mode: effects(cells, {name: group[mode] for name, group in data.items()})
                        for mode in ("full", "gap_stop", "closed_ex_gap")}
    positive = [name for name, c in cells.items() if all(
        a["full"]["net_jpy"].get("median", 0) > 0 and
        a["full"]["net_jpy"]["n"] >= design["min_priced"] * (
            a["full"]["net_jpy"]["n"]+a["full"]["net_jpy"]["missing"])
        for a in c["costs"].values())]
    screened = [name for name, c in cells.items() if all(not a["reasons"] for a in c["costs"].values())]
    limits = {}
    for axis in sorted(set(design["levels"]) & SKILL.keys()):
        points = sorted((n for n, c in cells.items() if set(c["changes"]) <= {axis}),
                        key=lambda n: SKILL[axis]*cells[n]["settings"][axis])
        passed = [n for n in points if n in screened]
        limits[axis] = dict(least_demanding=cells[passed[0]]["settings"][axis] if passed else None,
                            points=points, passed=passed,
                            nonmonotone=bool(passed and points[points.index(passed[0]):] != passed))
    return dict(cells=cells, effects=contrasts, positive=positive, screened=screened,
                positive_frontier=frontier(cells, positive), screened_frontier=frontier(cells, screened),
                single_axis_limits=limits)


def batches(home, history, key, plan, swaps, progress):
    """A completed chunk is immutable. Resume validates all three files."""
    import json
    from hashlib import file_digest
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from .study import digest, encode, seal, STRESS
    root = home / key
    if (root/"result").exists():
        raise FileExistsError("result already sealed")
    config = plan["virtual_ai"]
    design = config["design"]
    cells = expand(design)
    names = list(cells)
    parts = []
    common = None
    size = config["batch_size"]
    for start in range(0, len(names), size):
        batch = {n: cells[n] for n in names[start:start+size]}
        chunk = batch_plan(plan, batch)
        ident = digest(encode([key, list(batch)]))
        folder = root/"parts"/ident
        dest = folder/"result"
        if progress:
            progress(f"batch {len(parts)+1}/{config['batches']}")
        if not dest.exists():
            folder.mkdir(parents=True, exist_ok=True)
            seal(folder, history, ident, chunk, swaps, progress)
        raw = (dest/"summary.local.json").read_bytes()
        if (dest/"summary.sha256").read_text("ascii") != digest(raw):
            raise ValueError("damaged batch summary")
        summary = json.loads(raw)
        if summary["plan"] != ident or summary["virtual_ai"]["config"] != chunk["virtual_ai"]:
            raise ValueError("mismatched batch")
        for field, file in (("decisions", "decisions.local.jsonl.gz"), ("ledgers", "ledgers.local.json")):
            with (dest/file).open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != summary[field]:
                    raise ValueError("damaged batch output")
        ledger = json.loads((dest/"ledgers.local.json").read_bytes())
        collect(batch, ledger, STRESS, design)
        virtual = summary["virtual_ai"]
        if virtual.get("decision_rules") != chunk["_cells"]:
            raise ValueError("mismatched policies")
        for name, cell in batch.items():
            cell["diagnostics"] = virtual["diagnostics"][name+"/full"]
            if "gap_policy" in cell["settings"]:
                for factor, cost in cell["costs"].items():
                    for mode in ("full", "blind", "daily_ridge", "gap_stop"):
                        stats = virtual["results"][f"{name}/{mode}/{factor}"]
                        cost[mode]["study"] = stats["study"]
                    cost["uncertainty"] = {
                        m:cost[m]["study"]["unresolved"] for m in
                        ("full","blind","daily_ridge","gap_stop")}
                    cost["fully_observed"] = not any(cost["uncertainty"].values())
            for k, row in cell["costs"].items():
                tag = name+"/full/"+k
                stats = virtual["results"][tag]
                for field in ("closed", "win_rate", "drawdown", "annual_percent", "goal_gap"):
                    row["full"][field] = stats[field]
                row["paired"] = virtual["full_minus_control"][tag]
        if "gap_policy" in design["base"]:
            if start == 0:
                quality = summary["quality"]
            elif summary["quality"] != quality:
                raise ValueError("market coverage changed across batches")
        for name, rec in ledger.items():
            if name.startswith("virtual/"):
                days = {d["day"] for d in rec["mean_curve"] if d["equity"] is not None}
                common = days if common is None else common & days
        del ledger
        parts.append(dict(id=ident, names=list(batch), summary=digest(raw)))
    # Keep an identical date across all arms and all batches, separate from
    # official terminal values. No forward filling and no moving the horizon.
    last_common = max(common, default=None)
    if last_common is not None:
        for part in parts:
            path = root/"parts"/part["id"]/"result"/"ledgers.local.json"
            ledger = json.loads(path.read_bytes())
            for tag, rec in ledger.items():
                if tag.startswith("virtual/"):
                    _, name, mode, k = tag.split("/")
                    point = next(x for x in reversed(rec["mean_curve"]) if x["day"] == last_common)
                    cells[name]["costs"][k][mode]["common_mean_jpy"] = point["equity"]-plan["capital"]
            del ledger
    report = dict(plan=key, status="exploratory_sensitivity", independent=False,
                  execution=False, dispatch=False, network_calls=0, parts=parts,
                  coverage=plan["coverage"], config=config, last_common_day=last_common,
                  common_days=len(common), **analyze(cells, STRESS, design))
    if "gap_policy" in design["base"]:
        report.update(quality=quality, fully_observed_screened=[
            n for n in report["screened"]
            if all(r["fully_observed"] for r in cells[n]["costs"].values())
            and not plan["coverage"]["missing_by_month"]])
    with TemporaryDirectory(dir=root) as tmp:
        (Path(tmp)/"summary.local.json").write_bytes(encode(report))
        Path(tmp).rename(root/"result")
    return report
