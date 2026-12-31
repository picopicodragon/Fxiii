"""Local Codex handoff. A proposal is data, never a Python expression or an order."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from . import decision_research as decisions
from . import codex_research as book, dynamic_l2 as d, exit_book, opportunity_replay as replay


QUESTIONS = {
    "improve": "損失の偏りが第1層の票、選択、出口のどこで発生するか一因ずつ切り分ける",
    "derive": "既存案の別の時間足、局面、出来高条件での成立範囲を予測する",
    "reverse": "逆方向の票と中立の票を分け、逆張りを支持しない条件も挙げる",
    "combine": "複数の親の異なる機序を組み合わせ、親単独との差を説明する",
    "missed": "候補外、見送り、他案選択の利益と同時に回避した損失を評価する",
    "anomaly": "低頻度や異常値の再現と欠測、偶然、費用による説明を競わせる",
    "meta": "第2層が採用、縮小、停止、再開を切り替える観測可能な条件を示す",
    "exit": "同じ入口での出口差と未決済、必要な証拠の不足を分ける",
    "refute": "元の説明を否定できる対照を先に定め、失敗する局面を予測する",
    "free": "既存の軸にない機序を提案し、必要なら別枝での新規実装課題にする",
}
LAYERS = ("l1", "l2", "l3")
DOMAINS = dict(hour=range(24), weekday=range(7), session=range(3), regime=(0, 1),
               side=(-1, 1), strength=range(-1, 2), volume=range(-1, 2),
               alignment=range(-len(d.mt.SECONDS), len(d.mt.SECONDS)+1))
TEXT = ("claim", "reason", "counterexample", "metric", "reject_if")
SAFE = dict(execution=False, dispatch=False, independent=False)


def digest(data):
    return sha256(d.encode(data)).hexdigest()


def key(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("identifier")
    return value


def fields(data, required, optional=()):
    if not isinstance(data, dict) or not set(required) <= data.keys() <= set(required) | set(optional):
        raise ValueError("fields")


def strings(values):
    if any(not isinstance(s, str) or not s.strip() for s in values):
        raise ValueError("text")


def unique(items):
    if not isinstance(items, list) or len(items) != len(set(items)):
        raise ValueError("list")
    return items


def archive(home, source):
    folder = home/"dynamic"/key(source)
    plan = book.read(folder/"plan.json")
    if (d.digest_file(folder/"plan.json") != source or plan["version"] not in ("dynamic-3", "dynamic-4")
            or plan["execution"] is not False or plan["dispatch"] is not False):
        raise ValueError("source")
    report = book.dynamic_review(folder/"result")
    if report["summary"]["version"] != plan["version"] or report["summary"]["plan"] != source:
        raise ValueError("protocol")
    return plan, report


def grid_for(panel):
    grid = d.fast_price.GRID
    if "volume_tf" in next(iter(panel.values())):
        grid = dict(grid, volume_tf=tuple(d.mt.SECONDS), volume_filter=("control", "above_median"))
    return grid


def evidence(plan, report):
    v = report["summary"]["phases"]["validation"]
    data = {"counts": v["counts"], "limitations": report["challenges"]}
    for name in ("distinct", "selection", "methods", "gap_audit", "vs_bracket",
                 "positive_capture", "missed_positive_paths", "completion", "decision"):
        if v.get(name) is not None:
            data[name] = v[name]
    for arm, stats in v["by_exit"].items():
        data["exit/"+arm] = stats
    for group, cells in report.get("discovery", {}).items():
        for i, row in enumerate(cells):
            data[f"{group}/{i}"] = row
    account = v if plan["version"] == "dynamic-3" else (report.get("account") or {}).get("validation")
    if account:
        data["account"] = dict(metrics=account["account"], comparable=account["eligible_for_comparison"],
                               counts=account["counts"])
    return data


def seeds(plan, data):
    """Prompts for the author, not automatically attributed to Codex or selected by profit."""
    for name in ("outside/0", "eligible/0"):
        if name in data:
            i, regime, relation, aligned, volume, inside = data[name]["cell"]
            yield dict(reference=name, candidate=i, exit=data[name]["exit"],
                       question=f"{regime}/{relation}/{volume} で整合={aligned}、対象内={inside}。"
                                "対象条件を一つ外す対照と、条件を維持する対照を比べる")
    if "distinct" in data:
        for reason in ("pass", "outside", "alternative"):
            if reason in data["distinct"]:
                row = data["distinct"][reason]
                yield dict(reference="distinct", reason=reason, wins=row.get("wins", 0),
                           losses=row.get("losses", 0), question="同じ判断時点で利益と損失を分ける観測は何か")
    for name in ("vs_bracket", "gap_audit", "account"):
        if data.get(name):
            yield dict(reference=name, question=QUESTIONS[{"vs_bracket": "exit", "gap_audit": "anomaly",
                                                           "account": "refute"}[name]])
    if not data.get("vs_bracket"):
        yield dict(reference="counts", exits=plan["exits"], question="同一入口で比較できる出口と必要な観測を特定する")


def registry(home):
    path = home/"codex"/"hypotheses.sqlite3"
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        items = {}
        for ident, payload in db.execute("SELECT id,payload FROM events ORDER BY rowid"):
            obj = json.loads(payload)
            if digest(obj) != ident:
                raise ValueError("changed_registry")
            items[ident] = obj
        return items


def save(home, obj):
    ident = digest(obj)
    folder = home/"codex"
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder/"hypotheses.sqlite3")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO events VALUES(?,?)", (ident, d.c.core.encode(obj)))
        if json.loads(db.execute("SELECT payload FROM events WHERE id=?", (ident,)).fetchone()[0]) != obj:
            raise ValueError("changed_registry")
    return ident


def history(events):
    return {item["id"]: item for obj in events.values() if obj["kind"] == "batch" for item in obj["items"]}


FAMILIES = ("strategy", "meta", "decision")


def family_of(design):
    """Explicit annotation wins. Old research notes are never rewritten."""
    if "family" in design:
        return design["family"]
    patch = design.get("patch", {})
    if "decision" in patch or "minimum" in patch:
        return "decision"
    if "rules" in patch or design["category"] in ("meta", "missed"):
        return "meta"
    return "strategy"


def classify(home, request):
    """Annotate existing research without replacing a signed design or authoring a trial."""
    fields(request, ("batch", "families", "reason"))
    strings([request["reason"]])
    original = event(home, request["batch"], "batch")
    fields(request["families"], {item["id"] for item in original["items"]})
    if any(value not in FAMILIES for value in request["families"].values()):
        raise ValueError("family")
    return save(home, dict(request, kind="classification", **SAFE))


def tracks(events):
    grouped = {name: {} for name in FAMILIES}
    annotations = {}
    for event_id, item in events.items():
        if item["kind"] == "classification":
            for ident, family in item["families"].items():
                annotations[ident] = family, event_id
    for ident, item in history(events).items():
        kind, source = annotations.get(ident, (family_of(item["design"]), None))
        grouped[kind][ident] = dict(generation=item["generation"], parents=item["design"]["parents"],
                                    classification=source, inferred=not source and "family" not in item["design"], reviews=[])
    for event_id, event in events.items():
        if event["kind"] == "review":
            for ident, finding in event["findings"].items():
                for group in grouped.values():
                    if ident in group:
                        group[ident]["reviews"].append(dict(event=event_id, **finding))
    return grouped


def alternatives(plan, packet):
    if replay.BASE not in packet["exits"]:
        return
    for name in ("edge", "paired", "recent", "confirm"):
        yield "meta", ["counts"], dict(decision=dict(primary=name))
    # Remove one source of information at a time. A matching full model
    # must be present in the experiment for interpreting these contrasts.
    for axis in decisions.AXES:
        omitted = {axis}
        if axis in ("cost", "volume"):
            omitted.add("cost_volume")
        yield "refute", ["counts"], dict(decision=dict(
            primary="edge", axes=[k for k in decisions.AXES if k not in omitted]))
    if exit_book.SWITCH not in packet["exits"]:
        yield "exit", ["counts"], dict(exits=packet["exits"]+[exit_book.SWITCH])
    for axis, value in (("target", 3), ("stop", 2), ("delay", 6)):
        edits = [{"id": i, "set": {axis: value}} for i, x in plan["candidates"] if x[axis] != value]
        if edits:
            yield "derive", ["counts"], dict(edits=edits)


def brief_packet(plan, report):
    source = report["summary"]["plan"]
    data = evidence(plan, report)
    panel = dict(plan["candidates"])
    spec = plan["spec"]
    meta = d.meta_policy.options(spec.get("meta", {}), panel)
    packet = dict(source=source, version=plan["version"], summary=report["sha256"],
                  used=sorted(spec["plans"]), validation=spec["validation"], evidence=data,
                  candidates=plan["candidates"], exits=plan["exits"], rules=meta["rules"],
                  costs=dict(fee=plan["fee"], switch=meta["switch_bp"], slippage=meta["slippage_bp"]),
                  minimum=meta["minimum"])
    if "decision" in plan:
        packet["decision"] = plan["decision"]
    return packet


def starting_points(packet, plan):
    """Concrete contrasts for editing. Empty scientific fields prevent blind registration."""
    i, cfg = packet["candidates"][0]
    outside = packet["evidence"].get("outside/0")
    if outside:
        i = outside["cell"][0]
        cfg = dict(packet["candidates"])[i]
    ref = ["outside/0"] if outside else ["counts"]
    focus = "trend" if cfg["regime"] != "trend" else "range"
    directions = [
        ("reverse", ref, dict(edits=[dict(id=i, set=dict(
            policy="strength" if cfg["policy"] == "contrarian" else "contrarian"))])),
        ("derive", ref, dict(edits=[dict(id=i, set=dict(regime=focus))])),
        ("meta", ref, dict(rules=packet["rules"]+[
            dict(id=i, when=dict(regime=int(focus == "trend"), strength=-1), action="reduce")]))]
    if outside:
        delta = {k: v for k, v in dict(session=-1, regime="all", volume_filter="control").items()
                 if k in cfg and cfg[k] != v}
        for k, v in delta.items():
            directions.append(("missed", ref, dict(edits=[dict(id=i, set={k: v})])))
    for name in packet["evidence"]:
        if name.startswith("exit/") and name[5:] != replay.BASE and name[5:] in packet["exits"]:
            directions.append(("exit", [name], dict(exits=[replay.BASE, name[5:]])))
            break
    directions.extend(alternatives(plan, packet))
    seen = {signature(plan, control(plan))}
    for category, references, patch in directions:
        try:
            ident = signature(plan, variant(plan, patch))
        except ValueError:
            continue
        if ident not in seen:
            seen.add(ident)
            family = family_of(dict(category=category, patch=patch))
            yield dict.fromkeys(TEXT, "") | dict(family=family, category=category, references=references,
                layers=dict.fromkeys(LAYERS, ""), parents=[], patch=patch)


def brief(home, source, family=None):
    plan, report = archive(home, source)
    packet = brief_packet(plan, report)
    data = packet["evidence"]
    panel = dict(plan["candidates"])
    events = registry(home)
    drafts = [p for p in starting_points(packet, plan) if family is None or p["family"] == family]
    return dict(packet, fingerprint=digest(packet), questions=QUESTIONS, prompts=list(seeds(plan, data)),
                tracks=tracks(events), families=FAMILIES,
                research=["strategy は入口・方向・出口の売買ロジックを比較する。",
                          "meta は戦略の適用局面、停止・再開、配分を比較する。",
                          "decision は判断材料を一つずつ外し、順位付け、無作為、見送り時の次点を比較する。"],
                assignment=["Codexは根拠を引用し三階層の機序、予測、反例、棄却条件を案ごとに記述する。",
                            "目安は20～30案。重複案を増やさず、対立案と各層を一つずつ戻した対照を含める。",
                            "候補外と見送り、費用と欠測、未決済の両面を調べる。決済数を目標にしない。",
                            "再利用した期間は探索専用。新しい計算を開始せず、登録と実行を分ける。"],
                draft=dict(source=source, fingerprint=digest(packet), reserve_from="", additional_used=[],
                           proposals=drafts),
                axes={k: v for k, v in grid_for(panel).items() if k != "end"},
                available_exits=(*exit_book.EXITS, exit_book.SWITCH), history=history(events),
                reviews={k: v for k, v in events.items() if v["kind"] == "review"},
                notebook=book.notebook(home/"codex"), **SAFE)


def control(plan):
    spec = plan["spec"]
    return dict(spec, ids=sorted(dict(plan["candidates"])), sample=0,
                fixed=dict(plan["aliases"])[spec["fixed"]], exits=list(plan["exits"]))


def variant(plan, patch):
    """No author-controlled periods, labels, cost model, sizing limits or executable code."""
    fields(patch, (), ("edits", "rules", "minimum", "exits", "decision"))
    spec = control(plan)
    panel = dict(plan["candidates"])
    grid = grid_for(panel)
    mapping = {i: i for i in panel}
    changed = set()
    edits = patch.get("edits", [])
    if not isinstance(edits, list):
        raise ValueError("edits")
    for edit in edits:
        fields(edit, ("id", "set"))
        i, delta = edit["id"], edit["set"]
        if type(i) is not int or i not in panel or i in changed or not isinstance(delta, dict) or not delta:
            raise ValueError("candidate")
        changed.add(i)
        for axis, value in delta.items():
            if (axis not in grid or axis == "end" or type(value) is bool or value not in grid[axis]
                    or value == "pass" or value == panel[i][axis]):
                raise ValueError("axis")
        # The archived panel omits the retired deadline. Decode the ID only
        # to preserve its old radix when mapping to the existing grid.
        original = d.c.config(grid, i)
        if {k: v for k, v in original.items() if k != "end"} != panel[i]:
            raise ValueError("different_grid")
        mapping[i] = d.c.index(grid, dict(original, **delta))
    configs = {j: d.c.config(grid, j) for j in mapping.values()}
    if len({digest(dict(x, end=None)) for x in configs.values()}) != len(panel):
        raise ValueError("duplicate_candidate")
    spec.update(ids=sorted(configs), fixed=mapping[spec["fixed"]])
    meta = dict(spec.get("meta", {}))
    if "minimum" in patch:
        meta["minimum"] = patch["minimum"]
    rules = patch.get("rules", meta.get("rules", []))
    d.meta_policy.options(dict(meta, rules=rules), panel)
    converted = {}
    for rule in rules:
        if any(k not in DOMAINS or v not in DOMAINS[k] for k, v in rule["when"].items()):
            raise ValueError("condition")
        new = dict(rule, id=mapping[rule["id"]])
        condition = digest([new["id"], new["when"]])
        if condition in converted:
            raise ValueError("duplicate_rule")
        converted[condition] = new
    meta["rules"] = [converted[k] for k in sorted(converted)]
    spec["meta"] = meta
    if "exits" in patch:
        names = unique(patch["exits"])
        if list(exit_book.catalogue(names)) != names or replay.BASE not in names:
            raise ValueError("canonical_exits_with_control")
        spec["exits"] = sorted(names)
    if "decision" in patch or "decision" in spec:
        spec["decision"] = decisions.options(patch.get("decision", spec.get("decision")), spec["exits"])
    return spec


def signature(plan, spec):
    grid = grid_for(dict(plan["candidates"]))
    cfg = d.meta_policy.options(spec.get("meta", {}), spec["ids"])
    def identity(i):
        return digest(dict(d.c.config(grid, i), end=None))
    extra = {}
    if "decision" in spec:
        normalized = decisions.options(spec["decision"], spec["exits"])
        if normalized != decisions.options({"primary":"context"}, spec["exits"]):
            extra["decision"] = normalized
    return digest(dict(panel=sorted(map(identity, spec["ids"])), exits=sorted(spec["exits"]), **extra,
                       minimum=cfg["minimum"], rules=sorted(digest(dict(r, id=identity(r["id"])))
                                                            for r in cfg["rules"])))


def register(home, request):
    fields(request, ("source", "fingerprint", "reserve_from", "proposals"), ("additional_used",))
    source = request["source"]
    plan, report = archive(home, source)
    packet = brief_packet(plan, report)
    if request["fingerprint"] != digest(packet):
        raise ValueError("stale_evidence")
    reserve = request["reserve_from"]
    if not isinstance(reserve, str) or not re.fullmatch(r"[0-9]{4}(0[1-9]|1[0-2])", reserve):
        raise ValueError("reserve_month")
    proposals = request["proposals"]
    if not isinstance(proposals, list) or not proposals:
        raise ValueError("proposals")
    events = registry(home)
    known = history(events)
    exposed = set(packet["used"])
    for month in unique(request.get("additional_used", [])):
        if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}(0[1-9]|1[0-2])", month):
            raise ValueError("used_month")
        exposed.add(month)
    for prior in known.values():
        exposed.update(prior["used"])
    items = []
    seen = {signature(plan, control(plan))}
    for p in proposals:
        fields(p, (*TEXT, "category", "layers", "references", "parents"), ("patch", "development", "family"))
        if family_of(p) not in FAMILIES:
            raise ValueError("family")
        strings(p[k] for k in TEXT)
        fields(p["layers"], LAYERS)
        strings(p["layers"].values())
        parents = unique(p["parents"])
        if (p["category"] not in QUESTIONS or any(key(i) not in known for i in parents)
                or p["category"] == "combine" and len(parents) < 2):
            raise ValueError("lineage")
        references = unique(p["references"])
        if not references or not set(references) <= packet["evidence"].keys():
            raise ValueError("reference")
        used = sorted(exposed.union(*(known[i]["used"] for i in parents)))
        if reserve <= max(used):
            raise ValueError("used_holdout")
        if ("patch" in p) == ("development" in p):
            raise ValueError("one_design")
        if "patch" in p:
            identity = signature(plan, variant(plan, p["patch"]))
            level = 2 if {"rules", "decision"} & p["patch"].keys() else 1
        else:
            fields(p["development"], ("logic", "observations", "tests"))
            strings(p["development"].values())
            identity = digest(p["development"])
            level = 3
        if identity in seen:
            raise ValueError("duplicate_or_control")
        seen.add(identity)
        generation = 1 + max((known[i]["generation"] for i in parents), default=0)
        item = dict(design=p, family=family_of(p), signature=identity, level=level, generation=generation,
                    used=used, source=source, fingerprint=request["fingerprint"], reserve_from=reserve)
        items.append(dict(item, id=digest(item)))
    batch = dict(kind="batch", source=source, fingerprint=request["fingerprint"],
                 reserve_from=reserve, items=items, costs=packet["costs"], **SAFE)
    return save(home, batch)


def event(home, ident, kind):
    obj = registry(home).get(key(ident))
    if not obj or obj["kind"] != kind:
        raise ValueError("unknown_"+kind)
    return obj


def prepare(home, batch_id, *, verify=None):
    batch = event(home, batch_id, "batch")
    plan, report = archive(home, batch["source"])
    if digest(brief_packet(plan, report)) != batch["fingerprint"]:
        raise ValueError("changed_evidence")
    notes = book.notebook(home/"codex")
    parent = plan["spec"]["hypothesis"]
    original = next(n["fields"] for n in notes if n["id"] == parent and n["kind"] == "hypothesis")
    jobs = {"control": control(plan)}
    if any("decision" in i["design"].get("patch", {}) for i in batch["items"]):
        jobs["control"].setdefault("decision", decisions.options({"primary": "context"}, plan["exits"]))
    pending = []
    for item in batch["items"]:
        ident, design = item["id"], item["design"]
        if item["level"] == 3:
            pending.append(ident)
            continue
        spec = variant(plan, design["patch"])
        if signature(plan, spec) != item["signature"]:
            raise ValueError("changed_design")
        note = {k: design[k] for k in TEXT}
        note.update(train=original["train"], validation=original["validation"],
                    cost=d.c.core.encode(batch["costs"]))
        note["reason"] += " / " + ident
        existing = next((n["id"] for n in notes if n["kind"] == "hypothesis"
                         and n["parent"] == parent and n["fields"] == note), None)
        if verify is not None and not existing:
            raise ValueError("missing_note")
        spec["hypothesis"] = existing or book.append(home/"codex", "hypothesis", note, parent)
        jobs[ident] = spec
    if len(jobs) == 1:
        raise ValueError("development_only")
    if verify is not None:
        plans = {name: digest(replay.locked(spec, home)) for name, spec in jobs.items()}
        if plans != verify["plans"] or pending != verify["pending"]:
            raise ValueError("changed_protocol")
        # Fail the whole batch before dispatching any work, even if only the
        # last file has changed. Each worker still verifies its own inputs.
        for plan_id in plans.values():
            path = home/"dynamic"/plan_id/"plan.json"
            if not path.is_file() or d.digest_file(path) != plan_id:
                raise ValueError("changed_plan")
        return verify
    plans = {name: d.seal(spec, home) for name, spec in jobs.items()}
    groups = tracks(registry(home))
    families = {i: kind for kind, members in groups.items() for i in members if i in plans or i in pending}
    return save(home, dict(kind="prepared", batch=batch_id, plans=plans, pending=pending,
                           families=families, **SAFE))


def checked(home, ident):
    prepared = event(home, ident, "prepared")
    return prepare(home, prepared["batch"], verify=prepared)


def run_batch(home, ident, workers):
    if type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError("workers")
    jobs = list(checked(home, ident)["plans"].values())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(d.run, jobs, [home]*len(jobs), chunksize=1), 1):
            print(f"{i}/{len(jobs)} {100*i/len(jobs):.1f}%", flush=True)
    return ident


def compare(home, ident):
    prepared = checked(home, ident)
    rows = {}
    families = prepared.get("families", {})
    for name, source in prepared["plans"].items():
        plan, report = archive(home, source)
        if plan["version"] != replay.VERSION or not report["account"]:
            raise ValueError("incomplete_batch")
        phase = report["summary"]["phases"]["validation"]
        account = report["account"]["validation"]
        rows[name] = dict(plan=source, summary=report["sha256"], account=digest(report["account"]),
                          comparable=account["eligible_for_comparison"], metrics=account["account"],
                          distinct=phase["distinct"], methods=phase["methods"], paired=phase["vs_bracket"],
                          completion=phase["completion"], challenges=report["challenges"])
        if "decision" in phase:
            rows[name]["decision"] = phase["decision"]
        if name in families:
            rows[name]["family"] = families[name]
    control_row = rows["control"]
    for name, row in rows.items():
        if name != "control":
            row["delta"] = ({k: row["metrics"][k]-control_row["metrics"][k]
                             for k in ("modeled_jpy", "stress3_jpy", "max_drawdown")}
                            if row["comparable"] and control_row["comparable"] else None)
    return dict(prepared=ident, comparisons=rows, trials=len(rows)-1, pending=prepared["pending"], **SAFE)


def review(home, request):
    fields(request, ("prepared", "fingerprint", "findings"))
    result = compare(home, request["prepared"])
    if digest(result) != request["fingerprint"]:
        raise ValueError("changed_results")
    fields(request["findings"], set(result["comparisons"])-{"control"})
    for finding in request["findings"].values():
        fields(finding, ("finding", "counterexample", "limitations", "decision", "next"))
        strings(finding.values())
        if finding["decision"] not in ("reject", "revise", "inconclusive", "retest"):
            raise ValueError("decision")
    return save(home, dict(result, kind="review", findings=request["findings"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = cli.add_mutually_exclusive_group(required=True)
    for name in ("brief", "prepare", "compare", "run-batch", "show"):
        action.add_argument("--"+name)
    for name in ("register", "review", "classify"):
        action.add_argument("--"+name, type=Path)
    cli.add_argument("--workers", type=int, choices=(1, 2, 3))
    cli.add_argument("--family", choices=FAMILIES)
    args = cli.parse_args()
    home = d.c.HOME
    if args.workers and args.run_batch is None:
        cli.error("--workers requires --run-batch")
    if args.family and args.brief is None:
        cli.error("--family requires --brief")
    if args.brief is not None:
        output = brief(home, args.brief, args.family)
    elif args.classify:
        output = classify(home, book.read(args.classify))
    elif args.register:
        output = register(home, book.read(args.register))
    elif args.prepare is not None:
        output = prepare(home, args.prepare)
    elif args.run_batch is not None:
        output = run_batch(home, args.run_batch, args.workers or 1)
    elif args.compare is not None:
        comparison = compare(home, args.compare)
        output = dict(comparison, fingerprint=digest(comparison))
    elif args.review:
        output = review(home, book.read(args.review))
    else:
        output = registry(home)[key(args.show)]
    print(d.c.core.encode(output))


if __name__ == "__main__":
    main()
