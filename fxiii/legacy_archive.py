"""検証済み旧DBを読み取り専用で照合し、現行データとは別の閲覧用集計を生成。"""
import argparse
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from .journal import canonical
from .mesh import validation
from .migrate import digest, counts
from .registry import catalog, native_mapping

EXPECTED = {
    "ai-multiprovider.sqlite3", "fxii.sqlite3", "market-research.sqlite3",
    "market-universe.sqlite3", "mesh-research.sqlite3", "nextgen-research.sqlite3",
    "participation.sqlite3", "polymarket.sqlite3", "research-candles.sqlite3",
    "research-exam.sqlite3", "strategy-rankings.sqlite3",
}
MESH_TABLES = ("mesh_registry", "mesh_events", "mesh_modules", "mv_candidates",
               "mv_daily", "mv_dirty", "mv_history", "mv_registry")


def connect(p):
    db = sqlite3.connect(p.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def frozen(p, record):
    if not p.is_file() or p.is_symlink() or p.stat().st_size != record["bytes"]:
        raise ValueError("snapshot size/path mismatch: " + p.name)
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(p) + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("snapshot is not frozen: " + p.name)
    if digest(p) != record["sha256"]:
        raise ValueError("snapshot hash mismatch: " + p.name)


def keys(db, tables):
    result = set()
    for table in tables:
        result.update(tuple(r) for r in db.execute(
            f"SELECT DISTINCT account,server FROM {table}"))
    if any(a is None or not isinstance(s, str) for a, s in result):
        raise ValueError("invalid partition key")
    return result


def extract(mesh, ng):
    partitions = sorted(keys(mesh, MESH_TABLES) | keys(ng, ("rules",)))
    result = []
    for i, key in enumerate(partitions, 1):
        cat = catalog(archived=True)
        modules = [r[0] for r in mesh.execute(
            "SELECT module FROM mesh_modules WHERE account=? AND server=? ORDER BY module", key)]
        rows, dirty = validation.read(mesh, key)
        for module in modules:
            if not isinstance(module, str):
                raise ValueError("invalid archived direction")
            if module not in cat["direction"]["options"]:
                cat["direction"]["options"].append(module)
        # Retain all actually registered axis values, even if the modern catalogue changed.
        for row in rows:
            config = row["config"]
            if not isinstance(config, dict) or set(config) != set(cat):
                raise ValueError("incompatible archived mesh axes")
            for axis, value in config.items():
                if not isinstance(value, str):
                    raise ValueError("invalid archived mesh axis")
                if value not in cat[axis]["options"]:
                    cat[axis]["options"].append(value)
        events, matured, closed = mesh.execute("""SELECT COUNT(*),COUNT(known_at),
            COUNT(CASE WHEN known_at IS NOT NULL AND json_extract(outcome,'$.immediate.status')='filled' THEN 1 END)
            FROM mesh_events WHERE account=? AND server=?""", key).fetchone()
        history = []
        for r in mesh.execute("SELECT id,day,at,data FROM mv_history WHERE account=? AND server=? ORDER BY day,id", key):
            data = json.loads(r["data"])
            if not isinstance(data, dict):
                raise ValueError("invalid archived history")
            history.append({"id": r["id"], "day": r["day"], "at": r["at"], "data": data})
        rules = [dict(r) for r in ng.execute("""SELECT id,created,source,strategy,feature,op,threshold,side,horizon,parent
                    FROM rules WHERE account=? AND server=? ORDER BY id""", key)]
        recorded = set(modules)
        # Rules are archived descriptors only, not admitted as executable direction values.
        native = [{**r, "observed_module":r["direction"] in recorded} for r in native_mapping()]
        result.append({
            "type": "legacy_snapshot_archive", "partition": f"partition-{i:03d}",
            "mesh_counts": {"events":events,"closed":closed,"pending":events-matured,
                "missing":matured-closed,"source_modules":len(modules),
                "logical_combinations":math.prod(len(v["options"]) for v in cat.values())},
            "candidate_count":len(rows), "active_candidates":sum(r["cohort"] == "forward" and r["state"] != "parked" for r in rows),
            "dirty_days": dirty, "rule_count":len(rules), "catalog":cat,
            "legacy_candidates":rows, "legacy_rankings":validation.rankings(rows) if not dirty else {},
            "legacy_history":history, "legacy_rules":rules, "source_map":native,
            "evidence_class":"archived_descriptive_not_forward", "execution":False})
    return result


def run(source, output):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("snapshot and output must be separate")
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1 or manifest["status"] != "snapshot_verified" or manifest["errors"]:
        raise ValueError("unverified snapshot manifest")
    records = {r["name"]:r for r in manifest["databases"]}
    if set(records) != EXPECTED or len(records) != len(manifest["databases"]):
        raise ValueError("unexpected snapshot inventory")
    if {p.name for p in source.glob("*.sqlite3")} != EXPECTED:
        raise ValueError("unexpected snapshot files")
    for name, record in sorted(records.items()):
        if (record["integrity"] != "ok" or record["source_snapshot_counts_match"] is not True
                or record["source_snapshot_content_match"] is not True
                or sum(record["tables"].values()) != record["total_rows"]):
            raise ValueError("unverified database: " + name)
        p = source / name
        print("VERIFY " + name, file=sys.stderr, flush=True)
        frozen(p, record)
        with closing(connect(p)) as db:
            if counts(db) != record["tables"]:
                raise ValueError("snapshot count mismatch: " + name)
    with closing(connect(source / "mesh-research.sqlite3")) as mesh, closing(connect(source / "nextgen-research.sqlite3")) as ng:
        partitions = extract(mesh, ng)
    # Reconcile every candidate, history, event, module and rule, without cross-account merging.
    for key, db_name, table in [
        ("candidate_count","mesh-research.sqlite3","mv_candidates"),
        ("rule_count","nextgen-research.sqlite3","rules")]:
        if sum(p[key] for p in partitions) != records[db_name]["tables"][table]:
            raise ValueError("partition count mismatch: " + table)
    for key, table in [("events","mesh_events"),("source_modules","mesh_modules")]:
        if sum(p["mesh_counts"][key] for p in partitions) != records["mesh-research.sqlite3"]["tables"][table]:
            raise ValueError("partition count mismatch: " + table)
    if sum(len(p["legacy_history"]) for p in partitions) != records["mesh-research.sqlite3"]["tables"]["mv_history"]:
        raise ValueError("partition count mismatch: mv_history")
    # Prepare strings before creating output; no account/server identifiers in public summary.
    files = [(p["partition"], canonical(p)) for p in partitions]
    report = {"status":"LEGACY_ARCHIVE_VERIFIED","databases":len(records),
              "tables":sum(len(r["tables"]) for r in records.values()),
              "total_rows":sum(r["total_rows"] for r in records.values()),
              "partitions":[{k:p[k] for k in ("partition","mesh_counts","candidate_count","active_candidates","dirty_days","rule_count")} for p in partitions],
              "native_mapping":[{"old":r["old"],"observed_partitions":sum(any(m["old"] == r["old"] and m["observed_module"] for m in p["source_map"]) for p in partitions)} for r in native_mapping()],
              "evidence_class":"archived_descriptive_not_forward","execution":False}
    output.mkdir(parents=True, exist_ok=False)
    for label, body in files:
        folder = output / label
        folder.mkdir()
        (folder / "audit-summary.json").write_text(body, encoding="utf-8")
    (output / "summary.json").write_text(canonical(report), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.snapshot, a.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
