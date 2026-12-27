"""旧原本を変更しないローカル移行。各DBは独立の整合スナップショット。"""
import argparse, hashlib, json, os, shutil, sqlite3, time, zipfile
from contextlib import closing
from pathlib import Path
from .journal import canonical

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):h.update(data)
    return h.hexdigest()

def quote(name):return '"'+name.replace('"','""')+'"'

def counts(db):
    result={}
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        result[name]=db.execute("SELECT count(*) FROM "+quote(name)).fetchone()[0]
    return result

def content_digest(db):
    h=hashlib.sha256()
    for statement in db.iterdump():
        h.update(statement.encode("utf-8"));h.update(b"\n")
    return h.hexdigest()

def snapshot(src,dst):
    if dst.exists(): raise FileExistsError(dst.name)
    if Path(str(src)+"-wal").exists() and not Path(str(src)+"-shm").exists():
        raise RuntimeError("WAL without SHM: source untouched; request safe backup")
    before=src.stat()
    with closing(sqlite3.connect(src.resolve().as_uri()+"?mode=ro",uri=True,timeout=3)) as a, closing(sqlite3.connect(dst)) as b:
        a.execute("PRAGMA query_only=ON");a.execute("BEGIN")
        try:
            # Pin a read snapshot by reading schema; counts and backup cover that snapshot.
            # Per-DB snapshot, not an account-wide atomic cut.
            started=time.time()
            source_counts=counts(a)
            a.backup(b,pages=128,sleep=.1)
            target_counts=counts(b)
            source_hash=content_digest(a); target_hash=content_digest(b)
            if source_hash!=target_hash or source_counts!=target_counts or b.execute("PRAGMA integrity_check").fetchall()!=[("ok",)]:
                raise RuntimeError("snapshot mismatch")
            b.commit()
        finally:a.rollback()
    return {"name":src.name,"tables":target_counts,"total_rows":sum(target_counts.values()),
            "sha256":digest(dst),"bytes":dst.stat().st_size,"snapshot_started_utc":started,"snapshot_finished_utc":time.time(),
            "source_size_at_open":before.st_size,"integrity":"ok","source_snapshot_counts_match":True,"logical_content_sha256":target_hash,"source_snapshot_content_match":True}

def load_audit(path):
    # Read required members, never extract untrusted paths or execute content.
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or sum(i.file_size for i in z.infolist())>256*1024*1024:raise ValueError("invalid_audit_archive")
        def read(n):return json.loads(z.read(n).decode("utf-8-sig"))
        mesh=read("mesh.json");val=read("mesh_validation.json");ng=read("nextgen.json")
        catalog={k:{"label":v["label"],"options":v["options"]} for k,v in mesh["layers"].items()}
        return {"type":"legacy_audit_archive","revision":z.read("version.txt").decode("utf-8-sig").strip(),
                "members":len(names),"sha256":digest(path),"mesh_counts":{k:mesh[k] for k in ("events","closed","pending","missing","source_modules","logical_combinations")},
                "candidate_count":len(val["candidates"]),"active_candidates":val["active_candidates"],"rule_count":len(ng["rules"]),
                "catalog":catalog,"legacy_candidates":val["candidates"],"legacy_rankings":val["rankings"],"legacy_history":val["history"],
                "legacy_rules":ng["rules"],"source_map":[{"old":x,"mesh_direction":x,"state":"archived_observed_source"} for x in catalog["direction"]["options"]],"evidence_class":"archived_descriptive_not_forward","execution":False}

def run(source,dest,audit=None):
    source=source.resolve();dest=dest.resolve()
    if not source.is_dir() or dest==source or source in dest.parents or dest in source.parents:raise ValueError("source and destination must be separate")
    found=sorted(source.glob("*.sqlite3"))
    if not found:raise ValueError("no database sources")
    dest.mkdir(parents=True,exist_ok=False)
    report={"version":1,"status":"incomplete","databases":[],"errors":[],"audit":None}
    for p in found:
        try:report["databases"].append(snapshot(p,dest/p.name))
        except (OSError,sqlite3.Error,RuntimeError) as exc:report["errors"].append({"name":p.name,"error":type(exc).__name__})
    if audit:
        try:
            summary=load_audit(audit)
            shutil.copyfile(audit,dest/"legacy-audit.zip")
            if digest(dest/"legacy-audit.zip")!=summary["sha256"]:raise RuntimeError("audit hash mismatch")
            (dest/"audit-summary.json").write_text(canonical(summary),encoding="utf-8")
            report["audit"]={k:summary[k] for k in ("revision","members","sha256","mesh_counts","candidate_count","rule_count","evidence_class")}
        except (OSError,ValueError,RuntimeError,KeyError,zipfile.BadZipFile) as exc:report["errors"].append({"name":"audit","error":type(exc).__name__})
    report["status"]="snapshot_verified" if not report["errors"] else "incomplete"
    (dest/"manifest.json").write_text(canonical(report),encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--destination",type=Path,required=True);p.add_argument("--audit",type=Path)
    a=p.parse_args();report=run(a.source,a.destination,a.audit)
    # Safe to share only summary; files themselves contain private account data.
    print(json.dumps({"status":report["status"],"databases":[{"name":r["name"],"tables":len(r["tables"]),"total_rows":r["total_rows"],"integrity":r["integrity"],"sha256":r["sha256"]} for r in report["databases"]],"errors":report["errors"],"audit":report["audit"]},ensure_ascii=False,indent=2))
    return 0 if report["status"]=="snapshot_verified" else 1
if __name__=="__main__":raise SystemExit(main())
