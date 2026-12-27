"""旧DBの識別子単位の移行台帳。原本・スナップショットを変更しない。"""
import argparse,base64
from collections import Counter
from contextlib import closing
import json
import sys
from pathlib import Path
from .legacy_archive import EXPECTED, MESH_TABLES, connect, frozen, keys
from .migrate import counts, quote
from .journal import canonical
from .mesh import core
from .registry import native_mapping

ID_COLUMNS=("strategy","book","rule","module","family","variant")
SOURCE_FAMILIES=("universe","relative_volume","edge","exit_v2","independent","unified","forecast","rrl")


def classify(name):
    if name in ("context_signal",):return "context_only"
    if name in core.LAYERS["direction"][1] and not name.startswith(("recorded/","source/")):return "static_axis"
    if name.startswith("recorded/"):return "recorded_native_or_book"
    if name.startswith("source/"):
        parts=name.split("/",2)
        if len(parts)==3 and parts[1] in SOURCE_FAMILIES and parts[2]:return parts[1]
    return "unknown_preserved"


def inventory(source,output,archive):
    source,output,archive=source.resolve(),output.resolve(),archive.resolve()
    if output.exists() or source==output or source in output.parents or output in source.parents or archive==output or archive in output.parents or output in archive.parents:
        raise ValueError("output must be new and separate")
    manifest=json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    previous=json.loads((archive/"summary.json").read_text(encoding="utf-8"))
    if manifest["version"]!=1 or manifest["status"]!="snapshot_verified" or manifest["errors"] or previous["status"]!="LEGACY_ARCHIVE_VERIFIED":
        raise ValueError("unverified_source")
    records={r["name"]:r for r in manifest["databases"]}
    if set(records)!=EXPECTED or len(records)!=len(manifest["databases"]) or {p.name for p in source.glob("*.sqlite3")}!=EXPECTED:
        raise ValueError("inventory_mismatch")
    if sum(r["total_rows"] for r in records.values())!=previous["total_rows"]:
        raise ValueError("archive_snapshot_count_mismatch")
    # Use same ordinal account partition mapping as the first archive.
    for name in ("mesh-research.sqlite3","nextgen-research.sqlite3"):
        frozen(source/name,records[name])
    with closing(connect(source/"mesh-research.sqlite3")) as mesh,closing(connect(source/"nextgen-research.sqlite3")) as ng:
        scoped=sorted(keys(mesh,MESH_TABLES)|keys(ng,("rules",)))
        labels={key:f"partition-{i:03d}" for i,key in enumerate(scoped,1)}
        partitions=[]
        for key,label in labels.items():
            modules={r[0]:{"observations":0,"decisions":Counter()} for r in mesh.execute("SELECT module FROM mesh_modules WHERE account=? AND server=? ORDER BY module",key)}
            unknown_sources=Counter();event_count=0
            for r in mesh.execute("SELECT sources FROM mesh_events WHERE account=? AND server=?",key):
                event_count+=1; data=json.loads(r[0])
                if not isinstance(data,dict):raise ValueError("invalid_source_encoding")
                for name,e in data.items():
                    if name=="context_signal":continue
                    if not isinstance(e,dict):raise ValueError("invalid_source_evidence")
                    if name not in modules:unknown_sources[name]+=1;continue
                    modules[name]["observations"]+=1
                    decision=e.get("decision")
                    modules[name]["decisions"][decision if decision in ("accepted","rejected","benchmark") else "other_or_missing"]+=1
            candidates=[dict(r) for r in mesh.execute("SELECT id,config,registered,cohort,stage,parent,state FROM mv_candidates WHERE account=? AND server=? ORDER BY id",key)]
            for c in candidates:
                c["config"]=json.loads(c["config"])
                if set(c["config"])!=set(core.LAYERS):raise ValueError("mesh_axis_mismatch")
                d=c["config"]["direction"]
                c["mapping_state"]="static" if d in core.LAYERS["direction"][1] else "observed" if d in modules else "unobserved_preserved"
            rules=[dict(r) for r in ng.execute("SELECT id,created,source,strategy,feature,op,threshold,side,horizon,parent FROM rules WHERE account=? AND server=? ORDER BY id",key)]
            for r in rules:
                dest="source/unified/"+str(r["id"])
                r["mesh_registration"]=dest if dest in modules else None
                r["state"]="observed_reference" if dest in modules else "archived_rule_only"
            saved=next((row for row in previous["partitions"] if row["partition"]==label),None)
            if not saved or (event_count,len(modules),len(candidates),len(rules))!=(saved["mesh_counts"]["events"],saved["mesh_counts"]["source_modules"],saved["candidate_count"],saved["rule_count"]):
                raise ValueError("partition_mismatch")
            old=json.loads((archive/label/"audit-summary.json").read_text(encoding="utf-8"))
            if {r["id"]:r["config"] for r in old["legacy_candidates"]}!={r["id"]:r["config"] for r in candidates} or {r["id"] for r in old["legacy_rules"]}!={r["id"] for r in rules}:
                raise ValueError("archive_identifier_mismatch")
            mapped=[{"old":name,"mesh_direction":name,"family":classify(name),
                     "observations":row["observations"],"decisions":dict(row["decisions"]),
                     "state":"archived_reference_not_forward"} for name,row in modules.items()]
            partitions.append({"partition":label,"events":event_count,"modules":mapped,"unregistered_event_sources":dict(unknown_sources),"candidates":candidates,"rules":rules})
    if len(partitions)!=len(previous["partitions"]):raise ValueError("partition_count_mismatch")
    catalog_entries=[]; totals=Counter(); extra_keys={}
    for name,r in sorted(records.items()):
        print("LINEAGE "+name,file=sys.stderr,flush=True)
        if r["integrity"]!="ok" or r["source_snapshot_content_match"] is not True or r["source_snapshot_counts_match"] is not True:
            raise ValueError("unverified_db")
        if name not in ("mesh-research.sqlite3","nextgen-research.sqlite3"):frozen(source/name,r)
        with closing(connect(source/name)) as db:
            if counts(db)!=r["tables"]:raise ValueError("table_count_mismatch")
            for table,nrows in r["tables"].items():
                cols={r[1] for r in db.execute("PRAGMA table_info("+quote(table)+")")}
                scope={"account","server"}<=cols
                for column in ID_COLUMNS:
                    if column not in cols:continue
                    c=quote(column);t=quote(table)
                    sql=f"SELECT account,server,{c},COUNT(*) FROM {t} GROUP BY account,server,{c}" if scope else f"SELECT {c},COUNT(*) FROM {t} GROUP BY {c}"
                    group_count=0;seen=0
                    for row in db.execute(sql):
                        if scope:
                            key=tuple(row[:2])
                            label=labels.get(key)
                            if label is None:
                                label=extra_keys.setdefault(key,f"other-partition-{len(extra_keys)+1:03d}")
                            ident,n=row[2:]
                        else:
                            label="unscoped";ident,n=row
                        # Never expose account/server. Exact identifier text is local only.
                        if ident is not None and not isinstance(ident,(str,int,float)):
                            ident={"blob_base64":base64.b64encode(ident).decode("ascii")} if isinstance(ident,bytes) else {"unsupported_type":type(ident).__name__}
                        catalog_entries.append({"database":name,"table":table,"column":column,"partition":label,"identifier":ident,"rows":n})
                        group_count+=1;seen+=n
                    if seen!=nrows:raise ValueError("identifier_count_mismatch")
                    totals["scanned_columns"]+=1;totals["identifier_groups"]+=group_count;totals["row_column_occurrences"]+=seen
    summary={"status":"LEGACY_LINEAGE_VERIFIED","databases":len(records),"tables":sum(len(r["tables"]) for r in records.values()),
             "total_rows":previous["total_rows"],"identifier_scan":dict(totals),
             "partitions":[{"partition":p["partition"],"events":p["events"],"modules":len(p["modules"]),
                            "families":dict(sorted(Counter(r["family"] for r in p["modules"]).items())),
                            "unregistered_event_source_count":len(p["unregistered_event_sources"]),
                            "candidate_count":len(p["candidates"]),"rule_count":len(p["rules"]),
                            "rules_observed_in_mesh":sum(r["mesh_registration"] is not None for r in p["rules"])} for p in partitions],
             "native":[{"strategy":r["old"],"source":r["native_source"],
                        "recorded_module_partitions":sum(any(m["old"]==r["direction"] for m in p["modules"]) for p in partitions),
                        "legacy_trade_rows":sum(x["rows"] for x in catalog_entries if x["database"]=="fxii.sqlite3" and x["table"]=="strategy_trades" and x["column"]=="strategy" and x["identifier"]==r["old"])} for r in native_mapping()],
             "execution":False,"evidence_class":"archived_descriptive_not_forward"}
    # All files are local; do not share identifiers or DB material to GitHub.
    body=canonical({"partitions":partitions,"identifier_inventory":catalog_entries,"execution":False})
    serialized=canonical(summary)
    output.mkdir(parents=True,exist_ok=False)
    (output/"lineage.local.json").write_text(body,encoding="utf-8")
    (output/"summary.json").write_text(serialized,encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(inventory(a.snapshot,a.output,a.archive),ensure_ascii=False,indent=2))

if __name__=="__main__":main()
