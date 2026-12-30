"""Codex research notebook. No replay, network or registration entry points."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time

from . import coverage as c, research_link

FIELDS={
    "hypothesis":{"claim","reason","counterexample","train","validation","cost","metric","reject_if"},
    "result":{"evidence","finding","limitations","decision","next"},
    "failure":{"evidence","reason","next"},
    "question":{"question","next"},
    "refutation":{"evidence","counterexample","next"},
}
SCHEMA="CREATE TABLE IF NOT EXISTS notes(id TEXT PRIMARY KEY, payload TEXT NOT NULL)"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def notebook(home):
    path=home/"codex-research.sqlite3"
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        items=[]
        for key,payload in db.execute("SELECT id,payload FROM notes ORDER BY rowid"):
            if sha256(payload.encode()).hexdigest()!=key:
                raise ValueError("changed_note")
            items.append(dict(id=key,**json.loads(payload)))
        return items


def append(home,kind,fields,parent=None):
    if (kind not in FIELDS or not isinstance(fields,dict) or set(fields)!=FIELDS[kind]
            or any(not isinstance(v,str) or not v.strip() for v in fields.values())):
        raise ValueError("note_fields")
    if kind in ("result","failure","refutation") and not parent:
        raise ValueError("missing_parent")
    if kind=="hypothesis":
        a,b,d,e=[datetime.fromisoformat(v) for k in ("train","validation")
                 for v in fields[k].split("/")]
        if not a<b<=d<e:
            raise ValueError("overlap")
    stamp=datetime.now(timezone.utc).isoformat()
    payload=c.core.encode(dict(kind=kind,parent=parent,fields=fields,created=stamp))
    key=sha256(payload.encode()).hexdigest()
    home.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(home/"codex-research.sqlite3")) as db,db:
        db.execute(SCHEMA)
        if parent is not None and not db.execute("SELECT 1 FROM notes WHERE id=?",(parent,)).fetchone():
            raise ValueError("unknown_parent")
        db.execute("INSERT INTO notes VALUES(?,?)",(key,payload))
    return key


def review(folder):
    # Read completed outputs only. Never pass this review back to the sampler.
    data=read(folder/"cumulative.json")
    curves={"mesh":data["metrics"]} if "folders" in data else data
    output={}
    for year,rows in curves.items():
        if not rows or any(row["run"]!=j for j,row in enumerate(rows,1)):
            raise ValueError("sequence")
        checkpoints=[]
        for fraction in (.1,.2,.3,.5,.75,1.):
            row=next((r for r in rows if r["coverage"]>=fraction),None)
            if row:
                checkpoints.append(dict(target=fraction,actual=row["coverage"],run=row["run"],
                    recall=row["cumulative_recall"],advantage=row["advantage"]))
        output[year]=dict(checkpoints=checkpoints,last=rows[-1],
                          behind_random=[r["run"] for r in rows if r["advantage"]<0])
    return dict(source=folder.name,sha256=sha256((folder/"cumulative.json").read_bytes()).hexdigest(),
                folds=output,execution=False,independent=False)


def packet(home,series=None,forward=None):
    notes=notebook(home)
    linked={x["parent"] for x in notes}
    packet=dict(notes=notes,open_items=[x["id"] for x in notes if x["id"] not in linked],
                execution=False,dispatch=False)
    if series:
        packet["search"]=review(series)
    if forward:
        with closing(sqlite3.connect(forward.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            db.execute("BEGIN")
            packet["forward"]=research_link.summary(db,time.time())
    return packet


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--record",choices=FIELDS)
    cli.add_argument("--fields",type=Path)
    cli.add_argument("--parent")
    cli.add_argument("--series",type=Path)
    cli.add_argument("--forward",type=Path)
    args=cli.parse_args()
    home=c.HOME/"codex"
    if args.record:
        if not args.fields or args.series or args.forward:
            cli.error("record requires --fields only, plus optional --parent")
        print(append(home,args.record,read(args.fields),args.parent))
    elif args.parent or args.fields:
        cli.error("missing --record")
    else:
        data=packet(home,args.series,args.forward)
        home.mkdir(parents=True,exist_ok=True)
        path=home/("review-"+sha256(c.core.encode(data).encode()).hexdigest()+".json")
        if not path.exists():
            with path.open("x",encoding="utf-8") as f:
                f.write(c.core.encode(data))
        print(path)


if __name__=="__main__":
    main()
