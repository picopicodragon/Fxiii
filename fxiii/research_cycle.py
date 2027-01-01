"""Local correlation campaign ledger. A run never starts the next plan."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from .contracts import require
from .cycle_design import (CAP, FEATURES, OUTCOMES, SAFETY, SECONDS, digest, encode,
                           evaluate, slot, validate)
from .dynamic_l2 import digest_file

DB = "correlation-cycles.sqlite3"
SCHEMA = (
    "CREATE TABLE settings (manifest TEXT, reset_reason TEXT)",
    "CREATE TABLE rounds (number INTEGER PRIMARY KEY, state TEXT, frozen TEXT, seal TEXT, report TEXT, review TEXT, run_id TEXT)",
    "CREATE TABLE pieces (number INTEGER, test TEXT, symbol TEXT, payload TEXT, seal TEXT, PRIMARY KEY(number,test,symbol))",
    "CREATE TABLE journal (at TEXT, number INTEGER, action TEXT, detail TEXT)",
)


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def transaction(home, create=False):
    path = home/DB
    if create:
        home.mkdir(parents=True,exist_ok=True)
    else:
        require(path.is_file(), "init_required")
    db = sqlite3.connect(path,timeout=15)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def record(db, n, action, detail=""):
    stamp = datetime.now(timezone.utc).isoformat()
    db.execute("INSERT INTO journal VALUES(?,?,?,?)",(stamp,n,action,detail))


def engine():
    return {file:digest_file(Path(__file__).with_name(file+".py"))
            for file in ("cycle_design","cycle_matrix","research_cycle","joint_catalog","mt4_bars")}


def manifest(root, expected):
    path = root/"manifest.json"
    require(digest_file(path) == expected, "manifest_changed")
    state = read(path)
    require(state["version"] == "joint-1" and
            all(state[k] is False for k in ("execution","dispatch","promotable")), "unsafe_data")
    return state


def first_round(folder, pinned):
    """Import a finished pre-campaign study without treating it as a fresh test."""
    result = read(folder/"result.json")
    require(result["round"] == 1 and result["cap"] == CAP and result["stopped"] is True, "first")
    for file in ("plan.json","analysis.json"):
        require(result["files"][file] == digest_file(folder/file), "legacy_changed")
    plan, analysis = read(folder/"plan.json"), read(folder/"analysis.json")
    require(plan["input"]["manifest"] == pinned and plan["id"] == analysis["plan"]
            == result["ledger"]["hypothesis"] and len(analysis["primary"]) == 8, "legacy_link")
    payload = dict(**slot(1), blind=False, plan=dict(hypotheses=[dict(id="baseline")]),
                   legacy=plan, ledger=result["ledger"], manifest=pinned)
    report = dict(legacy=analysis["primary"], tests=8, results=[], **SAFETY)
    return payload, report


def init(home, root, first=None):
    pinned = digest_file(root/"manifest.json")
    manifest(root, pinned)
    baseline = first_round(first,pinned) if first else None
    with transaction(home,True) as db:
        for sql in SCHEMA:
            db.execute(sql)
        db.execute("INSERT INTO settings VALUES(?,NULL)", (pinned,))
        record(db,0,"init",pinned)
        if baseline:
            frozen, report = baseline
            db.execute("INSERT INTO rounds VALUES(1,'done',?,?,?,?,NULL)",
                       (encode(frozen),digest(frozen),encode(report),encode(frozen["ledger"])))
            record(db,1,"import",digest(report))


def unpack(row):
    frozen = json.loads(row["frozen"])
    require(digest(frozen) == row["seal"] and frozen["number"] == row["number"], "plan_changed")
    return dict(**frozen,state=row["state"],seal=row["seal"],
                report=json.loads(row["report"] or "null"), review=json.loads(row["review"] or "null"))


def latest(db):
    row = db.execute("SELECT * FROM rounds ORDER BY number DESC LIMIT 1").fetchone()
    return unpack(row) if row else None


def history(db):
    return [unpack(row) for row in db.execute("SELECT * FROM rounds ORDER BY number")]


def upcoming(db):
    last = latest(db)
    require(not last or last["state"] in ("done","aborted"), "finish_current")
    info = slot(last["number"]+1 if last else 1)
    reason = db.execute("SELECT reset_reason FROM settings").fetchone()[0]
    info.update(blind=bool(reason or info["reset"] or info["role"] == "alternative"),
                reset_reason=reason or ("generation" if info["reset"] else None))
    return info


def reset(home, reason):
    require(isinstance(reason,str) and reason.strip(), "reason")
    with transaction(home) as db:
        info = upcoming(db)
        db.execute("UPDATE settings SET reset_reason=?", (reason,))
        record(db,info["number"],"reset",reason)


def brief(home):
    with transaction(home) as db:
        info = upcoming(db)
        # Whitelist only. No paths, claims, data-dependent scores, reasons or parent IDs.
        return dict(round=info["number"],role=info["role"],blind=info["blind"],
                    frames=list(SECONDS),features=sorted(FEATURES),outcomes=sorted(OUTCOMES),
                    periods=[1,2,3], rule="exploratory_only", **SAFETY)


def status(home):
    with transaction(home) as db:
        last = latest(db)
        n = last["number"] if last else 0
        state = last["state"] if last else "empty"
        idle = state in ("done","aborted","empty")
        tests = sum((r["report"] or {}).get("tests",len(r["plan"]["hypotheses"])) for r in history(db))
        count = db.execute("SELECT COUNT(*) FROM pieces WHERE number=?", (n,)).fetchone()[0]
        total = sum(len(h.get("design",{}).get("pairs",[])) for h in last["plan"]["hypotheses"]) if last else 0
        return dict(number=n,cap=CAP,state=state,completed_parts=count,total_parts=total,
                    tests_reserved=tests,next=upcoming(db) if idle and n<CAP else None, **SAFETY)


def register(home, root, config):
    with transaction(home) as db:
        info = upcoming(db)
        pinned = db.execute("SELECT manifest FROM settings").fetchone()[0]
        m = manifest(root,pinned)
        if isinstance(config,dict) and "researcher" in config:
            from .cycle_portfolio import profile
            config = dict(config)
            info["researcher"] = profile(config.pop("researcher"),"xhigh")
        plan = validate(config,history(db),info["blind"])
        for h in plan["hypotheses"]:
            d = h["design"]
            frames = {d["frame"]} | {x["frame"] for x in d["given"]+d["signal"]}
            for symbol in d["pairs"]:
                for frame in frames:
                    for suffix in ("bars","events"):
                        name = f"{d['source']}_{symbol}_{frame}.{suffix}.npy"
                        require(name in m["outputs"], "missing_series")
        frozen = dict(**info,plan=plan,manifest=pinned,engine=engine())
        n,seal = info["number"],digest(frozen)
        db.execute("INSERT INTO rounds VALUES(?,'ready',?,?,NULL,NULL,NULL)",(n,encode(frozen),seal))
        db.execute("UPDATE settings SET reset_reason=NULL")
        record(db,n,"freeze",seal)
        return seal


def change(db, n, state, detail=""):
    db.execute("UPDATE rounds SET state=? WHERE number=?", (state,n))
    record(db,n,state,detail)


def transition(home, n, action, reason=""):
    with transaction(home) as db:
        row = latest(db)
        require(row and n == row["number"] and row["state"] in ("ready","paused","running"),"inactive")
        if action == "abort":
            require(reason.strip(),"reason")
            change(db,n,"aborted",reason)
        else:
            require(action == "pause" and row["state"] != "paused", "transition")
            change(db,n,"paused")


def comparisons(old, h, score, implementation=None):
    result = []
    for prev in old:
        if prev["state"] != "done":
            continue
        report = prev["report"]
        for prior in report["results"]:
            if (prior["design"] == score["design"] and prev.get("engine") == implementation):
                a,b = score["check"]["delta"],prior["check"]["delta"]
                result.append(dict(round=prev["number"],id=prior["id"],same_design=True,
                                   difference=a-b if a is not None and b is not None else None))
            elif h["parent"] == str(prev["number"])+"/"+prior["id"]:
                result.append(dict(round=prev["number"],id=prior["id"],same_design=False,
                                   prior=prior["check"]["delta"],difference=None))
        if "legacy" in report and h["parent"] == "1/baseline":
            result.append(dict(round=1,same_design=False,legacy=report["legacy"],difference=None))
    return result


def summary(history_rows, current, scores):
    n = current["number"]
    known = {s["design"] for old in history_rows if old["report"] for s in old["report"]["results"]}
    new = [s for s in scores if s["design"] not in known]
    advance = any(s["screen"] for s in new)
    stale = not advance and len(history_rows) >= 2 and all(
        (row["report"] or {}).get("advance") is False for row in history_rows[-2:])
    out = dict(results=scores, tests=len(scores), novel=len(new), advance=advance, stagnant=stale,
               reset_suggested=stale, **SAFETY)
    if n % 6 == 0:
        window = history_rows[-(23 if n%24 == 0 else 5):]
        out["summary"] = [dict(number=row["number"], state=row["state"],
                               tests=(row["report"] or {}).get("tests",len(row["plan"]["hypotheses"])),
                               screened=[s["id"] for s in (row["report"] or {}).get("results",[]) if s["screen"]])
                          for row in window+[dict(current,report=out)]]
    return out


def checkpoints(db, row):
    parts = {}
    for x in db.execute("SELECT * FROM pieces WHERE number=? ORDER BY test,symbol",(row["number"],)):
        key = (x["test"],x["symbol"])
        value = json.loads(x["payload"])
        require(digest([row["seal"],*key,value]) == x["seal"],"changed_checkpoint")
        parts[key] = value
    return parts


def active(db, n, token):
    return db.execute("SELECT 1 FROM rounds WHERE number=? AND run_id=? AND state='running'",
                      (n,token)).fetchone() is not None


def progress(db, n, completed, total):
    """Record every crossed decile with the checkpoint. Review alone means 100%."""
    require(0 < completed <= total, "progress_count")
    previous = (completed-1)*10//total
    reached = min(completed*10//total,9)
    for step in range(previous+1,reached+1):
        record(db,n,"progress",str(step*10))


def run(home, root, n, resume=False, limit=None):
    from uuid import uuid4
    from . import cycle_matrix as matrix
    token = uuid4().hex
    require(limit is None or type(limit) is int and limit > 0, "limit")
    with transaction(home) as db:
        row = latest(db)
        require(row and row["number"] == n and row["state"] == ("paused" if resume else "ready"), "state")
        require(row["engine"] == engine(), "engine_changed")
        m = manifest(root,row["manifest"])
        parts = checkpoints(db,row)
        db.execute("UPDATE rounds SET run_id=? WHERE number=?", (token,n))
        change(db,n,"running")
    tests,seal = row["plan"]["hypotheses"],row["seal"]
    total = sum(len(h["design"]["pairs"]) for h in tests)
    completed = len(parts)
    try:
        for h in tests:
            d = h["design"]
            for symbol in d["pairs"]:
                key = (h["id"],symbol)
                if key in parts:
                    continue
                with transaction(home) as db:
                    if not active(db,n,token):
                        return
                    if limit == 0:
                        change(db,n,"paused","limit")
                        return
                frames = matrix.read_frames(root,m,d,symbol)
                data = matrix.analyze(frames,d)
                del frames
                with transaction(home) as db:
                    if not active(db,n,token):
                        return
                    db.execute("INSERT INTO pieces VALUES(?,?,?,?,?)",
                               (n,*key,encode(data),digest([seal,*key,data])))
                    completed += 1
                    progress(db,n,completed,total)
                if limit is not None:
                    limit -= 1
        with transaction(home) as db:
            if not active(db,n,token):
                return
            past, parts = history(db)[:-1], checkpoints(db,row)
            scores = []
            for h in tests:
                data = [parts[h["id"],s] for s in h["design"]["pairs"]]
                score = evaluate(h,data,len(tests))
                score["comparisons"] = comparisons(past,h,score,row["engine"])
                scores.append(score)
            report = summary(past,row,scores)
            db.execute("UPDATE rounds SET report=? WHERE number=?", (encode(report),n))
            change(db,n,"review",digest(report))
    except BaseException as exc:
        with transaction(home) as db:
            if active(db,n,token):
                change(db,n,"paused",type(exc).__name__)
        raise


def review(home, n, note):
    from .cycle_portfolio import validate_review
    with transaction(home) as db:
        row = latest(db)
        require(row and row["number"] == n and row["state"] == "review", "review_state")
        validate_review(row,note)
        db.execute("UPDATE rounds SET review=? WHERE number=?", (encode(note),n))
        change(db,n,"done",digest(note))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    cmds = parser.add_subparsers(dest="cmd",required=True)
    for cmd in ("init","plan","run","resume","pause","abort","review","reset","status",
                "history","brief","report"):
        sub = cmds.add_parser(cmd)
        if cmd in ("run","resume","pause","abort","review","report"):
            sub.add_argument("number",type=int)
        if cmd in ("init","plan","run","resume"):
            sub.add_argument("root",type=Path)
        if cmd == "init":
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--first",type=Path)
            group.add_argument("--new",action="store_true")
        if cmd in ("run","resume"):
            sub.add_argument("--limit",type=int)
        if cmd in ("abort","reset"):
            sub.add_argument("reason")
        if cmd in ("plan","review"):
            sub.add_argument("file",type=Path)
    args = parser.parse_args()
    cmd, home = args.cmd,args.home
    if cmd in ("run","resume","review","pause","abort"):
        from . import notifications
        notifications.ensure(notifications.home())
    payload = None
    if cmd == "init":
        init(home,args.root,args.first)
    elif cmd == "plan":
        register(home,args.root,read(args.file))
    elif cmd in ("pause","abort"):
        transition(home,args.number,cmd,getattr(args,"reason",""))
    elif cmd in ("run","resume"):
        run(home,args.root,args.number,cmd=="resume",args.limit)
    elif cmd == "review":
        review(home,args.number,read(args.file))
    elif cmd == "reset":
        reset(home,args.reason)
    elif cmd == "brief":
        payload = brief(home)
    elif cmd in ("history","report"):
        with transaction(home) as db:
            if cmd == "history":
                payload = dict(rounds=history(db),journal=[dict(x) for x in db.execute(
                    "SELECT * FROM journal ORDER BY rowid")])
            else:
                item = db.execute("SELECT * FROM rounds WHERE number=?",(args.number,)).fetchone()
                require(item is not None and item["report"] is not None,"unfinished")
                payload = unpack(item)
    print(json.dumps(payload if payload is not None else status(home),
                     ensure_ascii=False,allow_nan=False,indent=2))


if __name__ == "__main__":
    main()
