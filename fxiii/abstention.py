"""Read-only replay of no-trade decisions. Results never enter strategy selection."""
from contextlib import closing
import json
import sqlite3

from .contracts import finite, pair
from .evaluation import outcome
from .journal import canonical
from .mesh import core

HORIZONS = (900, 3600, 14400)
SCHEMA = """
CREATE TABLE IF NOT EXISTS progress(id INTEGER PRIMARY KEY, last_id INTEGER);
INSERT OR IGNORE INTO progress VALUES(1,0);
CREATE TABLE IF NOT EXISTS cases(
 id INTEGER PRIMARY KEY, observation TEXT, symbol TEXT, at REAL, reason TEXT,
 cohort TEXT, context TEXT, options INTEGER);
CREATE TABLE IF NOT EXISTS paths(
 id INTEGER, horizon INTEGER, due REAL, status TEXT DEFAULT 'pending',
 entry REAL, exit REAL, buy REAL, sell REAL, buy_stress REAL, sell_stress REAL,
 PRIMARY KEY(id,horizon));
CREATE INDEX IF NOT EXISTS next_path ON paths(due) WHERE status='pending';
CREATE TABLE IF NOT EXISTS alternatives(
 id INTEGER, option_id TEXT, due REAL, details TEXT, status TEXT DEFAULT 'pending',
 net REAL, stress REAL, entry REAL, exit REAL, PRIMARY KEY(id,option_id));
CREATE INDEX IF NOT EXISTS next_option ON alternatives(due) WHERE status='pending';
"""


def register(db, audit, cutoff):
    last = db.execute("SELECT last_id FROM progress").fetchone()[0]
    rows = audit.execute("""SELECT d.id,d.at,d.payload,r.payload AS review
        FROM decisions d LEFT JOIN decisions r ON r.id=d.id-1 AND r.layer='L2_REVIEW'
        WHERE d.id>? AND d.layer='L2' ORDER BY d.id LIMIT 2000""",(last,))
    for row in rows:
        if row["at"]>cutoff:
            break
        last = row["id"]
        decision = json.loads(row["payload"])
        if decision.get("status")!="no_trade":
            continue
        review = json.loads(row["review"] or "{}")
        obs = decision.get("observation_id")
        symbol = decision.get("symbol")
        matched = bool(obs and pair(symbol) and review.get("observation_id")==obs
                       and review.get("symbol")==symbol)
        at = row["at"]
        reason = decision.get("reason","unknown")
        if decision.get("option_id") is None and finite(decision.get("decided_at")):
            reason = "model_abstained"
        elif reason.startswith("fail_closed:"):
            reason = "decision_failed"
        options = review.get("options",[]) if matched else []
        context = review.get("research_context",{})
        cohort = "forward" if review.get("abstention_version")==1 or decision.get("abstention_version")==1 else "archive"
        db.execute("INSERT INTO cases VALUES(?,?,?,?,?,?,?,?)",
                   (last,obs,symbol,at,reason,cohort,canonical(context),len(options)))
        if not matched or reason=="market_closed":
            continue
        db.executemany("INSERT INTO paths(id,horizon,due) VALUES(?,?,?)",
                       [(last,h,at+h) for h in HORIZONS])
        for option in options:
            horizon = option["horizon_seconds"]
            if option["config"]["exit"] in core.LONG_EXITS:
                horizon = max(horizon,core.DAY)
            db.execute("INSERT INTO alternatives(id,option_id,due,details) VALUES(?,?,?,?)",
                       (last,option["option_id"],option["event_at"]+horizon+120,canonical(option)))
    db.execute("UPDATE progress SET last_id=?",(last,))


def quote(db,symbol,start,end,cutoff):
    return db.execute("""SELECT at,bid,ask FROM observed_quotes
        WHERE symbol=? AND at>? AND at<=? AND origin>? AND origin<=at
        AND at-origin<=5 AND ask>=bid AND bid>0 ORDER BY at LIMIT 1""",
        (symbol,start,min(end,cutoff),start)).fetchone()


def settle_paths(db,market,cutoff):
    rows = db.execute("""SELECT p.id,p.horizon,c.symbol,c.at FROM paths p
        JOIN cases c ON p.id=c.id WHERE p.status='pending' AND p.due<=?
        ORDER BY p.due LIMIT 3000""",(cutoff,)).fetchall()
    for ident,horizon,symbol,at in rows:
        start = quote(market,symbol,at,at+60,cutoff)
        if start is None:
            db.execute("UPDATE paths SET status='missing_entry' WHERE id=? AND horizon=?",(ident,horizon))
            continue
        entry,bid,ask = start
        target = entry+horizon
        end = quote(market,symbol,target,target+120,cutoff)
        if end is None:
            if cutoff>=target+120:
                db.execute("UPDATE paths SET status='missing_exit',entry=? WHERE id=? AND horizon=?",
                           (entry,ident,horizon))
            else:
                db.execute("UPDATE paths SET due=? WHERE id=? AND horizon=?",
                           (max(target,cutoff+1),ident,horizon))
            continue
        exit_at,exit_bid,exit_ask = end
        scale = 20000/(bid+ask)
        extra = ((ask-bid)+(exit_ask-exit_bid))*scale/2
        buy = (exit_bid-ask)*scale
        sell = (bid-exit_ask)*scale
        db.execute("""UPDATE paths SET status='filled',entry=?,exit=?,buy=?,sell=?,
                      buy_stress=?,sell_stress=? WHERE id=? AND horizon=?""",
                   (entry,exit_at,buy,sell,buy-extra,sell-extra,ident,horizon))


def settle_options(db,mesh,key,cutoff):
    rows = db.execute("""SELECT a.id,a.option_id,a.details,c.symbol,c.observation,c.at
        FROM alternatives a JOIN cases c ON a.id=c.id
        WHERE a.status='pending' AND a.due<=? ORDER BY a.due LIMIT 500""",(cutoff,)).fetchall()
    for ident,oid,details,symbol,obs,at in rows:
        decision = dict(symbol=symbol,observation_id=obs,decided_at=at)
        result = outcome(mesh,key,decision,json.loads(details),cutoff)
        if result["status"]=="pending":
            db.execute("UPDATE alternatives SET due=? WHERE id=? AND option_id=?",(cutoff+60,ident,oid))
            continue
        db.execute("""UPDATE alternatives SET status=?,net=?,stress=?,entry=?,exit=?
                      WHERE id=? AND option_id=?""",
                   (result["status"],result.get("ev"),result.get("stress2"),
                    result.get("entry_at"),result.get("exit_at"),ident,oid))


def summary(db):
    groups = [dict(row) for row in db.execute("""
        SELECT cohort,reason,count(*) AS total,sum(options>0) AS with_options,
               sum(observation IS NULL) AS unobserved
        FROM cases GROUP BY cohort,reason ORDER BY cohort DESC,total DESC""")]
    # Compare every recorded candidate, weighting each decision equally.
    candidates = [dict(row) for row in db.execute("""
        WITH per_case AS (
            SELECT c.id,cohort,reason,count(*) AS n,
                   sum(status='pending') AS waiting,
                   sum(status IN ('filled','cancelled')) AS usable,
                   avg(max(net,0)) AS missed,avg(max(-net,0)) AS avoided,
                   avg(net) AS net,avg(stress) AS stress
            FROM cases c JOIN alternatives a ON a.id=c.id GROUP BY c.id)
        SELECT cohort,reason,count(*) AS total,sum(n=usable) AS complete,
               sum(waiting>0) AS pending,sum(waiting=0 AND n>usable) AS missing,
               avg(CASE WHEN n=usable THEN missed END) AS missed,
               avg(CASE WHEN n=usable THEN avoided END) AS avoided,
               avg(CASE WHEN n=usable THEN net END) AS net,
               avg(CASE WHEN n=usable THEN stress END) AS stress
        FROM per_case GROUP BY cohort,reason""")]
    paths = [dict(row) for row in db.execute("""
        SELECT cohort,reason,horizon,count(*) AS total,count(buy) AS filled,
               sum(status='pending') AS pending,sum(status LIKE 'missing%') AS missing,
               avg(buy) AS buy,avg(sell) AS sell,
               avg(buy_stress) AS buy_stress,avg(sell_stress) AS sell_stress,
               avg(max(buy,0)) AS buy_missed,avg(max(-buy,0)) AS buy_avoided,
               avg(max(sell,0)) AS sell_missed,avg(max(-sell,0)) AS sell_avoided
        FROM paths JOIN cases USING(id) GROUP BY cohort,reason,horizon""")]
    conditions = [dict(row) for row in db.execute("""
        WITH tagged AS (
          SELECT reason,buy,sell,
                 CASE WHEN json_extract(context,'$.spread_exceeded') THEN 'wide'
                      WHEN json_extract(context,'$.missing_h1') THEN 'missing_h1'
                      WHEN json_extract(context,'$.strength_bp') IS NULL THEN 'no_strength'
                      ELSE 'available' END AS tag,
                 json_extract(context,'$.strength_bp') AS strength
          FROM paths JOIN cases USING(id) WHERE horizon=3600 AND cohort='forward')
        SELECT reason,tag,count(*) AS total,count(buy) AS filled,
               avg(buy) AS buy,avg(sell) AS sell,
               avg(CASE WHEN strength>0 THEN buy WHEN strength<0 THEN sell END) AS aligned
        FROM tagged GROUP BY reason,tag""")]
    return dict(groups=groups,candidates=candidates,paths=paths,conditions=conditions,execution=False)


def refresh(runtime,cutoff):
    with closing(sqlite3.connect(runtime.root/"abstention.sqlite3",timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        with db,runtime.journal.connect() as audit, runtime.ledger.db() as mesh, closing(
                sqlite3.connect(runtime.market_path.resolve().as_uri()+"?mode=ro",uri=True)) as market:
            db.execute("BEGIN IMMEDIATE")
            register(db,audit,cutoff)
            settle_paths(db,market,cutoff)
            settle_options(db,mesh,runtime.ledger.key,cutoff)
            return summary(db)
