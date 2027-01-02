"""Local prospective transition ledger. Never schedules a request or changes a trade."""
from collections import Counter
from contextlib import closing
import json
import math
import sqlite3

from . import fundamentals as fund, public_macro, turning
from .contracts import finite, require
from .journal import canonical
from .turning import STEP
from .central_bank import CURRENCY

FILE = "transition-v1.sqlite3"
GRACE = 900
SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions(
 symbol TEXT, origin INTEGER, token TEXT, issued REAL, kind TEXT, data TEXT,
 due INTEGER, path TEXT, status TEXT,
 PRIMARY KEY(symbol,origin,token));
CREATE INDEX IF NOT EXISTS pending ON predictions(status,due);
CREATE TABLE IF NOT EXISTS panel_marks(
 provider TEXT, model TEXT, observation TEXT, symbol TEXT, origin INTEGER,
 issued REAL, data TEXT, PRIMARY KEY(provider,observation));
CREATE TABLE IF NOT EXISTS receipts(
 symbol TEXT, origin INTEGER, received REAL, state TEXT, bid REAL, ask REAL,
 PRIMARY KEY(symbol,origin));
"""


def cached(root, symbol, now, scale):
    path = root / "timesfm.sqlite3"
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=.05)) as db:
        row = db.execute("""SELECT origin,issued,target,base,predicted,job FROM forecasts
            WHERE symbol=? AND target-origin=? AND origin<=issued AND issued<=?
            AND target>? ORDER BY issued DESC LIMIT 1""",(symbol,STEP,now,now)).fetchone()
    if row:
        origin,issued,target,base,value,job = row
        if (all(map(finite,row[:5])) and 0 <= issued-origin < 3600 and base>0 and value>0):
            return dict(issued=issued, target=target, job=job,
                        pressure=math.tanh(math.log(value/base)*10000/scale))


def mature(db, symbol, origin, receipt):
    """Every intervening H4 boundary is required, including the first one."""
    pending = db.execute("""SELECT rowid,path FROM predictions
                            WHERE status='pending' AND symbol=? AND due=? AND issued<?""",
                         (symbol,origin,origin)).fetchall()
    for key, raw in pending:
        seq = json.loads(raw)
        seq.append(receipt)
        db.execute("UPDATE predictions SET path=?,due=?,status=? WHERE rowid=?",
                   (canonical(seq),origin+STEP,"complete" if len(seq)==6 else "pending",key))


def completed_votes(root, now):
    path = root/"panel.sqlite3"
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=.05)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='completions'").fetchone():
            return []
        return db.execute("""SELECT c.symbol,c.completed,v.provider,v.model,v.observation,
            v.vote,v.primary_vote,v.elapsed,v.tokens FROM completions c JOIN votes v
            USING(provider,layer,observation) WHERE completed BETWEEN ? AND ?
            AND v.layer='L3' AND v.status='valid'""",(now-120,now)).fetchall()


def observe(db, root, symbol, data, snapshot, now, allow_tf, votes=()):
    obs = data["observation"]
    require(obs["symbol"]==symbol and 0 <= now-obs["received"] <= 120
            and 0 < obs["bid"] <= obs["ask"],"stale_quote")
    frame = data["frames"]["H4"]
    market = turning.market(frame,now)
    origin = market["origin"]
    require(origin <= obs["origin"] <= obs["received"], "quote_before_bar")
    if now-origin <= GRACE:
        point = dict(at=now,state=market["state"],bid=obs["bid"],ask=obs["ask"],
                     move=market["last_move_bp"],pressure=market["pressure"])
        if db.execute("""INSERT OR IGNORE INTO receipts(symbol,origin,received,state,bid,ask)
                          VALUES(?,?,?,?,?,?)""",
                      (symbol,origin,now,market["state"],obs["bid"],obs["ask"])).rowcount:
            mature(db,symbol,origin,point)
    if origin+STEP-now < 300:
        return "too_late"
    for s,at,name,model,identity,vote,primary,elapsed,tokens in votes:
        if symbol==s and at<=obs["origin"]:
            record = dict(vote=vote,primary=primary,completed=at,bid=obs["bid"],ask=obs["ask"],
                          elapsed=elapsed,tokens=tokens,quote_at=obs["origin"])
            db.execute("INSERT OR IGNORE INTO panel_marks VALUES(?,?,?,?,?,?,?)",
                       (name,model,identity,s,origin,now,canonical(record)))
    problems = []
    try:
        ai = turning.interpretation(data.get("macro"),symbol,now)
    except (ValueError,KeyError,TypeError,ArithmeticError):
        ai = None
        problems.append("invalid_macro")
    econ = turning.economics(snapshot,symbol,now)
    tf = None
    if ai and allow_tf:
        try:
            tf = cached(root,symbol,now,market["scale_bp"])
        except (sqlite3.Error,OSError,ValueError,ArithmeticError):
            problems.append("cache_unavailable")
    token = fund.digest([ai and ai["id"],econ,tf and tf["job"]])
    if db.execute("SELECT 1 FROM predictions WHERE symbol=? AND origin=? AND token=?",
                  (symbol,origin,token)).fetchone():
        return "duplicate"
    previous = db.execute("SELECT 1 FROM predictions WHERE symbol=? AND origin=?",
                          (symbol,origin)).fetchone()
    if previous and not (ai or econ):
        return "no_update"
    kind = "update" if previous else "initial"
    arms = turning.compare(symbol,market,now,ai,econ,tf)
    if econ and econ["scheduled"]:
        schedule = dict(scheduled=econ["scheduled"],releases=[])
        arms["S"] = turning.forecast(symbol,market,now,data=schedule)
        if ai:
            arms["T"] = turning.forecast(symbol,market,now,data=schedule,ai=ai)
    if econ and ai:
        arms["F"] = turning.forecast(symbol,market,now,ai=ai,data=econ)
        if tf:
            arms["G"] = turning.forecast(symbol,market,now,ai=ai,data=econ,tf=tf)
    events = [v for v in snapshot.get("calendar") or [] if econ and
              v["scheduled"] in econ["scheduled"] and v["observed"]<=now
              and CURRENCY.get(v["source"]) in (symbol[:3],symbol[3:])]
    row = dict(market=market,ai=ai,economics=econ,tf=tf,arms=arms,
               events=events, version=2, quote_at=obs["origin"],
               bid=obs["bid"],ask=obs["ask"],received=obs["received"],
               observation_id=obs["id"],issues=problems,calibrated=False,dispatch=False)
    db.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,'[]','pending')",
               (symbol,origin,token,now,kind,canonical(row),origin+STEP))
    return "paired" if ai else "technical_only" if not econ else "quantitative"


def capture(runtime, claimed, now, allow_tf=False):
    path = runtime.root / FILE
    if not claimed and not path.exists():
        return {"status":"no_observations"}
    stats = Counter()
    snapshot = {}
    if claimed and public_macro.approved(runtime.root,"fetch_public_feeds"):
        try:
            snapshot = runtime.macro.snapshot(now)
        except (sqlite3.Error,OSError,ValueError,KeyError,TypeError):
            stats["public_unavailable"] += 1
    with closing(sqlite3.connect(path,timeout=.1)) as db, db:
        db.executescript(SCHEMA)
        stats["censored"] = db.execute("""UPDATE predictions SET status='gap'
            WHERE status='pending' AND due<?""",(now-GRACE,)).rowcount
        try:
            votes = completed_votes(runtime.root,now) if claimed else []
        except (OSError,sqlite3.Error):
            votes = []
            stats["panel_unavailable"] += 1
        for symbol,(_,data) in claimed.items():
            try:
                stats[observe(db,runtime.root,symbol,data,snapshot,now,allow_tf,votes)] += 1
            except (KeyError,TypeError,ValueError,ArithmeticError,IndexError):
                stats["missing_or_invalid"] += 1
        active = {}
        for symbol,issued,raw in db.execute("""SELECT symbol,issued,data FROM predictions
                WHERE status='pending' AND issued>? AND origin+?>? ORDER BY issued""",
                (now-STEP,STEP,now)):
            row = json.loads(raw)
            ai = row["ai"]
            use = ("D" if ai and now < ai["valid_until"]
                   and public_macro.approved(runtime.root,"openai_analysis") else "A")
            arm = row["arms"][use]
            active[symbol] = dict(issued=issued,arm=use,current=row["market"]["state"],
                                  window=arm["window"],change=arm["change"],
                                  cutoffs=[arm["drivers"][n-1]["until"] for n in turning.WINDOWS],
                                  valid_until=ai["valid_until"] if use=="D" else None,
                                  destination=arm["destination"],available=sorted(row["arms"]))
    from .portfolio.ability import TARGETS
    return dict(status="shadow",counts=dict(stats),latest=active,calibrated=False,
                capability_targets=TARGETS,dispatch=False)
