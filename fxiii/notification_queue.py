"""Persistent, recipient-bound Fxiii notifications, separate from every trading DB."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import sqlite3
import time
import uuid

from . import notify_transport as transport

DB = "notifications.sqlite3"
JST = timezone(timedelta(hours=9))
SCOPES = {"research":"mail","forward":"mail","positions":"line"}
DELAYS = {"temporary":900,"failed":3600,"unknown":300,"blocked":300,"quota":3600,"wrong_bot":3600}


@contextmanager
def transaction(root):
    db = sqlite3.connect(root/DB,timeout=3)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def get(db,key,default=None):
    row = db.execute("SELECT payload FROM state WHERE name=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def put(db,key,value):
    db.execute("INSERT OR REPLACE INTO state VALUES(?,?)",(key,json.dumps(value,allow_nan=False)))


def configure(root, scopes, settings, now, research=None):
    if not set(scopes) <= SCOPES.keys():
        raise ValueError("scope")
    bindings = {}
    for scope in scopes:
        cfg = transport.target(settings,SCOPES[scope])
        if cfg is None:
            raise ValueError("invalid_target")
        bindings[scope] = cfg.binding
    root.mkdir(parents=True,exist_ok=True)
    with transaction(root) as db:
        db.execute("CREATE TABLE IF NOT EXISTS state(name TEXT PRIMARY KEY,payload TEXT)")
        db.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY, created REAL, scope TEXT, kind TEXT, ref TEXT,
            binding TEXT, body TEXT, status TEXT, batch TEXT, UNIQUE(scope,ref))""")
        db.execute("""CREATE TABLE IF NOT EXISTS batches(
            id TEXT PRIMARY KEY, channel TEXT, sent REAL, status TEXT, kind TEXT)""")
        db.execute("CREATE INDEX IF NOT EXISTS waiting ON events(status,scope,created)")
        db.execute("UPDATE events SET status='expired' WHERE status='pending'")
        put(db,"policy",dict(start=now,bindings=bindings,epoch=uuid.uuid4().hex,
                             research=str(research) if research else None))


def enqueue(db,policy,scope,kind,ref,body,now,cooldown=None):
    dest = policy["bindings"].get(scope)
    if not dest:
        return
    key = policy["epoch"]+":"+ref
    if cooldown:
        marker = "recent:"+scope+":"+cooldown
        if now-get(db,marker,-3600) < 3600:
            return
        put(db,marker,now)
    db.execute("""INSERT OR IGNORE INTO events(created,scope,kind,ref,binding,body,status)
                  VALUES(?,?,?,?,?,?,'pending')""",(now,scope,kind,key,dest,body))


def reserve(db, channel, now, cfg):
    policy = get(db,"policy")
    ttl = 86400 if channel == "mail" else 21600
    scopes = ("research","forward") if channel == "mail" else ("positions","positions")
    db.execute("""UPDATE events SET status='expired' WHERE status='pending'
                  AND scope IN (?,?) AND created<=?""", (*scopes,now-ttl))
    pending = db.execute("""SELECT * FROM events WHERE status='pending' AND scope IN (?,?)
                            ORDER BY id""",scopes).fetchall()
    if not pending:
        return
    if not cfg or any(r["binding"] != cfg.binding or
                      policy["bindings"].get(r["scope"]) != cfg.binding for r in pending):
        db.execute("UPDATE events SET status='blocked' WHERE status='pending' AND scope IN (?,?)",scopes)
        return
    last = db.execute("SELECT sent,status FROM batches WHERE channel=? ORDER BY rowid DESC LIMIT 1",
                      (channel,)).fetchone()
    if last and now-last["sent"] < DELAYS.get(last["status"],0):
        return
    for group in ("position","urgent","research","heartbeat","digest"):
        rows = [r for r in pending if r["kind"] == group]
        if rows:
            break
    if not rows:
        return
    kind = rows[0]["kind"]
    if kind == "digest":
        if now-rows[0]["created"] < 7200:
            return
    elif kind == "research":
        # Preserve order and one mail per milestone even when several arrive in one scan.
        rows = rows[:1]
    else:
        rows = rows[:10]
    if channel == "line":
        midnight = datetime.fromtimestamp(now,JST).replace(hour=0,minute=0,second=0,microsecond=0)
        def count(start):
            return db.execute("SELECT COUNT(*) FROM batches WHERE channel='line' AND sent>=?",
                              (start.timestamp(),)).fetchone()[0]
        if count(midnight) >= 5 or count(midnight.replace(day=1)) >= 150:
            return
    labels = dict(position="確認済み建玉変化",urgent="重要通知",digest="定期まとめ",
                  heartbeat="稼働連絡",research="相関研究の進捗")
    subject = "【Fxiii】"+labels[kind]
    details = [datetime.fromtimestamp(r["created"],JST).strftime("%m/%d %H:%M JST ")+r["body"]
               for r in rows[-10:]]
    body = subject+f"（{len(rows)}件）\n"+"\n".join(details)
    key = str(uuid.uuid4())
    # Reserve as unknown before I/O. Even a crash after SMTP acceptance cannot replay it.
    db.execute("INSERT INTO batches VALUES(?,?,?,'unknown',?)",(key,channel,now,kind))
    db.executemany("UPDATE events SET status='unknown',batch=? WHERE id=?",[(key,r["id"]) for r in rows])
    return key,subject,body


def dispatch(root, channel, settings, now=None, send=None):
    cfg = transport.target(settings,channel)
    now = time.time() if now is None else now
    with transaction(root) as db:
        job = reserve(db,channel,now,cfg)
    if not job:
        return
    key,subject,body = job
    try:
        state = (send or transport.deliver)(cfg,subject,body,key)
        if state not in {*DELAYS,"accepted"}:
            state = "unknown"
    except Exception:
        state = "unknown"
    with transaction(root) as db:
        db.execute("UPDATE batches SET status=? WHERE id=?",(state,key))
        db.execute("UPDATE events SET status=? WHERE batch=?",(state,key))
    return state


def status(root):
    if not (root/DB).is_file():
        return {"enabled":[]}
    db = sqlite3.connect((root/DB).resolve().as_uri()+"?mode=ro",uri=True,timeout=.3)
    try:
        db.row_factory = sqlite3.Row
        policy = get(db,"policy")
        counts = {s:n for s,n in db.execute("SELECT status,COUNT(*) FROM events GROUP BY status")}
        last = {}
        for channel in ("mail","line"):
            row = db.execute("SELECT status,kind,sent FROM batches WHERE channel=? ORDER BY rowid DESC LIMIT 1",
                             (channel,)).fetchone()
            last[channel] = dict(row) if row else None
        return dict(enabled=sorted(policy["bindings"]),worker_at=get(db,"worker_at"),
                    errors=get(db,"errors",[]),events=counts,last=last)
    finally:
        db.close()
