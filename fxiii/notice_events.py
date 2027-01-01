"""Read committed research and observation metadata. Never send free text from a journal."""
from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import sqlite3

from .contracts import pair
from .notification_queue import DB, enqueue, get, put, transaction
from .notify_transport import fingerprint


@contextmanager
def readonly(path):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=.25)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN")
        yield db
    finally:
        db.close()


def research(db,policy,now):
    key = policy["epoch"]+":research"
    cursor = get(db,key,0)
    with readonly(Path(policy["research"])/"correlation-cycles.sqlite3") as src:
        journal = src.execute("""SELECT rowid,at,number,action,detail FROM journal WHERE rowid>?
                                 ORDER BY rowid LIMIT 500""",(cursor,)).fetchall()
        for event in journal:
            cursor = event["rowid"]
            at = datetime.fromisoformat(event["at"]).timestamp()
            if at < max(policy["start"],now-86400) or at > now:
                continue
            n = event["number"]
            if type(n) is not int or not 1 <= n <= 96:
                continue
            action = event["action"]
            title = {"running":"計算開始","paused":"中断","review":"計算完了・考察待ち",
                     "done":"考察完了","aborted":"中止"}.get(action)
            if not title:
                continue
            prior = src.execute("""SELECT MIN(at) FROM journal WHERE number=? AND action='running'
                                   AND rowid<?""",(n,cursor)).fetchone()[0]
            if action == "paused" and event["detail"] not in ("","limit"):
                title = "計算エラーにより中断"
            if action == "running" and prior:
                title = "再開"
            prefix = f"第{n}/96回・第{(n-1)//6+1}サイクル"
            if action == "review":
                title = "100% "+title
            if prior:
                elapsed = max(0,int(at-datetime.fromisoformat(prior).timestamp()))
                title += f"（開始から{elapsed//60}分{elapsed%60:02d}秒・中断含む）"
            enqueue(db,policy,"research","research",f"journal:{cursor}",prefix+" "+title,at)
        put(db,key,cursor)
        row = src.execute("""SELECT number,frozen FROM rounds WHERE state='running'
                             ORDER BY number DESC LIMIT 1""").fetchone()
        if not row:
            return
        n = int(row["number"])
        started = src.execute("""SELECT MIN(at) FROM journal WHERE number=? AND action='running'""",
                              (n,)).fetchone()[0]
        if not started or datetime.fromisoformat(started).timestamp() < policy["start"]:
            return
        tests = json.loads(row["frozen"])["plan"]["hypotheses"]
        total = sum(len(h["design"]["pairs"]) for h in tests)
        done = src.execute("SELECT COUNT(*) FROM pieces WHERE number=?",(n,)).fetchone()[0]
        if not 0 < done < total:
            return
        step = done*4//total
        if step:
            label = f"第{n}/96回 {done*100//total}%（仮説×ペア {done}/{total}件完了）"
            enqueue(db,policy,"research","research",f"progress:{n}:{step}",label,now)


def forward(db,policy,root,now):
    epoch = policy["epoch"]
    def notice(kind,ref,text,cooldown=None):
        enqueue(db,policy,"forward",kind,ref,text,now,cooldown)

    path = root/"forward-status.local.json"
    status = json.loads(path.read_bytes()) if path.exists() else {}
    at = status.get("at",0)
    fresh = type(at) in (int,float) and 0 <= now-at <= 600
    state = "状態更新停止" if not fresh else (
        "観測異常" if status.get("error") or status.get("failures") else
        "AI応答異常" if status.get("ai_failure") else
        "市場データ不足" if (status.get("feed") or {}).get("expected_session") == "open"
        and status.get("quotes_recorded") == 0 else "状態更新あり")
    old = get(db,epoch+":health")
    if old != state:
        if old or state != "状態更新あり":
            label = "観測復旧" if state == "状態更新あり" else state
            notice("urgent","health:"+str(now),label,"health:"+label)
        put(db,epoch+":health",state)
    slot = max(0,int(now-policy["start"])//3600)
    if get(db,epoch+":hour") != slot:
        notice("heartbeat",f"hour:{slot}",("監視開始" if slot == 0 else "定時確認")+"・"+state)
        put(db,epoch+":hour",slot)
    with readonly(root/"journal.sqlite3") as src:
        cursor = get(db,epoch+":decision")
        if cursor is None:
            cursor = src.execute("SELECT COALESCE(MAX(id),0) FROM decisions WHERE at<?",
                                 (policy["start"],)).fetchone()[0]
        rows = src.execute("SELECT id,at,layer,payload FROM decisions WHERE id>? ORDER BY id LIMIT 500",
                           (cursor,))
        for row in rows:
            cursor = row["id"]
            if row["layer"] not in ("SAFETY","L1_MACRO","L2") or not max(policy["start"],now-86400) <= row["at"] <= now:
                continue
            data = json.loads(row["payload"])
            ref = "decision:"+str(cursor)
            if row["layer"] == "SAFETY":
                notice("urgent",ref,"安全停止を記録","safety")
            elif row["layer"] == "L1_MACRO":
                if data.get("reason") == "event" and data.get("id"):
                    notice("urgent",ref,"重要イベントにより第1階層を再評価")
                elif data.get("id"):
                    notice("digest",ref,"第1階層の定期分析を更新","macro")
                else:
                    notice("urgent",ref,"第1階層の分析異常","macro_failure")
            elif pair(data.get("symbol")) and "decided_at" in data:
                name = epoch+":selection:"+data["symbol"]
                choice = fingerprint(str(data.get("strategy_id")),str(data.get("side")))
                if get(db,name) != choice:
                    notice("digest",ref,"第2階層の研究判断を更新（非発注）",name+choice)
                    put(db,name,choice)
        put(db,epoch+":decision",cursor)


def verified_positions(root, *, demo, server, currency, account_ref, magic, symbol,
                       complete, observed, positions, closed, now):
    """Adapter for a future verified demo feed. Never infer fills from model choices."""
    if not (demo is True and complete is True and server == "RakutenSecurities-Demo"
            and currency == "JPY" and pair(symbol) and type(magic) is int and magic > 0
            and isinstance(account_ref,str) and account_ref and 0 <= now-observed <= 60
            and (root/DB).is_file()):
        return False
    current,history = {},set()
    for rows,sink in ((positions,current),(closed,history)):
        for r in rows:
            ticket = r.get("ticket")
            if (type(ticket) is not int or ticket <= 0 or ticket in current or ticket in history
                    or r.get("symbol") != symbol or r.get("magic") != magic):
                return False
            if sink is history:
                if r.get("confirmed") is not True:
                    return False
                history.add(ticket)
            else:
                values = [r.get(k) for k in ("lots","sl","tp")]
                if (r.get("side") not in ("BUY","SELL") or
                        not all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in values)
                        or not values[0]):
                    return False
                current[ticket] = fingerprint(r["side"],*map(str,values))
    with transaction(root) as db:
        policy = get(db,"policy")
        if "positions" not in policy["bindings"] or observed < policy["start"]:
            return False
        key = policy["epoch"]+":holdings:"+fingerprint(account_ref,str(magic),symbol)
        old = get(db,key)
        if old and old["at"] >= observed:
            return False
        previous = {int(k):v for k,v in old["positions"].items()} if old else {}
        for ticket in previous.keys()-current.keys()-history:
            current[ticket] = previous[ticket]
        put(db,key,dict(at=observed,positions=current))
        if old is None or previous == current:
            return False
        additions = len(current.keys()-previous.keys())
        exits = len(previous.keys()-current.keys())
        updates = sum(current[t] != previous[t] for t in current.keys() & previous.keys())
        text = f"確認済みデモ建玉 {symbol} 新規{additions}・変更{updates}・決済{exits}"
        ref = key+":"+str(observed)
        enqueue(db,policy,"positions","position",ref,text,now)
        enqueue(db,policy,"forward","position",ref,text,now)
        return True
