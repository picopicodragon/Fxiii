"""Opt-in local observer for the Fxiii forward and correlation ledgers."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import uuid

from . import notice_events as events, notification_queue as queue, notify_transport as transport


def home():
    return Path(os.environ.get("LOCALAPPDATA",str(Path.home()))) / "Fxiii"


def observe(root, now, worker, *, replace=False):
    errors = []
    with queue.transaction(root) as db:
        policy = queue.get(db,"policy")
        if not policy["bindings"]:
            return False
        if not replace and queue.get(db,"owner") != worker and 0 <= now-queue.get(db,"worker_at",-180) < 180:
            return False
        queue.put(db,"owner",worker)
        queue.put(db,"worker_at",now)
        for name,read in (("research",lambda:events.research(db,policy,now)),
                          ("forward",lambda:events.forward(db,policy,root,now))):
            if name not in policy["bindings"]:
                continue
            db.execute("SAVEPOINT scan")
            try:
                read()
            except Exception:
                db.execute("ROLLBACK TO scan")
                errors.append(name)
                bucket = int(now//3600)
                label = "研究進捗" if name == "research" else "フォワード"
                queue.enqueue(db,policy,name,"urgent",f"read:{name}:{bucket}",
                              label+"の状態取得に失敗",now,"read:"+name)
            finally:
                db.execute("RELEASE scan")
        queue.put(db,"errors",errors)
    return True


def watch(root, *, replace=False):
    worker = uuid.uuid4().hex
    while True:
        try:
            if not observe(root,time.time(),worker,replace=replace):
                return
            replace = False
            settings = transport.user_settings()
            queue.dispatch(root,"line",settings)
            # Drain a burst without waiting 15 seconds per mail. Stop on any uncertain result.
            for _ in range(12):
                if queue.dispatch(root,"mail",settings) != "accepted":
                    break
        except (OSError,sqlite3.Error,ValueError,KeyError):
            pass
        time.sleep(15)


def ensure(root):
    """Start the approved detached observer only for an existing enabled installation."""
    try:
        if os.name != "nt" or root.resolve() != home().resolve():
            return
        data = queue.status(root)
        if data["enabled"] and not 0 <= time.time()-(data["worker_at"] or 0) < 180:
            subprocess.Popen([sys.executable,"-B","-m","fxiii.notifications","watch"],
                             cwd=Path(__file__).resolve().parent.parent,
                             stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception:
        # Notification availability never governs market observation or research.
        return


def check(settings,scopes):
    result = {}
    if {"forward","research"}.intersection(scopes):
        cfg = transport.target(settings,"mail")
        result["mail"] = transport.smtp(cfg) if cfg else "unconfigured"
    if "positions" in scopes:
        cfg = transport.target(settings,"line")
        result["line"] = transport.line_ready(cfg) if cfg else "unconfigured"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd",required=True)
    commands.add_parser("watch").add_argument("--replace",action="store_true")
    for command in ("status","disable"):
        commands.add_parser(command)
    p = commands.add_parser("enable")
    p.add_argument("--forward",action="store_true")
    p.add_argument("--positions",action="store_true")
    p.add_argument("--research",type=Path)
    args = parser.parse_args()
    root = home()
    if args.cmd == "watch":
        if not (root/queue.DB).is_file():
            parser.error("enable required")
        return watch(root,replace=args.replace)
    if args.cmd == "enable":
        scopes = [s for s in queue.SCOPES if getattr(args,s)]
        if not scopes:
            parser.error("scope required")
        if args.research and not (args.research/"correlation-cycles.sqlite3").is_file():
            parser.error("research ledger missing")
        settings = transport.user_settings()
        result = check(settings,scopes)
        print(json.dumps(result))
        if any(value != "ready" for value in result.values()):
            raise SystemExit(1)
        queue.configure(root,scopes,settings,time.time(),args.research.resolve() if args.research else None)
    if args.cmd == "disable":
        queue.configure(root,[],{},time.time())
    print(json.dumps(queue.status(root)))


if __name__ == "__main__":
    main()
