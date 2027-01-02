"""Only fixed, free HTTPS services. A single cross-process lock protects each provider."""
from contextlib import contextmanager, ExitStack, closing
from datetime import datetime, timezone
import hashlib
import http.client
import math
import os
import re
import shutil
import sqlite3
import time
from urllib import request, error
from zipfile import BadZipFile

from ... import history as h, dukascopy as du
from .bars import FIRST

GAP = dict(histdata=3, forexite=2, dukascopy=6)
SCHEMA = """
CREATE TABLE IF NOT EXISTS cache(source, item, path, digest, state, updated, PRIMARY KEY(source,item));
CREATE TABLE IF NOT EXISTS gate(source PRIMARY KEY, due, failures, state, item);
CREATE TABLE IF NOT EXISTS products(run,symbol,month,signature,path,stats,PRIMARY KEY(run,symbol,month));
"""


class Hold(Exception):
    """The caller can resume from the durable journal."""


@contextmanager
def lock(path):
    with path.open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Hold("collector active") from exc
        yield


def rows(path, sql):
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            yield from db.execute(sql)


def legacy(root, source):
    """Use pinned original archives, never ingest a local derived price as a provider quote."""
    if source == "histdata":
        for path in [root/"history.sqlite3", root/"tick-stage.sqlite3", *root.glob("*/work.sqlite3")]:
            sql = ("select symbol,kind,period,digest,result from jobs where digest is not null"
                   if path.name == "work.sqlite3" else
                   "select symbol,kind,period,digest,state from archive where digest is not null")
            for s, kind, p, sha, state in rows(path, sql):
                if re.fullmatch("[a-f0-9]{64}", sha or ""):
                    yield f"{s}/{kind}/{p}", root/(sha+".zip"), sha, state == "checked"
    elif source == "forexite":
        for path in root.glob("*/forexite.sqlite3"):
            for day, sha in rows(path, "select day,sha from files where state in ('ok','no_fx')"):
                name = datetime.fromisoformat(day).strftime("%d%m%y.zip")
                yield day, path.parent/"forexite"/name, sha, True
    else:
        for path in root.glob("*/duka.sqlite3"):
            for s,t,sha in rows(path, "select s,t,digest from hours where state='ok'"):
                name = du.location(s,t,first=FIRST).split("/datafeed/")[1].replace("/", "-")
                yield f"{s}/{t}", path.parent/"duka"/s/name, sha, True


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(source, item, wait):
    if source == "histdata":
        return h.fetch_archive(*item.split("/"))
    if source == "forexite":
        url = datetime.fromisoformat(item).strftime(
            "https://www.forexite.com/free_forex_quotes/%Y/%m/%d%m%y.zip")
        alternate = None
    elif source == "dukascopy":
        s, stamp = item.split("/")
        path = du.location(s, int(stamp), first=FIRST)
        url = "https://www.dukascopy.com" + path
        alternate = "https://datafeed.dukascopy.com" + path
    else:
        raise ValueError("provider")
    opener = request.build_opener(NoRedirect())
    for hop in range(2):
        try:
            with opener.open(url, timeout=40) as response:
                if response.status != 200:
                    raise ValueError("status")
                raw = response.read(du.LIMIT + 1)
            if len(raw) > du.LIMIT:
                raise ValueError("size")
            return raw
        except error.HTTPError as e:
            if e.code not in (301,302,303,307,308):
                raise
            with closing(e):
                if hop or not alternate or e.headers.get("Location") not in (
                        alternate, alternate.replace("https:", "http:")):
                    raise Hold("unexpected redirect")
                delay = h.retry_after(e.headers.get("Retry-After"), time.time())
            wait(max(6, delay))
            url = alternate


def backoff(state, errors, server=0):
    if state == "http_429":
        delay = min(21600, 1800 * 2**min(4, errors-1))
    else:
        delay = min(1800, 60 * 2**min(5, errors-1))
    return max(delay, math.ceil(server))


def describe_gate(gate):
    if not gate:
        return None
    state, due, errors = gate
    return dict(state=state, errors=errors,
                earliest_utc=datetime.fromtimestamp(due, timezone.utc).isoformat(timespec="seconds")
                if due < 253402300799 else None)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Store:
    def __init__(self, root, db, source, online=False, wait=False, refresh=False):
        self.root, self.db, self.source = root, db, source
        self.home = root/"free-history"
        self.online, self.wait, self.refresh = online, wait, refresh
        self.known, self.seen = {}, {}
        self.pause = self.home/(source+".pause")
        self.unavailable = 0
        for item, path, key, checked in legacy(root, source):
            if checked or item not in self.known:
                self.known[item] = (path, key)

    @contextmanager
    def exclusive(self):
        with ExitStack() as locks:
            locks.enter_context(lock(self.home/(self.source+".lock")))
            if self.online and self.source == "dukascopy":
                for path in self.root.glob("*/duka-free.lock"):
                    locks.enter_context(lock(path))
                    for due, in rows(path.parent/"duka.sqlite3", "select due from pacing"):
                        if due > self.gate()[0]:
                            self.set_gate(due, 0, "legacy", "")
            yield self

    def gate(self):
        return self.db.execute("select due,failures,state,item from gate where source=?",
                               (self.source,)).fetchone() or (0, 0, "", "")

    def set_gate(self, due, errors, state, item):
        with self.db:
            self.db.execute("insert or replace into gate values(?,?,?,?,?)",
                            (self.source,due,errors,state,item))

    def check(self):
        if self.pause.exists():
            raise Hold("paused")
        if shutil.disk_usage(self.home).free < 4*1024**3:
            raise Hold("low disk")

    def await_gate(self):
        due, errors, state, item = self.gate()
        if errors >= 6 or state in ("http_401", "http_403", "denied"):
            raise Hold("access suspended")
        while True:
            self.check()
            left = due-time.time()
            if left <= 0:
                return
            if not self.wait and left > GAP[self.source] + 1:
                raise Hold("deferred")
            time.sleep(min(5, left))

    def record(self, item, state, path=None, key=None):
        name = str(path.relative_to(self.root)) if path else None
        with self.db:
            self.db.execute("insert or replace into cache values(?,?,?,?,?,?)",
                            (self.source,item,name,key,state,time.time()))

    def acquire(self, item):
        def redirect(delay):
            self.set_gate(time.time()+delay, self.gate()[1], "redirect", item)
            self.await_gate()
        while True:
            self.await_gate()
            _, errors, _, _ = self.gate()
            server = 0
            try:
                raw = download(self.source, item, redirect)
                state = "saved" if raw else "empty"
                if self.source != "dukascopy" and not raw.startswith(b"PK"):
                    raise BadZipFile()
            except error.HTTPError as exc:
                with closing(exc):
                    state = f"http_{exc.code}"
                    server = h.retry_after(exc.headers.get("Retry-After"), time.time())
            except LookupError:
                state = "unlisted"
            except (error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
                state = "transport"
            except (ValueError, BadZipFile):
                state = "invalid"
            except Hold as exc:
                if str(exc) != "unexpected redirect":
                    raise
                self.set_gate(time.time()+1800, errors+1, "denied", item)
                raise
            now = time.time()
            if state in ("saved", "empty", "unlisted", "http_404"):
                self.set_gate(now+max(GAP[self.source], server), 0, state, item)
                if state == "saved":
                    key = h.digest(raw)
                    target = self.home/"raw"/key
                    target.parent.mkdir(exist_ok=True)
                    if not target.exists():
                        part = target.with_suffix("."+self.source+".part")
                        part.write_bytes(raw)
                        os.replace(part, target)
                    if digest(target) != key:
                        raise Hold("raw digest mismatch")
                    self.record(item, state, target, key)
                    return target, key
                self.record(item, state)
                return None
            errors += 1
            self.set_gate(now+backoff(state, errors, server), errors, state, item)
            self.record(item, state)
            if state == "invalid":
                return None
            if state.startswith("http_4") and state not in ("http_429","http_408"):
                raise Hold(state)

    def get(self, item):
        if item in self.seen:
            return self.seen[item]
        self.check()
        row = self.db.execute("select path,digest,state from cache where source=? and item=?",
                              (self.source,item)).fetchone()
        loc = self.known.get(item)
        if row and row[0]:
            loc = self.root/row[0], row[1]
        result = None
        if loc and loc[0].is_file():
            path,key = loc
            if not path.resolve().is_relative_to(self.root.resolve()) or digest(path) != key:
                raise Hold("raw digest mismatch")
            result = path,key
        elif self.online and (self.refresh or not row or row[2] not in ("unlisted","http_404","empty")):
            result = self.acquire(item)
        if not result:
            self.unavailable += 1
        self.seen[item] = result
        return result
