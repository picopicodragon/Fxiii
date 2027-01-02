"""Fx_II e1fd145 news, calendar and operator-approved releases. Local archive only."""
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html import unescape
from http.client import HTTPSConnection
import json
import re
import sqlite3
import time
import unicodedata
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

from .contracts import finite, require
from . import central_bank
from .derived.universe import CURRENCIES
from .journal import canonical
from .market_feed import expected_session, us_dst_bounds

FEEDS = {
    **central_bank.PAGES,
    "ECB": ("EUR", "https://www.ecb.europa.eu/rss/press.html"),
    "Fed": ("USD", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    "BOJ": ("JPY", "https://www.boj.or.jp/en/rss/whatsnew.xml"),
    "RBA": ("AUD", "https://www.rba.gov.au/rss/rss-cb-media-releases.xml"),
    "BLS": ("USD", "https://www.bls.gov/feed/bls_latest.rss"),
    "Banxico": ("MXN", "https://www.banxico.org.mx/rsscb/rss?BMXC_canal=tasObj&BMXC_idioma=en"),
    "ABS": ("AUD", "https://www.abs.gov.au/websitedbs/d3310114.nsf/Home/rss/$file/abs_rss.xml"),
    "calendar": ("USD", "https://www.bls.gov/schedule/news_release/bls.ics"),
}
for name, query in {
    "yen": "USDJPY OR Japanese yen", "peso": "Banxico OR Mexican peso",
    "australia": "RBA OR Australian dollar OR China economy",
    "europe": "ECB OR Bank of England OR Swiss National Bank",
    "pacific": "Bank of Canada OR RBNZ",
}.items():
    FEEDS["news_"+name] = ("", "https://news.google.com/rss/search?q=" +
                           query.replace(" ", "%20") + "&hl=en-US&gl=US&ceid=US%3Aen")

TERMS = dict(USD="fed|fomc|dollar index|federal reserve|usdjpy|treasury yields|payrolls",
             JPY="boj|japan|japanese|yen|usdjpy|bank of japan", AUD="rba|australia[n]?|china|chinese",
             MXN="mexico|mexican|banxico|peso", EUR="ecb|euro|eurozone", GBP="boe|sterling|pound|bank of england",
             CAD="boc|canadian|bank of canada", CHF="snb|swiss|franc", NZD="rbnz|new zealand|kiwi")
EVENTS = {"intervention": "intervention|為替介入", "policy": "policy|rate cut|rate hike|fomc|金利|利上げ|利下げ",
          "macro": "jobs|inflation|payroll|gdp|cpi|pce|unemployment|雇用統計|物価",
          "shock": "surge|plunge|crash|emergency|shock|急騰|急落",
          "geopolitics": "war\\b|sanctions|ceasefire|missile|戦争|停戦|制裁"}
MAX_BYTES = 1_500_000


def approved(root, key):
    try:
        config = json.loads((root/"layer1-consent.local.json").read_text(encoding="utf-8-sig"))
        return isinstance(config, dict) and config.get("scope") == "fxiii-public-macro-v1" and config.get(key) is True
    except (ValueError, OSError):
        return False


class FeedHTTPError(Exception):
    def __init__(self, status):
        self.status = status


def decode(body):
    require(0<len(body)<=MAX_BYTES, "feed_size")
    # Banxico publishes RDF/XML in Latin-1. Do not trust arbitrary codec names.
    if re.match(br"""(?i)^<\?xml\s+[^>]*encoding\s*=\s*['"]iso-8859-1['"]""",body[:200]):
        return body.decode("iso-8859-1")
    return body.decode("utf-8-sig")


def fetch(name):
    url = urlsplit(FEEDS[name][1])
    conn = HTTPSConnection(url.hostname, timeout=8)
    try:
        conn.request("GET", url.path + ("?"+url.query if url.query else ""),
                     headers={"User-Agent": "Fxiii/0.5.21 public-feed-reader"})
        response = conn.getresponse()
        if response.status!=200:
            raise FeedHTTPError(response.status)
        return decode(response.read(MAX_BYTES+1))
    finally:
        conn.close()


def stamp(value):
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        dt = parsedate_to_datetime(value)
    require(dt.tzinfo is not None, "timezone_required")
    return dt.timestamp()


def clean(value):
    return " ".join(re.sub(r"<[^>]*>", " ", unescape(value)).split())[:380]


def articles(name, text, now):
    require(len(text) <= MAX_BYTES and not re.search(r"<!DOCTYPE|<!ENTITY", text, re.I), "unsafe_feed")
    official = FEEDS[name][0]
    root = ET.fromstring(text)
    require(root.tag.split("}")[-1] in ("rss","RDF","feed"), "feed_format")
    for item in root.iter():
        if item.tag.split("}")[-1] not in ("item", "entry"):
            continue
        fields = {x.tag.split("}")[-1].lower(): clean("".join(x.itertext())) for x in item}
        title = fields.get("title", "")
        summary = fields.get("description") or fields.get("summary") or fields.get("content", "")
        try:
            at = stamp(next(fields[k] for k in ("published","pubdate","date","updated") if fields.get(k)))
        except (StopIteration, ValueError, OverflowError, TypeError, OSError):
            continue
        if not title or not 0 <= now-at <= 72*3600:
            continue
        story = title+" "+summary
        currencies = [c for c in CURRENCIES if c == official or
                      re.search(r"\b(?:"+c+"|"+TERMS[c]+r")\b", story, re.I)]
        events = [k for k,v in EVENTS.items() if re.search(v, story, re.I)]
        if not official:
            title = re.sub(r"\s+[-–—]\s+[^-–—]+$", "", title)
        key = re.sub(r"\W+", "", unicodedata.normalize("NFKC", title).casefold())
        if key:
            yield dict(source=name, title=title, summary=summary, official=bool(official),
                       currencies=currencies, events=events, published=at, observed=now,
                       key=sha256(key.encode()).hexdigest())


def calendar(text, now):
    require("BEGIN:VCALENDAR" in text and "END:VCALENDAR" in text, "calendar_format")
    for part in re.sub(r"\r?\n[ \t]", "", text).split("BEGIN:VEVENT")[1:]:
        fields = dict(line.split(":",1) for line in part.split("END:VEVENT")[0].splitlines() if ":" in line)
        if fields.get("STATUS") == "CANCELLED" or any(k.startswith(("RRULE","RECURRENCE-ID")) for k in fields):
            continue
        for k,v in fields.items():
            if not k.startswith("DTSTART") or not fields.get("SUMMARY"):
                continue
            try:
                dt = datetime.strptime(v.removesuffix("Z"), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
                at = dt.timestamp()
                if not v.endswith("Z"):
                    if k not in ("DTSTART;TZID=America/New_York", "DTSTART;TZID=US/Eastern"):
                        continue
                    start,end = us_dst_bounds(dt.year)
                    if start-5*3600 <= at < start-4*3600 or end-5*3600 <= at < end-4*3600:
                        continue
                    at += (4 if start-4*3600 <= at < end-5*3600 else 5)*3600
            except (ValueError, OverflowError):
                continue
            if now < at <= now+7*86400:
                yield dict(scheduled=at, title=clean(fields["SUMMARY"])[:160], observed=now, source="BLS")


def release(row, now):
    keys = {"currency","indicator","release_utc","consensus","actual","previous","unit","source","permission_confirmed"}
    require(isinstance(row,dict) and set(row)==keys and row["permission_confirmed"] is True, "macro_permission")
    require(row["currency"] in (*CURRENCIES,"CNY") and all(isinstance(row[k],str) and
            0<len(row[k].strip())<=120 for k in ("indicator","source","unit","release_utc")), "macro_identity")
    at = stamp(row["release_utc"])
    require(0<=now-at<=86400, "macro_time")
    for k in ("actual","consensus","previous"):
        v = row[k]
        if k!="actual" and v is None:
            continue
        require(finite(v) and abs(v)<=1e12, "macro_number")
    return dict(row, published=at, observed=now, verified=False,
                surprise=None if row["consensus"] is None else row["actual"]-row["consensus"])


class Archive:
    def __init__(self, root):
        self.root = root
        self.path = root/"public-macro.sqlite3"
        with closing(self.connect()) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY,kind TEXT,at REAL,seen REAL,data TEXT);
            CREATE INDEX IF NOT EXISTS recent ON items(kind,at);
            CREATE TABLE IF NOT EXISTS polls(source TEXT PRIMARY KEY,at REAL,success REAL,errors INTEGER);
            CREATE TABLE IF NOT EXISTS health(source TEXT PRIMARY KEY,at REAL,state TEXT,accepted INTEGER);
            CREATE TABLE IF NOT EXISTS forecasts(at REAL PRIMARY KEY,slot INTEGER,reason TEXT,data TEXT);
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def save(self, kind, rows, source, now):
        with closing(self.connect()) as db, db:
            for row in rows:
                at = row.get("published",row.get("scheduled"))
                identity = ([row["currency"], row["indicator"], at] if kind=="release" else
                            [source, {k:v for k,v in row.items() if k!="observed" or kind=="calendar"}])
                ident = sha256(canonical(identity).encode()).hexdigest()
                inserted = db.execute("INSERT OR IGNORE INTO items VALUES(?,?,?,?,?)",
                                      (ident,kind,at,now,canonical(row))).rowcount
                if not inserted and kind=="release":
                    old = json.loads(db.execute("SELECT data FROM items WHERE id=?", (ident,)).fetchone()[0])
                    require(dict(old,observed=now)==row, "release_conflict")
            db.execute("INSERT OR REPLACE INTO polls VALUES(?,?,?,0)", (source,now,now))
            db.execute("INSERT OR REPLACE INTO health VALUES(?,?,?,?)",
                       (source,now,"ok" if rows else "no_current_items",len(rows)))

    def health(self):
        with closing(self.connect()) as db:
            return {s:dict(at=at,state=status,accepted=count) for s,at,status,count in
                    db.execute("SELECT source,at,state,accepted FROM health")}

    def poll(self, source, clock=time.time, download=fetch):
        now = clock()
        with closing(self.connect()) as db:
            last,ok,errors = db.execute("SELECT at,success,errors FROM polls WHERE source=?",
                                        (source,)).fetchone() or (0,None,0)
            state = db.execute("SELECT state FROM health WHERE source=?", (source,)).fetchone()
        seconds = 21600 if source in ("calendar", *central_bank.PAGES) else 300 if expected_session(now) in ("open","preopen") else 1800
        if state and state[0] in ("http_401","http_403","http_404","http_429"):
            seconds = 21600
        if now-last < min(21600,seconds*2**min(errors,4)):
            return
        try:
            if source=="local":
                path = self.root/"macro-releases.local.json"
                if not path.is_file():
                    return
                require(path.stat().st_size <= MAX_BYTES, "local_size")
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                now = clock()
                require(isinstance(data,list) and len(data)<=200, "macro_list")
                rows = []
                for row in data:
                    try:
                        rows.append(release(row,now))
                    except (TypeError, ValueError, OverflowError, OSError):
                        continue
                require(rows or not data, "invalid_releases")
                self.save("release",rows,source,now)
            else:
                text = download(source)
                now = clock()
                if source in central_bank.PAGES:
                    self.save("calendar",list(central_bank.events(source,text,now)),source,now)
                elif source=="calendar":
                    self.save("calendar",list(calendar(text,now)),source,now)
                else:
                    self.save("news",list(articles(source,text,now)),source,now)
        except Exception as exc:
            status = "http_"+str(exc.status) if isinstance(exc,FeedHTTPError) else type(exc).__name__
            with closing(self.connect()) as db, db:
                db.execute("INSERT OR REPLACE INTO health VALUES(?,?,?,0)", (source,clock(),status))
                db.execute("INSERT OR REPLACE INTO polls VALUES(?,?,?,?)", (source,clock(),ok,errors+1))

    def snapshot(self, now):
        with closing(self.connect()) as db:
            def rows(kind, start, end):
                return [json.loads(r[0]) for r in db.execute(
                    "SELECT data FROM items WHERE kind=? AND at BETWEEN ? AND ? AND seen<=? ORDER BY at DESC,seen DESC,id LIMIT 800",
                    (kind,start,end,now))]
            status = {name:dict(at=at, success=ok, errors=n) for name,at,ok,n in db.execute(
                "SELECT * FROM polls WHERE at<=?", (now,))}
            news = rows("news",now-72*3600,now)
            releases = rows("release",now-72*3600,now)[:8]
            events = None
            for source in ("calendar", *central_bank.PAGES):
                seen = status.get(source,{}).get("success")
                if seen is None or not 0 <= now-seen <= 86400:
                    continue
                if events is None:
                    events = []
                name = "BLS" if source=="calendar" else source
                rows_at = db.execute(
                    "SELECT data FROM items WHERE kind='calendar' AND seen=? AND at>? AND at<=? ORDER BY at",
                    (seen,now,now+86400))
                events.extend([v for v in map(lambda r: json.loads(r[0]),rows_at)
                               if v["source"]==name][:5])
            if events:
                events.sort(key=lambda v:v["scheduled"])
        unique = {}
        for row in sorted(news, key=lambda x:not x["official"]):
            unique.setdefault(row["key"],row)
        return dict(news=list(unique.values()), releases=releases, calendar=events, status=status)


def worker(runtime, stop):
    while not stop.is_set():
        try:
            for name in ("local",*FEEDS):
                if stop.is_set() or runtime.journal.emergency() or (runtime.root/"forward.stop").exists():
                    break
                if name=="local" or approved(runtime.root,"fetch_public_feeds"):
                    runtime.macro.poll(name)
        except (OSError, sqlite3.Error):
            runtime.macro_health = "archive_error"
        stop.wait(30)
