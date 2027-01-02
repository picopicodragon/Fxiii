"""Isolated HistData and Rakuten MT4 historical store. No order or forward inputs."""
from contextlib import closing
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
import calendar
import heapq
import html
import http.cookiejar
import http.client
import io
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import time
from urllib import request, parse, error
import zipfile
import zlib

from .currency import DIRECT
from .market_feed import us_dst_bounds
from .mesh import core

ROOT=Path(os.environ.get("LOCALAPPDATA",str(Path.home())))/"Fxiii"/"history"
PAIRS=tuple(s for s in DIRECT if "MXN" not in s or s=="USDMXN")
HOST="https://www.histdata.com"
HST=struct.Struct("<qddddqiq")
MAX=180*1024**2
SCHEMA="""
CREATE TABLE IF NOT EXISTS archive(symbol TEXT,kind TEXT,period TEXT,state TEXT,
 digest TEXT,n INTEGER,first INTEGER,last INTEGER,gaps INTEGER,max_gap INTEGER,
 retry REAL, PRIMARY KEY(symbol,kind,period));
CREATE TABLE IF NOT EXISTS broker(symbol TEXT,minutes INTEGER,t INTEGER,
 o REAL,h REAL,l REAL,c REAL,v INTEGER,conflict INTEGER DEFAULT 0,
 PRIMARY KEY(symbol,minutes,t));
CREATE TABLE IF NOT EXISTS snapshots(digest TEXT PRIMARY KEY,symbol TEXT,minutes INTEGER,
 seen REAL,n INTEGER);
CREATE TABLE IF NOT EXISTS quality(digest TEXT PRIMARY KEY,reversed INTEGER,duplicate INTEGER,subsecond INTEGER);
CREATE TABLE IF NOT EXISTS health(name TEXT PRIMARY KEY,state TEXT,updated REAL,retry REAL);
CREATE TABLE IF NOT EXISTS comparison(symbol TEXT,period TEXT,n INTEGER,mean_abs_bp REAL,
 activity_corr REAL,digest TEXT,PRIMARY KEY(symbol,period));
"""


def digest(b):
    return sha256(b).hexdigest()


def keep(root,b,ext):
    key=digest(b)
    path=root/(key+ext)
    if not path.exists():
        part=path.with_suffix(ext+".part")
        part.write_bytes(b)
        part.replace(path)
    return key


def valid_bar(o,h,l,c,v):
    return all(map(math.isfinite,(o,h,l,c,v))) and 0<l<=min(o,c)<=max(o,c)<=h and v>=0


def import_hst(db,root,path,symbol,minutes,now):
    if symbol not in DIRECT or minutes not in (1,5,15,30,60,240,1440,10080) or path.is_symlink():
        raise ValueError("scope")
    if path.stat().st_size>128*1024**2:
        raise ValueError("large")
    with path.open("rb") as f:
        head=f.read(148)
        if (len(head)!=148 or struct.unpack_from("<I",head)[0]!=401 or
                head[68:80].split(b"\0")[0]!=symbol.encode() or struct.unpack_from("<I",head,80)[0]!=minutes):
            raise ValueError("header")
        body=f.read()
        if len(body)%60 or len(body)<120:
            raise ValueError("incomplete")
        body=body[:-60]
        f.seek(148)
        if f.read(len(body))!=body:
            raise ValueError("moving")
    key=digest(body)
    if db.execute("SELECT 1 FROM snapshots WHERE digest=?",(key,)).fetchone():
        return
    rows=[]
    last=0
    for t,o,h,l,c,v,spread,real in HST.iter_unpack(body):
        if t<=last or not valid_bar(o,h,l,c,v):
            raise ValueError("bar")
        last=t
        if t+60*minutes<=now+7200:
            rows.append((symbol,minutes,t,o,h,l,c,v))
    if not rows:
        raise ValueError("empty")
    keep(root,body,".hst-body")
    with db:
        db.executemany("""INSERT INTO broker VALUES(?,?,?,?,?,?,?,?,0)
           ON CONFLICT(symbol,minutes,t) DO UPDATE SET conflict=1
           WHERE (o,h,l,c,v)!=(excluded.o,excluded.h,excluded.l,excluded.c,excluded.v)""",rows)
        db.execute("INSERT INTO snapshots VALUES(?,?,?,?,?)",(key,symbol,minutes,now,len(rows)))


def snapshot(db,root,now):
    folders=list((Path(os.environ["APPDATA"])/"MetaQuotes"/"Terminal").glob("*/history/RakutenSecurities-Demo"))
    if len(folders)!=1:
        return "ambiguous_or_absent"
    failed=0
    for path in folders[0].glob("*.hst"):
        s,tf=path.stem[:6],path.stem[6:]
        if s in DIRECT and tf in ("1","5","15","30","60","240","1440","10080"):
            try:
                import_hst(db,root,path,s,int(tf),now)
            except (OSError,ValueError):
                failed+=1
    return "errors="+str(failed)


class SameHost(request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if not newurl.startswith(HOST+"/"):
            raise ValueError("redirect")
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def fetch(symbol,kind,period):
    warmup=kind=="M1" and period=="2009"
    if symbol not in PAIRS or kind not in ("T","M1") or not (warmup or re.fullmatch(r"20[12]\d(0[1-9]|1[0-2])?",period)):
        raise ValueError("scope")
    return fetch_archive(symbol,kind,period)


def fetch_archive(symbol,kind,period):
    """Explicit free-history import, including the pre-2010 training interval."""
    if symbol not in PAIRS or kind not in ("T","M1") or not re.fullmatch(r"20\d\d(0[1-9]|1[0-2])?",period):
        raise ValueError("scope")
    mode="tick-data-quotes" if kind=="T" else "1-minute-bar-quotes"
    date=period[:4]+("/"+str(int(period[4:])) if len(period)==6 else "")
    url=f"{HOST}/download-free-forex-historical-data/?/ascii/{mode}/{symbol.lower()}/{date}"
    op=request.build_opener(SameHost(),request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    with op.open(url,timeout=45) as page:
        content=page.read(1000000).decode(errors="replace")
    form=next((x for x in re.findall("<form.*?</form>",content,re.S) if 'action="/get.php"' in x),"")
    if f"ASCII_{symbol}_{kind}_{period}.zip" not in content or not form:
        raise LookupError("unlisted")
    fields={}
    for tag in re.findall("<input[^>]+>",form):
        a=dict(re.findall(r'(\w+)="([^"]*)"',tag))
        if "name" in a:
            fields[a["name"]]=html.unescape(a.get("value",""))
    req=request.Request(HOST+"/get.php",parse.urlencode(fields).encode(),headers={"Referer":url})
    with op.open(req,timeout=300) as response:
        raw=response.read(MAX+1)
        if len(raw)>MAX:
            raise ValueError("large")
        return raw


def source_rows(raw,symbol,kind,period,month=None):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name=f"DAT_ASCII_{symbol}_{kind}_{period}.csv"
        if z.namelist().count(name)!=1 or z.getinfo(name).file_size>1024**3:
            raise ValueError("identity")
        with z.open(name) as f:
            day=None
            prefix=month.encode() if month else None
            for line in f:
                if prefix and not line.startswith(prefix):
                    continue
                stamp,*cols=line.strip().split(b"," if kind=="T" else b";")
                if (len(stamp)!=(18 if kind=="T" else 15) or not stamp.startswith(period.encode())
                        or stamp[8]!=32 or not stamp[9:].isdigit()):
                    raise ValueError("timestamp")
                if day!=stamp[:8]:
                    day=stamp[:8]
                    # HistData is fixed EST year round.
                    base=calendar.timegm(datetime.strptime(day.decode(),"%Y%m%d").timetuple())+18000
                h,m,s=int(stamp[9:11]),int(stamp[11:13]),int(stamp[13:15])
                if h>23 or m>59 or s>59:
                    raise ValueError("clock")
                t=(base+h*3600+m*60+s)*1000+int(stamp[15:] or 0)
                if kind=="M1" and s:
                    raise ValueError("order")
                if kind=="T":
                    bid,ask,v=map(float,cols)
                    if not 0<bid<=ask or not math.isfinite(ask):
                        raise ValueError("quote")
                    yield t,bid,ask
                else:
                    o,hi,lo,c,v=map(float,cols)
                    if not valid_bar(o,hi,lo,c,v):
                        raise ValueError("bar")
                    yield t,o,hi,lo,c


def records(raw,symbol,kind,period,quality=None,*,month=None):
    # Stable order for equal tick times. Reject ambiguous repeated M1 bars entirely.
    q=[]
    high=last=-1
    lag=2000 if kind=="T" else 3600000
    stats=quality if quality is not None else [0,0,0]
    def pop():
        nonlocal last
        t,_,r=heapq.heappop(q)
        if kind=="M1" and q and q[0][0]==t:
            while q and q[0][0]==t:
                heapq.heappop(q)
                stats[1]+=1
            return None
        stats[1]+=int(t==last)
        last=t
        return r
    for i,row in enumerate(source_rows(raw,symbol,kind,period,month)):
        t=row[0]
        if high-t>lag or len(q)>100000:
            raise ValueError("disorder")
        stats[0]+=int(t<high)
        stats[2]+=int(t%1000!=0)
        high=max(high,t)
        heapq.heappush(q,(t,i,row))
        while q and q[0][0]<high-lag:
            r=pop()
            if r:
                yield r
    while q:
        r=pop()
        if r:
            yield r


def ingest(db,root,symbol,kind,period,raw,now):
    first=last=n=gaps=largest=0
    quality=[0,0,0]
    for row in records(raw,symbol,kind,period,quality):
        t=row[0]
        if t>now*1000:
            raise ValueError("future")
        if n:
            gap=t-last
            gaps+=gap>60000
            largest=max(largest,gap)
        else:
            first=t
        n+=1
        last=t
    if not n:
        raise ValueError("empty")
    start=datetime.strptime(period,"%Y%m" if len(period)==6 else "%Y").replace(tzinfo=timezone.utc,hour=5)
    length=calendar.monthrange(start.year,start.month)[1] if len(period)==6 else 365+calendar.isleap(start.year)
    end=start+timedelta(days=length)
    state="partial" if first/1000>start.timestamp()+4*86400 or last/1000<end.timestamp()-4*86400 else "checked"
    key=keep(root,raw,".zip")
    with db:
        db.execute("INSERT OR REPLACE INTO quality VALUES(?,?,?,?)",(key,*quality))
        db.execute("INSERT OR REPLACE INTO archive VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   (symbol,kind,period,state,key,n,first,last,gaps,largest,now+7*86400))
    return state


def load(db,root,symbol,kind,period,partial=False):
    row=db.execute("SELECT state,digest FROM archive WHERE symbol=? AND kind=? AND period=?",
                   (symbol,kind,period)).fetchone()
    if not row or not row[1] or (not partial and row[0]!="checked"):
        raise ValueError("missing_or_partial")
    raw=(root/(row[1]+".zip")).read_bytes()
    if digest(raw)!=row[1]:
        raise ValueError("checksum")
    return records(raw,symbol,kind,period)


def candles(rows,minutes):
    # Input is UTC ordered. M1 OHLC never supplies a volume proxy.
    if minutes not in (1,5,15,30,60,240,1440):
        raise ValueError("frame")
    b=None
    for t,*prices in rows:
        slot=t//(60000*minutes)*60*minutes
        tick=len(prices)==2
        o,h,l,c=[prices[0]]*4 if tick else prices
        if b is None or b["t"]!=slot:
            if b:
                yield b
            b=dict(t=slot,o=o,h=h,l=l,c=c,v=0 if tick else None)
        b.update(h=max(h,b["h"]),l=min(l,b["l"]),c=c)
        if tick:
            b["v"]+=1
    if b:
        yield b


def replay(ticks,at,horizon,side,atr):
    if side not in ("BUY","SELL") or not 180<=horizon<=86400 or not math.isfinite(atr) or atr<=0:
        raise ValueError("invalid_path")
    q=[]
    last=at
    for ms,bid,ask in ticks:
        stamp=ms/1000
        if stamp>at+horizon+120:
            break
        if stamp<=last:
            continue
        if stamp-last>120:
            raise ValueError("tick_gap")
        q.append(dict(at=stamp,bid=bid,ask=ask))
        last=stamp
        if stamp>=at+horizon:
            break
    if last<at+horizon:
        raise ValueError("incomplete")
    return dict(outcome=core.factors(q,[],at,horizon,side,atr,f"histdata/{at}/{side}"),
                execution=False,evidence_class="historical_only",carry=None,total_net=None)

def compare(db,root,symbol,period):
    import statistics
    from .mt4_bars import broker_time,source_utc
    # Correct the source label separately from the broker clock.
    broker=dict((t,(c,v)) for t,c,v in db.execute(
        "SELECT t,c,v FROM broker WHERE symbol=? AND minutes=15 AND conflict=0",(symbol,)))
    if not broker:
        return
    samples=[]
    for b in candles(load(db,root,symbol,"T",period,partial=True),15):
        t=b["t"]
        match=broker.get(broker_time(source_utc(t)))
        if match:
            samples.append((10000*abs(b["c"]/match[0]-1),match[1],b["v"]))
    corr=diff=None
    if samples:
        delta,x,y=zip(*samples)
        diff=statistics.mean(delta)
        if len(x)>1 and min(len(set(x)),len(set(y)))>1:
            corr=statistics.correlation(x,y)
    key=db.execute("SELECT digest FROM archive WHERE symbol=? AND kind='T' AND period=?",(symbol,period)).fetchone()[0]
    with db:
        db.execute("INSERT OR REPLACE INTO comparison VALUES(?,?,?,?,?,?)",
                   (symbol,period,len(samples),diff,corr,key))


def plan(now,priority):
    # Most recent closed months first. Annual M1 downloads for finished years.
    symbols=sorted(PAIRS,key=lambda s:(s not in priority,s!="USDJPY",s))
    end=now.year*12+now.month-1
    def months(low,high):
        for i in range(high-1,low-1,-1):
            for s in symbols:
                yield s,"T",f"{i//12}{i%12+1:02}"
    for s in symbols:
        yield s,"T",f"{(end-1)//12}{(end-1)%12+1:02}"
        yield s,"M1",str(now.year-1)
        yield s,"T",f"{(end-2)//12}{(end-2)%12+1:02}"
    for m in range(now.month-1,0,-1):
        for s in symbols:
            yield s,"M1",f"{now.year}{m:02}"
    for y in range(now.year-2,now.year-6,-1):
        for s in symbols:
            yield s,"M1",str(y)
    yield from months(end-60,end-2)
    for y in range(now.year-6,2009,-1):
        for s in symbols:
            yield s,"M1",str(y)
    yield from months(2010*12,end-60)


def mark(db,name,state,retry):
    with db:
        db.execute("INSERT OR REPLACE INTO health VALUES(?,?,?,?)",(name,state,time.time(),retry))


def retry_after(header,now):
    try:
        return max(0,int(header))
    except (TypeError,ValueError):
        try:
            return max(0,parsedate_to_datetime(header).timestamp()-now)
        except (TypeError,ValueError,AttributeError,OverflowError):
            return 0


def collect(root):
    root.mkdir(parents=True,exist_ok=True)
    inbox=root/"inbox"
    inbox.mkdir(exist_ok=True)
    with closing(sqlite3.connect(root/"history.sqlite3",timeout=15)) as db:
        db.executescript(SCHEMA)
        mark(db,"rakuten",snapshot(db,root,time.time()),0)
        failures=0
        while not (root/"stop").exists():
            now=time.time()
            state={r[0]:r[1:] for r in db.execute("SELECT name,updated,retry FROM health")}
            if shutil.disk_usage(root).free<100*1024**3:
                mark(db,"disk","low",now+60)
                time.sleep(30)
                continue
            if now-state["rakuten"][0]>=86400:
                mark(db,"rakuten",snapshot(db,root,now),0)
            if state.get("histdata",(0,0))[1]>now:
                time.sleep(15)
                continue
            priority={r[0] for r in db.execute("SELECT DISTINCT symbol FROM broker WHERE minutes=15")}
            done={tuple(r) for r in db.execute("SELECT symbol,kind,period FROM archive WHERE state='checked' OR retry>?",(now,))}
            item=next((x for x in plan(datetime.now(timezone.utc),priority) if x not in done),None)
            if not item:
                time.sleep(30)
                continue
            symbol,kind,period=item
            path=inbox/(f"{symbol}-{period}.zip" if kind=="T" else f"{symbol}-M1-{period}.zip")
            previous=db.execute("SELECT 1 FROM archive WHERE symbol=? AND kind=? AND period=?",item).fetchone()
            wait=0
            try:
                raw=path.read_bytes() if path.exists() and not previous else fetch(*item)
                if raw.startswith(b"PK"):
                    keep(root,raw,".zip")
                result=ingest(db,root,*item,raw,time.time())
                if kind=="T":
                    compare(db,root,symbol,period)
                failures=0
                mark(db,"histdata",result,time.time()+5)
                time.sleep(5)
                continue
            except error.HTTPError as exc:
                reason="http_"+str(exc.code)
                wait=max(retry_after(exc.headers.get("Retry-After"),time.time()),
                         86400 if exc.code in (401,403) else 1800 if exc.code==429 else 60)
            except (LookupError,ValueError,zipfile.BadZipFile,EOFError,zlib.error) as exc:
                reason="unlisted" if isinstance(exc,LookupError) else "invalid"
                wait=10
            except (OSError,http.client.HTTPException):
                reason="network_or_io"
                wait=60
            failures+=1
            until=time.time()+max(wait,900 if failures>=3 else 0)
            with db:
                db.execute("""INSERT INTO archive VALUES(?,?,?,?,NULL,0,NULL,NULL,NULL,NULL,?)
                    ON CONFLICT(symbol,kind,period) DO UPDATE SET retry=excluded.retry""",
                    (*item,reason,until+(86400 if reason in ("invalid","unlisted","http_404") else 600)))
            mark(db,"histdata",reason,until)


if __name__=="__main__":
    collect(ROOT)
