"""Month ownership and protection for annual and monthly history."""
from contextlib import closing
import sqlite3
from datetime import datetime


def months(period):
    if len(period) not in (4,6) or not period.isascii() or not period.isdigit():
        raise ValueError("period")
    datetime.strptime(period,"%Y%m" if len(period)==6 else "%Y")
    return [period] if len(period)==6 else [period+f"{m:02}" for m in range(1,13)]


def reserve(root,period,run,*,warmup=False):
    parent=root/"strategy-lab"
    parent.mkdir(exist_ok=True)
    requested=months(period)
    # Cover the MT4 server boundary and prior weeks used by the first decision.
    if warmup:
        if len(period)!=6:
            raise ValueError("month")
        y,m=int(period[:4]),int(period[4:])
        for i in range(y*12+m-1-6,y*12+m-1):
            requested.append(f"{i//12}{i%12+1:02}")
    with closing(sqlite3.connect(parent/"registry.sqlite3")) as db,db:
        db.execute("CREATE TABLE IF NOT EXISTS seen(month TEXT PRIMARY KEY, role TEXT, run TEXT)")
        db.execute("BEGIN IMMEDIATE")
        for p in requested:
            old=db.execute("SELECT role FROM seen WHERE month=?",(p,)).fetchone()
            if old and old[0]!="study":
                raise ValueError("reserved_month")
            db.execute("INSERT OR IGNORE INTO seen VALUES(?,'study',?)",(p,run))


def range_of(first,last):
    months(first)
    months(last)
    if len(first)!=6 or len(last)!=6 or first>last or first<"201001":
        raise ValueError("month_range")
    a,b=(int(p[:4])*12+int(p[4:])-1 for p in (first,last))
    return [f"{i//12}{i%12+1:02}" for i in range(a,b+1)]


def source_period(archives,period):
    """Actual covering archive label, not necessarily the server month."""
    candidates=[p for p,_,_ in archives if p in (period,period[:4])]
    if len(candidates)!=1:
        raise ValueError("unmatched_archive")
    return candidates[0]


def segment(archives,start,stop):
    """Return only the contiguous source interval containing this server month."""
    from .mt4_bars import broker_time,bounds
    first=end=None
    for p,_,_ in archives:
        a,b=bounds(p)
        if end is not None and a<end:
            raise ValueError("overlapping_sources")
        if a!=end:
            first=a
        end=b
        if broker_time(first)<=start and broker_time(end)>=stop:
            return first,end
    return None


def coverage(archives,period,window):
    from .mt4_bars import broker_time,bucket,DAY
    span=segment(archives,*window)
    if not span:
        return False
    source_period(archives,period)
    week=7*DAY
    return broker_time(span[0])<=bucket(window[0],week)-21*week


def inventory(first,last):
    """Report archive coverage only. Bar-level gaps still suppress signals."""
    from . import mt4_bars as m, history_volume as hv
    key=m.current()
    sources=m.manifest(key)["archives"]
    with hv.read(m.ROOT/"history.sqlite3") as db:
        ticks=set(db.execute("SELECT symbol,period FROM archive WHERE kind='T' AND state='checked'"))
    staged=set()
    path=m.ROOT/"tick-stage.sqlite3"
    if path.exists():
        with hv.read(path) as db:
            staged=set(db.execute("SELECT symbol,period FROM archive WHERE kind='T' AND state='checked'"))-ticks
    ledger=m.ROOT/"strategy-lab"/"registry.sqlite3"
    reserved=set()
    if ledger.exists():
        with hv.read(ledger) as db:
            reserved={p for p, in db.execute("SELECT month FROM seen WHERE role!='study'")}
    result={}
    for p in range_of(first,last):
        a,b=m.period_range(p)
        excluded=[s for s in m.PAIRS if not coverage(sources[s],p,(a,b))]
        result[p]=dict(mt4_excluded=excluded,mt4_count=len(m.PAIRS)-len(excluded),
            protected=any(m.broker_time(x)<b and m.broker_time(y)>a-22*7*m.DAY
                          for x,y in map(m.bounds,reserved)),
            tick_source_month=sum((s,p) in ticks for s in m.PAIRS),
            tick_staged=sum((s,p) in staged for s in m.PAIRS))
    return dict(dataset=key,months=result)
