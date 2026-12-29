"""Offline paired feed diagnostic. Does not select or promote live strategies."""
from collections import deque, Counter
from contextlib import closing
from datetime import datetime, timezone
from itertools import groupby
import argparse
import json
import sqlite3

from .history import ROOT, PAIRS, load, replay, candles, us_dst_bounds


def broker_time(t):
    a,z=us_dst_bounds(datetime.fromtimestamp(t,timezone.utc).year)
    return t+(10800 if a<=t<z else 7200)


def opportunities(ticks,broker):
    # At each UTC hour use only the previous four closed bars
    # as evidence. Entry and exit consume strictly later quotes.
    previous=deque(maxlen=4)
    for hour,items in groupby(ticks,lambda x:x[0]//3600000):
        at=hour*3600
        quotes=list(items)
        before=list(previous)
        previous.extend(candles(quotes,15))
        times=[at-3600+i*900 for i in range(4)]
        if [b["t"] for b in before]!=times:
            yield dict(at=at,state="bar_gap")
            continue
        matched=[broker.get(broker_time(t)) for t in times]
        delta=before[-1]["c"]-before[0]["o"]
        atr=sum(b["h"]-b["l"] for b in before)/4
        if not delta or not atr:
            yield dict(at=at,state="flat")
            continue
        side="BUY" if delta>0 else "SELL"
        agree=None
        if all(matched):
            move=matched[-1][1]-matched[0][0]
            agree=bool(move*delta>0)
        try:
            result=replay(quotes,at,1800,side,atr)["outcome"]["immediate"]
        except ValueError:
            yield dict(at=at,state="tick_gap")
            continue
        yield dict(at=at,state=result["status"],side=side,broker_agrees=agree,
                   price_bp=result.get("ev"),stress3_bp=result.get("stress3"),total_net=None)


def run(root,symbol,period):
    with closing(sqlite3.connect((root/"history.sqlite3").as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        ticks=load(db,root,symbol,"T",period)
        key=db.execute("SELECT digest FROM archive WHERE symbol=? AND kind='T' AND period=?",
                       (symbol,period)).fetchone()[0]
        broker={t:(o,c) for t,o,c in db.execute(
            "SELECT t,o,c FROM broker WHERE symbol=? AND minutes=15 AND conflict=0",(symbol,))}
    rows=list(opportunities(ticks,broker))
    return dict(symbol=symbol,period=period,source_sha256=key,rows=rows,execution=False,
                counts=dict(Counter(r["state"] for r in rows)),evidence_class="historical_only",
                paired=sum(r.get("broker_agrees") is not None for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("symbol",choices=PAIRS)
    p.add_argument("period")
    args=p.parse_args()
    report=run(ROOT,args.symbol,args.period)
    path=ROOT/(report["source_sha256"]+".replay.local.json")
    path.write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
    print(report["counts"],report["paired"])
