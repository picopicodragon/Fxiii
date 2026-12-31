"""旧MT4 FILE_COMMONの市場情報を非破壊で読む独立アダプター。注文ファイルは扱わない。"""
import argparse
import csv
import io
import json
import math
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from .contracts import Observation, require, finite
from .journal import canonical
from .derived import pullback, mood
from . import technical

SYMBOLS=("USDJPY","MXNJPY","AUDJPY","AUDUSD")
FRAMES={"M1":("pullback_M1",60),"M5":("M5",300),"M15":("M15",900),"H1":("H1",3600),"H4":("H4",14400),"D1":("D1",86400),"W1":("W1",604800)}
STATE_FIELDS=("epoch","account","demo","server","symbol","digits","point","bid","ask","tick_value","tick_size","lot_step","min_lot","max_lot","stop_level","swap_long","swap_short","swap_type","balance","equity","free_margin","trade_allowed","quote_epoch","magic","currency","contract_size","tick_price_size","margin_currency")
MAX_BYTES=2_000_000
ALLOWED={"state.csv","clock.csv"}|{"bars_"+v[0]+".csv" for v in FRAMES.values()}

def default_root():
    return Path(os.environ.get("FXII_BRIDGE_DIR") or Path(os.environ.get("APPDATA",Path.home()))/"MetaQuotes"/"Terminal"/"Common"/"Files"/"Fx_II")

def stable_read(directory,name):
    require(name in ALLOWED,"forbidden_input_filename")
    return read_rows(directory,name)

def read_rows(directory,name):
    if name not in ALLOWED:
        from .currency import DIRECT
        require(directory.name=="monitor_universe_v2" and
                (name=="inventory.csv" or name in {s+".csv" for s in DIRECT}),"forbidden_input_filename")
    p=directory/name
    for i in range(3):
        try:
            require(p.is_file() and not p.is_symlink(),"file_unavailable")
            before=p.stat()
            require(0<before.st_size<=MAX_BYTES,"file_size_invalid")
            with p.open("rb") as f:
                raw=f.read(MAX_BYTES+1)
            after=p.stat()
            require(len(raw)==before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns,"unstable_file")
            require(raw.endswith(b"\n"),"incomplete_line")
            return list(csv.reader(io.StringIO(raw.decode("utf-8-sig")),delimiter="|",strict=True)),after.st_mtime
        except (OSError,ValueError,UnicodeError,csv.Error):
            if i==2:raise ValueError("file_missing_locked_or_invalid:"+name) from None
            time.sleep(.03)
    raise ValueError("file_unavailable")

def state(directory,symbol,now):
    rows,modified=stable_read(directory,"state.csv")
    require(len(rows)==1 and len(rows[0])==len(STATE_FIELDS),"state_schema")
    d=dict(zip(STATE_FIELDS,rows[0]))
    for k in ("epoch","account","demo","digits","trade_allowed","quote_epoch","magic"):d[k]=int(d[k])
    for k in ("bid","ask","point","balance","equity","free_margin"):d[k]=float(d[k])
    require(d["demo"]==1 and d["server"]=="RakutenSecurities-Demo" and d["account"]>0 and d["symbol"]==symbol and d["magic"]==260112,"wrong_reference_demo_or_symbol")
    require(all(finite(d[k]) for k in ("bid","ask","point","balance","equity","free_margin")) and 0<d["bid"]<=d["ask"] and d["point"]>0 and d["digits"] in (2,3,4,5),"invalid_quote")
    age=now-modified
    require(-1<=age<=35 and 0<=d["quote_epoch"]<120,"stale_state_or_quote")
    origin=min(now,modified)-d["quote_epoch"]
    require(0<=now-origin<=120,"quote_too_old")
    return d,modified,origin

def clock_offset(directory,d,now):
    rows,modified=stable_read(directory,"clock.csv")
    require(len(rows)==1 and len(rows[0])==3 and -1<=now-modified<=35,"clock_missing_or_stale")
    acct,broker,utc=map(int,rows[0])
    off=round((broker-utc)/3600)*3600
    require(acct==d["account"] and off in (7200,10800) and abs(broker-utc-off)<=120 and abs(now-utc)<=45 and abs(d["epoch"]-off-now)<=120,"clock_account_or_offset")
    return off

JST=timezone(timedelta(hours=9))

@lru_cache(maxsize=8)
def us_dst_bounds(year):
    # Calendar convention inherited from the reference, not a broker availability claim.
    march=datetime(year,3,1,7,tzinfo=timezone.utc)
    nov=datetime(year,11,1,6,tzinfo=timezone.utc)
    return (march+timedelta(days=(6-march.weekday())%7+7)).timestamp(),(nov+timedelta(days=(6-nov.weekday())%7)).timestamp()

def expected_session(t):
    d=datetime.fromtimestamp(t,JST);m=d.hour*60+d.minute;w=d.weekday()
    # Rakuten MT4 https://www.rakuten-sec.co.jp/web/info/info20261202-01.html
    if (datetime(2026,12,25,15,tzinfo=JST)<=d<datetime(2026,12,28,7,tzinfo=JST)
            or datetime(2027,1,1,6,55,tzinfo=JST)<=d<datetime(2027,1,4,7,tzinfo=JST)):
        return "holiday"
    start,end=us_dst_bounds(d.year);cut=355 if start<=t<end else 415
    if w==6 or w==5 and m>=cut:return "weekend"
    if w==0 and m<390:return "weekend"
    if w==0 and m<420:return "preopen"
    if 1<=w<=4 and cut<=m<cut+15:return "maintenance"
    return "open"

@lru_cache(maxsize=8192)
def gap_ok(a,b,sec,off):
    if b-a==sec:return True
    if b-a<=sec or b-a>4*86400 or (b-a)%sec:return False
    return all(expected_session(t-off) in ("weekend","preopen","maintenance","holiday") for t in range(int(a+sec),int(b),60))

def frame(directory,name,off,now):
    suffix,sec=FRAMES[name];rr,mtime=stable_read(directory,"bars_"+suffix+".csv")
    require(-1<=now-mtime<=180,"bar_export_stale")
    bars=[]
    for r in rr:
        require(len(r)==6,"bar_schema")
        vals=list(map(float,r));b=dict(zip(("t","o","h","l","c","v"),vals))
        require(pullback.valid_bar(b) and b["t"]==int(b["t"]),"bar_invalid")
        b["t"]=int(b["t"]);bars.append(b)
    require(len(bars)>=21 and all(a["t"]<b["t"] for a,b in zip(bars,bars[1:])),"short_or_unordered_history")
    origin=bars[-1]["t"]+sec-off
    require(0<=now-origin<=sec+180 and all(b["t"]+sec-off<=now for b in bars),"unclosed_or_stale_bar")
    # Don't bridge gaps across a weekend/session or missing data in a short lookback.
    # Long history can include known market closures; only the latest adjacent short run
    # is exposed to pure formulas when continuity cannot be demonstrated.
    i=len(bars)-1
    while i>0 and gap_ok(bars[i-1]["t"],bars[i]["t"],sec,off):i-=1
    bars=bars[i:]
    require(len(bars)>=21,"noncontiguous_history")
    return {"origin":origin,"offset_seconds":off,"bars":bars}

def evidence_id(kind,b):
    return kind+":"+sha256(canonical(b).encode("utf-8")).hexdigest()

def observation(symbol,d,origin,received,frames,identity,off,currency_panel,ticks):
    quote={"symbol":symbol,"bid":d["bid"],"ask":d["ask"],"origin":origin,"received":received}
    facts={evidence_id("quote",quote):{"origin":origin,"received":received,"facts":quote}}
    for f,r in frames.items():
        # No current unfinished bars. Compact read-only evidence for L1.
        b=r["bars"][-21:];ret=10000*math.log(b[-1]["c"]/b[0]["c"])
        x={"frame":f,"closed_at":r["origin"],"return_20_bp":ret,"shape":mood.shape(b,20),"tick_activity":mood.tick_trend(b,f),
           "last_closed":b[-1]["c"],"bars":len(r["bars"])}
        facts[evidence_id("frame",{"symbol":symbol,**x})]={"origin":r["origin"],"received":received,"facts":x}
    if currency_panel:
        from .currency import context
        key,snapshot = currency_panel
        if key==identity and snapshot.get("offset")==off and 0<=received-snapshot["at"]<=60:
            strength = context(snapshot,symbol)
            if strength:
                facts[evidence_id("strength",strength)] = dict(origin=snapshot["at"],received=received,
                    facts={"currency_strength":strength})
    if ticks:
        facts[evidence_id("volume",ticks)]=dict(origin=currency_panel[1]["at"],received=received,
                                              facts={"tick_volume":ticks})
    for frame_data in frames.values():
        frame_data["metrics"] = technical.metrics(frame_data["bars"])
    obs=Observation(evidence_id("obs",{"quote":quote,"evidence_ids":sorted(facts)}),symbol,origin,received,d["bid"],d["ask"],tuple(sorted(facts)))
    obs.validate(received)
    # Only local price shape, not an AI L1 outlook or a macro claim.
    view=mood.overview(frames,received)
    condition="trend" if view["state"] in ("up","down") else "range" if view["state"]=="flat" else "unknown"
    return {"observation":asdict(obs),"evidence":facts,"frames":frames,"condition":condition,"account_risk_complete":False,
                 "carry":technical.carry(d),"fundamental_evidence":"unavailable","evidence_class":"prospective_observation"}

def collect(root,*,clock=time.time,currency_panel=None,ticks=None,monitor=None):
    """Read-only market collection. Current bridge filters its own positions;
    it is NOT sufficient evidence of total account risk, therefore positions are not read.
    Only a sanitized local dataset is returned. No order/command/secret access.
    """
    out={};status={};primary=None
    for symbol in SYMBOLS:
        directory=root if symbol=="USDJPY" else root/"observe"/symbol
        now=clock()
        try:
            d,stamp,origin=state(directory,symbol,now)
            identity=(d["account"],d["server"])
            if symbol=="USDJPY":primary=identity
            require(primary is not None and primary==identity,"primary_account_unavailable_or_mismatch")
            off=clock_offset(directory,d,now)
            frames={};health={};problems={}
            for f in FRAMES:
                try:frames[f]=frame(directory,f,off,now);health[f]="ready"
                except (OSError, ValueError, OverflowError) as exc:
                    health[f] = "missing_stale_or_unaligned"
                    safe_codes = {"bar_export_stale", "bar_schema", "bar_invalid",
                                  "short_or_unordered_history", "unclosed_or_stale_bar",
                                  "noncontiguous_history"}
                    problems[f] = str(exc) if str(exc) in safe_codes else "bar_input_invalid"
            d2,stamp2,origin2=state(directory,symbol,clock())
            require((d2["account"],d2["server"],d2["symbol"])==(d["account"],d["server"],d["symbol"]) and (d2["bid"],d2["ask"],d2["epoch"],d2["quote_epoch"],stamp2)==(d["bid"],d["ask"],d["epoch"],d["quote_epoch"],stamp),"state_changed_during_read")
            received=clock()
            require(0<=received-origin<=120,"quote_expired_during_read")
            extra=(ticks or {}).get(symbol) if currency_panel and currency_panel[0]==identity and currency_panel[1].get("offset")==off else None
            out[symbol]=observation(symbol,d,origin,received,frames,identity,off,currency_panel,extra)
            status[symbol]={"state":"ready","frames":health,"frame_errors":problems,"quote_age_seconds":round(received-origin,2),"broker_clock_offset_seconds":off}
        except (ValueError,OSError,KeyError,TypeError,OverflowError) as exc:
            reason=str(exc) if isinstance(exc,ValueError) else ""
            # Built-in parse errors may contain input strings. Never echo them.
            safe={"state_schema","wrong_reference_demo_or_symbol","invalid_quote","stale_state_or_quote","quote_too_old","clock_missing_or_stale","clock_account_or_offset","primary_account_unavailable_or_mismatch","state_changed_during_read","quote_expired_during_read","file_missing_locked_or_invalid:state.csv","file_missing_locked_or_invalid:clock.csv"}
            status[symbol]={"state":"unavailable","reason":reason if reason in safe else "reference_input_invalid"}
    if monitor and currency_panel and primary and primary==currency_panel[0]:
        quotes,series=monitor
        for symbol,q in quotes.items():
            if symbol in out:
                continue
            frames={f:r for f,r in series.get(symbol,{}).items() if len(r["bars"])>=21}
            received=clock()
            origin=q["quote_at"]
            if "H1" not in frames or not 0<=received-origin<=120:
                status[symbol]={"state":"unavailable","reason":"history_or_quote_unavailable"}
                continue
            off=currency_panel[1]["offset"]
            out[symbol]=observation(symbol,q,origin,received,frames,primary,off,currency_panel,(ticks or {}).get(symbol))
            status[symbol]=dict(state="ready",frames={f:"ready" for f in frames},
                                quote_age_seconds=round(received-origin,2),broker_clock_offset_seconds=off)
    return {"mode":"read_only_legacy_demo_market","symbols":status,"observations":out,"account_risk_complete":False,"expected_session":expected_session(clock()),"execution":False}

def run(root,output,*,clock=time.time):
    data=collect(root,clock=clock)
    summary={k:v for k,v in data.items() if k!="observations"}
    summary["status"]="MARKET_FEED_PROBE_COMPLETE"
    summary["ready_symbols"]=len(data["observations"])
    summary["network_calls"]=0
    summary["note"]="Unavailable is not evidence of an MT4 failure; closed market or stale source possible."
    output.mkdir(parents=True,exist_ok=False)
    (output/"summary.json").write_text(canonical(summary),encoding="utf-8")
    (output/"observations.local.json").write_text(canonical(data["observations"]),encoding="utf-8")
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument("--bridge",type=Path,default=default_root());p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.bridge,a.output),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
