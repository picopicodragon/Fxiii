"""Fixed-window, local, research-only discovery. No order or candidate writes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import combinations
from statistics import mean, median, correlation
from types import SimpleNamespace
import json
import math
import sqlite3
import time

from . import panel
from .contracts import finite
from .journal import canonical
from .selection import digest

DAY = 86400
PERIOD = 28*DAY
WORKER = ThreadPoolExecutor(max_workers=1,thread_name_prefix="discovery")
SCHEMA = """
CREATE TABLE IF NOT EXISTS samples(
 stream TEXT, ident INTEGER, symbol TEXT, at REAL, features TEXT,
 PRIMARY KEY(stream,ident,symbol));
CREATE INDEX IF NOT EXISTS by_time ON samples(at);
CREATE TABLE IF NOT EXISTS universe_quotes(
 symbol TEXT, at REAL, origin REAL, bid REAL, ask REAL, PRIMARY KEY(symbol,at));
CREATE TABLE IF NOT EXISTS runs(
 id INTEGER PRIMARY KEY, frozen REAL, cutoff REAL, trials INTEGER, summary TEXT);
CREATE TABLE IF NOT EXISTS hypotheses(
 run INTEGER, code TEXT, rule TEXT, training TEXT, shortlisted INTEGER,
 holdout TEXT, forward TEXT, status TEXT, PRIMARY KEY(run,code));
CREATE TABLE IF NOT EXISTS reviews(
 run INTEGER, provider TEXT, role TEXT, prompt TEXT, PRIMARY KEY(run,provider));
"""


def readonly(path):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=2)
    db.row_factory = sqlite3.Row
    return db


def features(symbol, at, quote, snapshot, evidence=()):
    bid,ask=quote["bid"],quote["ask"]
    x={"spread":20000*(ask-bid)/(ask+bid),"utc_hour":int(at//3600)%24}
    for item in evidence:
        facts=item["facts"]
        if item["received"]<=at and item["origin"]<=at:
            for frame,values in facts.get("tick_volume",{}).items():
                for name,value in values.items():
                    if type(value) in (float,int):
                        basis="seasonal" if values.get("seasonal") else "raw"
                        x[f"volume_{basis}_{name}_{frame}"]=value
        f=facts.get("frame")
        if f and item["received"]<=at and item["origin"]<=at:
            x["return_"+f]=facts["return_20_bp"]
            x["trend_"+f]=facts["shape"].get("trend_span_ranges")
            x["ticks_"+f]=facts["tick_activity"].get("tick_change_pct")
    panel_quotes=snapshot.get("quotes",{})
    frames=panel_quotes.get(symbol,{}).get("frames",{})
    for frame in ("M15","H1","H4"):
        data=snapshot.get("frames",{}).get(frame,{})
        x["peer_"+frame]=data.get("independent",{}).get(symbol)
        if frame in frames:
            bars=frames[frame]
            x["move_"+frame]=10000*math.log(bars[-1][1]/bars[0][1])
            x["impulse_"+frame]=10000*math.log(bars[-1][1]/bars[-2][1])
    target=frames.get("H1",[])
    for peer,q in panel_quotes.items():
        if peer==symbol:
            continue
        bars=q["frames"].get("M15")
        if bars:
            x["lead_"+peer]=10000*math.log(bars[-1][1]/bars[-2][1])
        other=q["frames"].get("H1",[])
        if len(target)>=13 and [t for t,c in target]==[t for t,c in other]:
            def changes(series):
                return [math.log(b[1]/a[1]) for a,b in zip(series,series[1:])]
            a,b=changes(target),changes(other)
            try:
                x["decouple_"+peer]=correlation(a[-6:],b[-6:])-correlation(a[:-6],b[:-6])
            except ValueError:
                pass
    return {k:round(v,6) for k,v in x.items() if finite(v)}


def load_samples(db,root,cutoff):
    # Consume only completed writes; observation ids and snapshot minutes are immutable.
    with closing(readonly(root/"currency.sqlite3")) as market:
        last=db.execute("SELECT coalesce(max(ident),-1) FROM samples WHERE stream='panel'").fetchone()[0]
        for row in market.execute("SELECT * FROM snapshots WHERE minute>? AND at<=? ORDER BY minute LIMIT 1440",
                                  (last,cutoff)):
            snapshot=json.loads(row["data"])
            for symbol,q in snapshot["quotes"].items():
                at=row["at"]
                if not 0<=at-q["quote_at"]<=60:
                    continue
                db.execute("INSERT OR IGNORE INTO universe_quotes VALUES(?,?,?,?,?)",
                           (symbol,at,q["quote_at"],q["bid"],q["ask"]))
                if row["minute"]%15==0:
                    x=features(symbol,at,q,snapshot)
                    db.execute("INSERT OR IGNORE INTO samples VALUES('panel',?,?,?,?)",
                               (row["minute"],symbol,at,canonical(x)))
        with closing(readonly(root/"abstention.sqlite3")) as cases, closing(readonly(root/"journal.sqlite3")) as audit:
            start=db.execute("SELECT coalesce(max(ident),0) FROM samples WHERE stream='empty'").fetchone()[0]
            rows=cases.execute("""SELECT c.* FROM cases c JOIN paths p USING(id) WHERE c.id>? AND
                c.options=0 AND c.at<=? AND p.horizon=900 ORDER BY c.id LIMIT 3000""",(start,cutoff)).fetchall()
            if not rows:
                return
            inputs={}
            for row in audit.execute("""SELECT at,payload FROM decisions WHERE layer='INPUT'
                    AND at BETWEEN ? AND ?""",(rows[0]["at"]-121,cutoff)):
                data=json.loads(row["payload"])
                inputs[data["observation"]["id"]]=(row["at"],data)
            for row in rows:
                if row["observation"] not in inputs:
                    continue
                received,data=inputs[row["observation"]]
                at=row["at"]
                obs=data["observation"]
                if not obs["received"]<=received<=at or obs["symbol"]!=row["symbol"]:
                    continue
                snap=market.execute("""SELECT data FROM snapshots WHERE minute BETWEEN ? AND ?
                    AND at<=? AND at>=? ORDER BY minute DESC LIMIT 1""",
                    (int(received//60)-2,int(received//60),received,received-90)).fetchone()
                x=features(row["symbol"],at,obs,json.loads(snap[0]) if snap else {},data["evidence"].values())
                db.execute("INSERT OR IGNORE INTO samples VALUES('empty',?,?,?,?)",
                           (row["id"],row["symbol"],at,canonical(x)))


def enrich(db,root,start,end):
    with closing(readonly(root/"abstention.sqlite3")) as cases:
        outcomes={(r["id"],r["horizon"]):r for r in cases.execute("""SELECT p.* FROM paths p
          JOIN cases c USING(id) WHERE c.at>=? AND c.at<?""",(start,end))}
    forecasts=defaultdict(list)
    if (root/"timesfm.sqlite3").exists():
        with closing(readonly(root/"timesfm.sqlite3")) as cloud:
            for r in cloud.execute("SELECT symbol,issued,target,base,predicted FROM forecasts WHERE target>=? AND issued<? AND target-origin=3600",(start,end)):
                forecasts[r["symbol"]].append(r)
    votes=defaultdict(list)
    if (root/"panel.sqlite3").exists():
        with closing(readonly(root/"panel.sqlite3")) as ai:
            for r in ai.execute("""SELECT observation,vote,started+elapsed known FROM votes
                    WHERE layer='L1' AND status='valid' AND started BETWEEN ? AND ?""",(start-600,end)):
                votes[r["observation"]].append(r)
    by_symbol=defaultdict(list)
    if votes:
        with closing(readonly(root/"journal.sqlite3")) as audit:
            for r in audit.execute("SELECT payload FROM decisions WHERE layer='INPUT' AND at BETWEEN ? AND ?",(start-720,end)):
                obs=json.loads(r["payload"])["observation"]
                by_symbol[obs["symbol"]].extend(votes.get(obs["id"],[]))
    groups=defaultdict(list)
    until={}
    for row in db.execute("SELECT * FROM samples WHERE at>=? AND at<? ORDER BY at",(start,end)):
        stream,symbol,at=row["stream"],row["symbol"],row["at"]
        x=json.loads(row["features"])
        for f in forecasts[symbol]:
            if f["issued"]<at<f["target"]:
                x["forecast_bp"]=10000*(f["predicted"]/f["base"]-1)
        prior=[v["vote"] for v in by_symbol[symbol] if 0<at-v["known"]<=600]
        if len(prior)>=2:
            x["ai_balance"]=(prior.count("BUY")-prior.count("SELL"))/len(prior)
        for h in ((900,) if stream=="panel" else (900,3600,14400)):
            key=(stream,symbol,h)
            # Embargo entry and exit grace even for missing prices.
            if at<until.get(key,0) or at+h+240>end:
                continue
            until[key]=at+h+240
            if stream=="empty":
                r=outcomes.get((row["ident"],h))
                valid=r and r["status"]=="filled" and at<r["entry"]<r["exit"]<=end
                y=(r["buy"],r["sell"],r["buy"]-r["buy_stress"]) if valid else None
            else:
                def next_quote(t):
                    return db.execute("""SELECT * FROM universe_quotes WHERE symbol=? AND at>?
                        AND at<=? AND origin>? ORDER BY at LIMIT 1""",(symbol,t,t+120,t)).fetchone()
                a=next_quote(at)
                b=next_quote(a["at"]+h) if a else None
                y=None
                if b:
                    scale=20000/(a["bid"]+a["ask"])
                    y=((b["bid"]-a["ask"])*scale,(a["bid"]-b["ask"])*scale,
                       (a["ask"]-a["bid"]+b["ask"]-b["bid"])*scale/2)
            groups[key].append((at,x,y))
    return groups


def expand(x):
    """Bounded symbolic search. No evaluation of generated code."""
    z=dict(x)
    for a,b in combinations(("move_M15","peer_M15","move_H1","peer_H1","return_M5","ticks_M5","spread"),2):
        if a in x and b in x:
            z[a+"-"+b]=x[a]-x[b]
            z[a+"*"+b]=x[a]*x[b]
            z[a+"/abs("+b+")"]=x[a]/(1+abs(x[b]))
    return z


def matches(rule,x):
    return all(name in x and (x[name]-threshold)*direction>0
               for name,threshold,direction in rule["tests"])


def measures(rows,rule):
    side=rule["side"]
    days=defaultdict(list)
    results=[]
    hits=0
    for at,x,y in rows:
        if not matches(rule,x):
            continue
        hits+=1
        if y is None:
            continue
        net=y[side]
        cost=max(0.,y[2])
        control=(y[0]+y[1])/2
        results.append((net,net-cost,net-2*cost,net-control))
        days[int(at//DAY)].append(net-2*cost)
    n=len(results)
    stats=dict(hits=hits,n=n,missing=hits-n,days=len(days))
    if n:
        stats.update(zip(("net","stress2","stress3","delta"),map(mean,zip(*results))))
        wins=sum(mean(day)>0 for day in days.values())
        count=len(days)
        stats["p"]=sum(math.comb(count,i) for i in range(wins,count+1))/2**count
    return stats


def proposals(rows):
    """Contrast the positive and negative tails, then fit bounded threshold rules."""
    names=sorted({k for _,x,_ in rows for k in x})
    for name in names:
        valid=[(x[name],y) for _,x,y in rows if name in x and y is not None]
        if len(valid)<6:
            continue
        values=sorted(v for v,y in valid)
        if values[0]==values[-1]:
            continue
        center=median(values)
        mad=median(abs(v-center) for v in values)
        family="leader" if name.startswith("lead_") else "formula" if any(c in name for c in "*-/") else "threshold"
        for sign in (-1,1):
            for side in (0,1):
                yield family,side,[[name,center,sign]]
                if mad>0 and family!="formula":
                    yield "anomaly",side,[[name,center+sign*2*mad,sign]]
        for side in (0,1):
            winners=[v for v,y in valid if y[side]>0]
            losers=[v for v,y in valid if y[side]<=0]
            if min(len(winners),len(losers))>=2:
                a,b=median(winners),median(losers)
                if a!=b:
                    yield "reverse",side,[[name,(a+b)/2,1 if a>b else -1]]


def screen(key,raw):
    rows=[(at,expand(x),y) for at,x,y in raw]
    records=[]
    def add(family,side,tests):
        rule=dict(group=list(key),family=family,side=side,tests=tests)
        stats=measures(rows,rule)
        records.append((rule,stats))
    for proposal in proposals(rows):
        add(*proposal)
    for side in (0,1):
        choices=sorted(((r,s) for r,s in records if r["side"]==side and s["n"]>=3
                        and r["family"] not in ("formula","combination")),
                       key=lambda v:v[1]["stress3"],reverse=True)
        distinct={}
        for rule,stats in choices:
            test=rule["tests"][0]
            distinct.setdefault(test[0],test)
        for a,b in combinations(list(distinct.values())[:6],2):
            add("combination",side,[a,b])
    return records


def train(db,groups,cutoff,now):
    run=db.execute("INSERT INTO runs(frozen,cutoff,trials) VALUES(?,?,0)",(now,cutoff)).lastrowid
    trials=0
    best={}
    for key,rows in groups.items():
        for rule,stats in screen(key,rows):
            code=digest(rule)
            db.execute("INSERT INTO hypotheses VALUES(?,?,?,?,0,NULL,NULL,'screened')",
                       (run,code,canonical(rule),canonical(stats)))
            trials+=1
            if stats["n"]<3 or stats["n"]<.8*stats["hits"] or min(stats["stress3"],stats["delta"])<=0:
                continue
            bucket=(key[0],rule["family"],key[2])
            rank=stats["stress3"]*math.sqrt(stats["n"])
            if bucket not in best or rank>best[bucket][0]:
                best[bucket]=(rank,code,rule,stats)
    if not trials:
        db.execute("DELETE FROM runs WHERE id=?",(run,))
        return None
    picks=[]
    for _,code,rule,stats in sorted(best.values(),reverse=True):
        db.execute("UPDATE hypotheses SET shortlisted=1,status='holdout' WHERE run=? AND code=?",(run,code))
        picks.append(dict(code=code,rule=rule,stats=stats))
    # A freeze takes effect after the search finishes, never at the start of its input data.
    frozen=max(now,time.time())
    db.execute("UPDATE runs SET trials=?,summary=?,frozen=? WHERE id=?",(trials,canonical(picks),frozen,run))
    return run


def passes(stats,tests,run):
    # One-sided daily sign test, Bonferroni across the full search and summable across runs.
    return (stats["n"]>=20 and stats["days"]>=10 and stats["n"]>=.9*stats["hits"]
            and min(stats["stress3"],stats["delta"])>0
            and stats["p"]<=.05/(tests*run*(run+1)))


def validate(db,root,now):
    for run in db.execute("SELECT * FROM runs ORDER BY id").fetchall():
        for stage in ("holdout","forward"):
            start=run["frozen"]+DAY+(PERIOD if stage=="forward" else 0)
            end=start+PERIOD
            if now<end+300:
                continue
            pending=db.execute("SELECT * FROM hypotheses WHERE run=? AND status=?",
                               (run["id"],stage)).fetchall()
            if not pending:
                continue
            groups=enrich(db,root,start,end)
            for item in pending:
                rule=json.loads(item["rule"])
                rows=groups.get(tuple(rule["group"]),[])
                stats=measures([(t,expand(x),y) for t,x,y in rows],rule)
                status="rejected_"+stage
                if passes(stats,run["trials"]+8,run["id"]):
                    status="forward" if stage=="holdout" else "research_candidate"
                db.execute(f"UPDATE hypotheses SET {stage}=?,status=? WHERE run=? AND code=?",
                           (canonical(stats),status,run["id"],item["code"]))


ROLES={"gemini":"propose","groq":"challenge","cloudflare":"propose","openrouter":"challenge"}


def prompt(pick,role):
    rule=pick["rule"]
    stats=pick["stats"]
    names={}
    tests=[]
    for field,threshold,sign in rule["tests"]:
        if field.startswith(("lead_","decouple_")):
            field=names.setdefault(field,field.split("_")[0]+"_peer"+str(len(names)))
        tests.append([field,">" if sign>0 else "<",round(threshold,4)])
    if role=="propose":
        task="Propose a new testable FX rule by choosing one modification."
        labels=["ADD_LOW_SPREAD","ADD_MOMENTUM","ADD_REVERSAL","FLIP_SIDE","PASS"]
    else:
        task="Choose the strongest potential falsification of this exploratory FX rule."
        labels=["COST","SMALL_SAMPLE","SINGLE_DAY","SELECTION_BIAS","PASS"]
    message=canonical(dict(task=task+" Reply with one exact label only.",labels=labels,
        direction=["BUY","SELL"][rule["side"]],seconds=rule["group"][2],conditions=tests,
        aggregate={k:round(stats[k],4) for k in ("n","days","missing","net","stress2","stress3","delta")}))
    return message,labels


def review(runtime,db,run,groups):
    picks=json.loads(run["summary"])
    if not picks or time.time()-run["frozen"]>DAY-120:
        return
    pick=picks[0]
    futures=[]
    for name,role in ROLES.items():
        if db.execute("SELECT 1 FROM reviews WHERE run=? AND provider=?",(run["id"],name)).fetchone():
            continue
        try:
            model=panel.route(runtime.root,name,discovery=True)
        except (OSError,KeyError,TypeError,ValueError):
            continue
        message,labels=prompt(pick,role)
        obs=SimpleNamespace(origin=time.time(),id="discovery-"+str(run["id"])+"-"+pick["code"])
        job=panel.POOL.submit(panel.vote,runtime.root,runtime.journal,name,model,"discovery",
                              obs,message,labels,labels,"research")
        futures.append((job,name,role,obs,message))
    for job,name,role,obs,message in futures:
        job.result()
        with closing(readonly(runtime.root/"panel.sqlite3")) as audit:
            vote=audit.execute("""SELECT status,vote,model FROM votes WHERE provider=?
                AND layer='discovery' AND observation=?""",(name,obs.id)).fetchone()
        if not vote:
            continue
        answer=vote["vote"]
        detail=dict(model=vote["model"],answer=answer,status=vote["status"],parent=pick["code"],message=message)
        rule=json.loads(canonical(pick["rule"]))
        if answer and answer!="PASS" and time.time()<run["frozen"]+DAY:
            if groups is None:
                groups=enrich(db,runtime.root,run["cutoff"]-PERIOD,run["cutoff"])
            rows=[(t,expand(x),y) for t,x,y in groups.get(tuple(rule["group"]),[])]
            if role=="propose":
                rule["family"]="ai"
                if answer=="FLIP_SIDE":
                    rule["side"]=1-rule["side"]
                elif answer=="ADD_LOW_SPREAD":
                    rule["tests"].append(["spread",median(x["spread"] for t,x,y in rows),-1])
                else:
                    field="move_M15" if rule["group"][0]=="panel" else "return_M5"
                    sign=1 if rule["side"]==0 else -1
                    rule["tests"].append([field,0,sign if answer=="ADD_MOMENTUM" else -sign])
                stats=measures(rows,rule)
                code=digest(rule)
                detail["hypothesis"]=code
                admit=stats["n"]>=3 and stats["stress3"]>0 and stats["delta"]>0
                db.execute("INSERT OR IGNORE INTO hypotheses VALUES(?,?,?,?,?,NULL,NULL,?)",
                           (run["id"],code,canonical(rule),canonical(stats),int(admit),"holdout" if admit else "screened"))
                # AI suggestions may arrive after the initial freeze. Purge their entire first day.
            else:
                stats=pick["stats"]
                detail["counterevidence"]={
                    "COST":stats["stress3"]<=0,
                    "SMALL_SAMPLE":stats["n"]<20,
                    "SINGLE_DAY":stats["days"]<2,
                    "SELECTION_BIAS":not passes(stats,run["trials"],run["id"])}[answer]
        db.execute("INSERT INTO reviews VALUES(?,?,?,?)",(run["id"],name,role,canonical(detail)))


def refresh(runtime):
    root=runtime.root
    if not all((root/f).is_file() for f in ("currency.sqlite3","abstention.sqlite3")):
        return {"state":"waiting"}
    now=time.time()
    with closing(sqlite3.connect(root/"discovery.sqlite3",timeout=3)) as db:
        db.row_factory=sqlite3.Row
        db.executescript(SCHEMA)
        with db:
            load_samples(db,root,now)
        counts=dict(db.execute("SELECT stream,count(*) FROM samples GROUP BY stream"))
        latest=db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        groups=None
        if not latest or now-latest["frozen"]>=(DAY if latest["id"]==1 else 7*DAY):
            groups=enrich(db,root,now-PERIOD,now)
            with db:
                train(db,groups,now,time.time())
            latest=db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not latest:
            return dict(state="collecting",counts=counts)
        with db:
            validate(db,root,now)
        with db:
            review(runtime,db,latest,groups)
        reviews=[]
        for row in db.execute("SELECT * FROM reviews WHERE run=?",(latest["id"],)):
            info=json.loads(row["prompt"])
            reviews.append(dict(provider=row["provider"],role=row["role"],status=info["status"],
                                answer=info["answer"],counterevidence=info.get("counterevidence")))
        status=dict(db.execute("SELECT status,count(*) FROM hypotheses GROUP BY status"))
        choices=[dict(rule=json.loads(r["rule"]),stats=json.loads(r["training"]),status=r["status"])
                 for r in db.execute("""SELECT * FROM hypotheses WHERE run=? AND shortlisted=1
                    ORDER BY json_extract(training,'$.stress3') DESC""",(latest["id"],))]
        return dict(state="research",counts=counts,run=latest["id"],frozen=latest["frozen"],
                    trials=latest["trials"],status=status,choices=choices,reviews=reviews,execution=False)


def schedule(runtime):
    now=time.time()
    job=getattr(runtime,"discovery_job",None)
    if job and job.done():
        try:
            runtime.discovery_report=dict(job.result(),at=now)
        except Exception as exc:
            runtime.discovery_report=dict(state="error",error=type(exc).__name__)
        runtime.discovery_job=None
    if not getattr(runtime,"discovery_job",None) and now>=getattr(runtime,"next_discovery",0):
        runtime.next_discovery=now+300
        runtime.discovery_job=WORKER.submit(refresh,runtime)
    return getattr(runtime,"discovery_report",{"state":"collecting"})
