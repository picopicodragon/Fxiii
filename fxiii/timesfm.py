"""Research only. One anonymous multi-series BigQuery job per interval."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPSConnection
import json
import os
import re
import sqlite3
import subprocess
import time
import uuid

from .ai_budget import Budget
from .contracts import finite, pair, require
from .journal import canonical

MODEL = "TimesFM 3.0"
LEGACY = "TimesFM 2.5"
DESTINATION = "https://bigquery.googleapis.com"
INTERVAL = 43200
MAX_AGE = 1800
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="timesfm")
SQL = """SELECT series, UNIX_SECONDS(forecast_timestamp) AS step_time,
forecast_value, ai_forecast_status FROM AI.FORECAST(
 (SELECT DIV(k,128) AS series, TIMESTAMP_SECONDS(3600*MOD(k,128)) AS ts, p AS price
  FROM UNNEST(@prices) AS p WITH OFFSET k),
 data_col=>'price',timestamp_col=>'ts',id_cols=>['series'],model=>'{model}',
 context_window=>128,horizon=>4,confidence_level=>0.90)"""


def approved(provider):
    data = json.loads((provider.root/"timesfm.local.json").read_text(encoding="utf-8-sig"))
    project = os.environ["GOOGLE_CLOUD_PROJECT_ID"]
    model = data["model"]
    require(model in (LEGACY, MODEL) and provider.cloud_enabled and data == dict(destination=DESTINATION, project=project, model=model, location="US",
                         scope="anonymous-H1-128", approved=True)
            and data["approved"] is True and re.fullmatch("[a-z][a-z0-9-]{4,28}[a-z0-9]", project)
            and not provider.journal.emergency() and not (provider.root/"forward.stop").exists()
            and provider.ledger.monthly_limit() is not None, "cloud_disabled")
    return project, model


def query(provider, project, prices, model):
    token = subprocess.run([r"C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd",
                            "auth","application-default","print-access-token","--quiet"],
                           check=True, timeout=20, capture_output=True, text=True).stdout.strip()
    require(token and approved(provider)==(project,model), "cloud_paused")
    body = dict(query=SQL.format(model=model), useLegacySql=False, useQueryCache=False, location="US",
                timeoutMs=45000, maximumBytesBilled=str(64*1024*1024), requestId=str(uuid.uuid4()),
                parameterMode="NAMED", queryParameters=[dict(name="prices",
                parameterType={"type":"ARRAY","arrayType":{"type":"FLOAT64"}},
                parameterValue={"arrayValues":[{"value":str(p)} for p in prices]})])
    with closing(HTTPSConnection("bigquery.googleapis.com", timeout=55)) as conn:
        conn.request("POST", "/bigquery/v2/projects/"+project+"/queries", canonical(body).encode(),
                     {"Authorization":"Bearer "+token, "Content-Type":"application/json"})
        res = conn.getresponse()
        require(res.status==200, "cloud_http_"+str(res.status))
        result = json.loads(res.read(131072))
    require(result["jobComplete"] is True and not result.get("errors") and not result.get("pageToken"),
            "incomplete_query")
    return [[field["v"] for field in row["f"]] for row in result["rows"]]


def predictions(rows, series, issued):
    values = {}
    for key, step, raw, error in rows:
        index = int(key)
        horizon = int(step)-127*3600
        value = float(raw)
        require(0<=index<len(series) and horizon in (3600,7200,10800,14400)
                and not error and finite(value) and value>0 and (index,horizon) not in values, "bad_prediction")
        symbol, origin, prices = series[index]
        require(origin<=issued<origin+3600, "expired_forecast")
        values[index,horizon] = (symbol,origin,issued,origin+horizon,prices[-1],value)
    require(len(values)==4*len(series), "partial_forecast")
    return list(values.values())


def run(provider, series, transport=query):
    limit = provider.ledger.monthly_limit()
    project, model = approved(provider)
    require(1<=len(series)<=4, "invalid_cloud_config")
    prices = []
    for symbol,origin,seq in series:
        require(pair(symbol) and 0<=time.time()-origin<MAX_AGE and len(seq)==128
                and all(finite(v) and v>0 for v in seq), "invalid_history")
        prices.extend(seq)
    # Fixed job reservation, no fabricated token consumption or bill settlement.
    policy = Budget(limit,provider.policy.max_calls_per_day,0,0,1,1,operation_daily_jpy=5)
    ident = provider.ledger.reserve("L3","bigquery_forecast",model,INTERVAL,policy,time.time(),1,
                                    fixed_job_jpy=2.5)
    status = "cloud_failed"
    try:
        rows = transport(provider,project,prices,model)
        values = predictions(rows,series,time.time())
        with closing(sqlite3.connect(provider.root/"timesfm.sqlite3")) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS forecasts(symbol TEXT, origin REAL,
                issued REAL, target REAL, base REAL, predicted REAL, actual REAL, job INTEGER,
                PRIMARY KEY(symbol,origin,target))""")
            if not has_model(db):
                db.execute("ALTER TABLE forecasts ADD COLUMN model TEXT NOT NULL DEFAULT 'TimesFM 2.5'")
            db.executemany("INSERT INTO forecasts VALUES(?,?,?,?,?,?,NULL,?,?)",
                           [(*row,ident,model) for row in values])
        status = "cloud_received"
    except (subprocess.SubprocessError, FileNotFoundError):
        status = "cloud_auth_unavailable"
    except ValueError as exc:
        if re.fullmatch("cloud_http_[0-9]{3}",str(exc)):
            status = str(exc)
        elif str(exc) in ("partial_forecast","bad_prediction","expired_forecast","incomplete_query"):
            status = "cloud_"+str(exc)
    finally:
        provider.ledger.finish(ident,policy,None,None,status)


def schedule(provider, peers):
    if not getattr(provider,"cloud_enabled",False):
        return
    try:
        if getattr(provider,"cloud_next",0)>time.time():
            return
        provider.cloud_next = time.time()+300
        if getattr(provider,"cloud_job",None) and not provider.cloud_job.done():
            return
        approved(provider)
        now = time.time()
        series = []
        actuals = []
        for symbol,frames in sorted(peers.items()):
            h = frames.get("H1")
            if not h:
                continue
            bars = h["bars"]
            actuals.extend((b["c"],symbol,b["t"]+3600-h["offset_seconds"]) for b in bars)
            if len(bars)>=128 and 0<=now-h["origin"]<MAX_AGE:
                series.append((symbol,h["origin"],[b["c"] for b in bars[-128:]]))
        path = provider.root/"timesfm.sqlite3"
        if path.is_file():
            with closing(sqlite3.connect(path,timeout=0.1)) as db, db:
                db.executemany("UPDATE forecasts SET actual=? WHERE symbol=? AND target=? AND actual IS NULL",
                               actuals)
        if series:
            with closing(provider.ledger.connect()) as db:
                last = db.execute("SELECT MAX(at) FROM ai_calls WHERE operation='bigquery_forecast'").fetchone()[0]
            if last is None or now-last>=INTERVAL:
                start=int(now//INTERVAL)*4%len(series)
                provider.cloud_job = POOL.submit(run,provider,(series[start:]+series[:start])[:4])
    except Exception:
        return  # Unavailable side research must never interrupt the market feed.


def has_model(db):
    return any(row[1]=="model" for row in db.execute("PRAGMA table_info(forecasts)"))


def report(provider):
    result = {"budget":"shared", "state":"disabled"}
    if getattr(provider,"cloud_enabled",False):
        try:
            _, result["model"] = approved(provider)
            result["state"] = "configured"
        except Exception:
            result["state"] = "paused"
    with closing(provider.ledger.connect()) as db:
        row = db.execute("SELECT at,status,model FROM ai_calls WHERE operation='bigquery_forecast' ORDER BY id DESC LIMIT 1").fetchone()
        if row:
            result["latest_job"] = dict(row)
    path = provider.root/"timesfm.sqlite3"
    if path.is_file():
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=0.1)) as db:
            db.row_factory = sqlite3.Row
            column = "model" if has_model(db) else "'TimesFM 2.5'"
            result["series"] = [dict(r) for r in db.execute(f"""SELECT {column} AS model,symbol,target-origin AS seconds,
                count(*) AS forecasts,count(actual) AS settled,
                avg(10000*abs(actual-predicted)/base) AS mae_bp,
                avg(10000*abs(actual-base)/base) AS unchanged_mae_bp
                FROM forecasts GROUP BY 1,2,3""")]
    return result
