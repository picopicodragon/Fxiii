"""Optional independent, reduced-input votes. No dispatch or paid fallback."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from http.client import HTTPSConnection
import json
import os
import re
import sqlite3
import time

from .contracts import finite, require
from .journal import canonical

# host, path, credential, local rolling 24h ceiling (both layers combined)
ROUTES = {
    "groq": ("api.groq.com", "/openai/v1/chat/completions", "GROQ_API_KEY", 24),
    "gemini": ("generativelanguage.googleapis.com", "/v1beta/openai/chat/completions", "GEMINI_API_KEY", 10),
    "cloudflare": ("api.cloudflare.com", "/client/v4/accounts/{}/ai/v1/chat/completions", "CLOUDFLARE_API_TOKEN", 20),
    "openrouter": ("openrouter.ai", "/api/v1/chat/completions", "OPENROUTER_API_KEY", 20),
}
SCOPE = "anonymous-returns-and-option-statistics-v1"
DISCOVERY_SCOPE = "anonymous-discovery-aggregates-v1"
POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="comparison")


def route(root, name, *, discovery=False):
    config = json.loads((root / "panel.local.json").read_text(encoding="utf-8-sig"))
    prefix = "FXII_" + name.upper() + "_"
    if discovery:
        require(config.get("discovery_scope")==DISCOVERY_SCOPE,"discovery_disabled")
    model = os.getenv(prefix + "MODEL", "")
    require(not (root/"forward.stop").exists()
            and config["scope"] == SCOPE and config["free_only_verified"] is True
            and config["approved_models"][name] == model
            and re.fullmatch(r"[@a-zA-Z0-9.:/_-]{1,120}", model)
            and os.getenv(prefix + "FREE_VERIFIED") == "1"
            and os.getenv(prefix + "PAUSED", "0") == "0"
            and os.getenv(prefix + "SYNTHETIC_ONLY", "0") == "0", "route_disabled")
    if name == "openrouter":
        require(model.endswith(":free") and re.fullmatch("[a-z0-9-]+(?:/[a-z0-9-]+)?", os.getenv(prefix+"ROUTE", "")),
                "free_route_required")
        require(config["openrouter_route"] == os.environ[prefix+"ROUTE"], "route_changed")
    if name == "cloudflare":
        require(re.fullmatch("[a-fA-F0-9]{32}", os.getenv("CLOUDFLARE_ACCOUNT_ID", "")), "missing_account")
    require(os.getenv(ROUTES[name][2]), "missing_key")
    return model


def compact(layer, data):
    if layer in ("L1","L3"):
        frames = {r["facts"]["frame"]: round(r["facts"]["return_20_bp"], 4)
                  for r in data.values() if r["facts"].get("frame") in ("M1","M5","M15","W1","H1","H4","D1")
                  and finite(r["facts"].get("return_20_bp"))}
        require(frames, "missing_frames")
        return {"returns_20_bars_bp": frames}, ["BUY","SELL","NEUTRAL","UNKNOWN"]
    require(layer == "L2" and data["outlook"]["direction"] in ("BUY","SELL","NEUTRAL"), "direction")
    options = []
    for opt in data["options"]:
        require(opt["side"] in ("BUY","SELL") and finite(opt["horizon_seconds"]), "option")
        stats = opt["contextual_validation"]
        options.append({"id": str(len(options)), "side": opt["side"], "seconds": opt["horizon_seconds"],
                        **{k:stats[k] for k in ("closed","policy_ev","policy_stress3","lcb")
                           if finite(stats.get(k))}})
    require(options, "no_options")
    return {"direction":data["outlook"]["direction"], "options":options}, ["PASS"]+[o["id"] for o in options]


def request(name, model, message):
    host, path, key, _ = ROUTES[name]
    body = {"model":model, "messages":[{"role":"user","content":message}], "max_tokens":500}
    if name=="gemini" and model=="gemini-4-hydrogen":
        body["reasoning_effort"] = "low"
    if name == "cloudflare":
        path = path.format(os.environ["CLOUDFLARE_ACCOUNT_ID"])
    if name == "openrouter":
        if model=="z-ai/glm-5.3:free":
            body["reasoning"] = {"effort":"low"}
        body["provider"] = {"only":[os.environ["FXII_OPENROUTER_ROUTE"]], "allow_fallbacks":False,
                            "data_collection":"deny", "max_price":{"prompt":0,"completion":0}}
    with closing(HTTPSConnection(host, timeout=12)) as conn:
        conn.request("POST", path, canonical(body).encode(), {"Content-Type":"application/json",
                                                             "Authorization":"Bearer "+os.environ[key]})
        res = conn.getresponse()
        require(res.status == 200, "http_"+str(res.status))
        raw = res.read(65537)
        require(len(raw) <= 65536, "oversize")
        result = json.loads(raw)
    choices = result["choices"]
    require(len(choices)==1 and choices[0]["finish_reason"]=="stop", "incomplete")
    return choices[0]["message"]["content"].strip(), result.get("usage",{}).get("total_tokens")


def vote(root, journal, name, model, layer, obs, message, labels, identities, primary, transport=request):
    with closing(sqlite3.connect(root / "panel.sqlite3", timeout=2)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS votes(
            provider TEXT, model TEXT, layer TEXT, observation TEXT, started REAL, input_hash TEXT,
            primary_vote TEXT, vote TEXT, status TEXT, elapsed REAL, tokens INTEGER,
            PRIMARY KEY(provider,layer,observation))""")
        db.execute("""CREATE TABLE IF NOT EXISTS completions(
            provider TEXT, layer TEXT, observation TEXT, symbol TEXT, completed REAL,
            PRIMARY KEY(provider,layer,observation))""")
        db.execute("CREATE INDEX IF NOT EXISTS completed_at ON completions(completed)")
        now = time.time()
        with db:
            db.execute("BEGIN IMMEDIATE")
            count,last,failed = db.execute("""SELECT count(*),max(CASE WHEN layer=? AND model=? THEN started END),
                max(CASE WHEN model=? AND status LIKE 'failed%' THEN started END) FROM votes
                WHERE provider=? AND started>?""", (layer,model,model,name,now-86400)).fetchone()
            # Reserve half of the quota for each layer, including failed attempts.
            used = db.execute("SELECT count(*) FROM votes WHERE provider=? AND layer=? AND started>?",
                              (name,layer,now-86400)).fetchone()[0]
            cap = min(ROUTES[name][3], int(os.environ["FXII_"+name.upper()+"_DAY_CALLS"]))
            spacing = max(90, 86400 // max(1, cap//2))
            recent = db.execute("SELECT count(*) FROM votes WHERE provider=? AND started>?",
                                (name,now-90)).fetchone()[0]
            if recent>=min(1 if name=="openrouter" else 2,int(os.environ["FXII_"+name.upper()+"_MINUTE_CALLS"])):
                return
            if layer=="discovery":
                spacing=86400
            if (count>=cap or used>=cap//2 or (last and now-last<spacing) or (failed and now-failed<3600)
                    or journal.emergency() or not 0<=now-obs.origin<=120):
                return
            db.execute("INSERT INTO votes VALUES(?,?,?,?,?,?,?,NULL,'pending',NULL,NULL)",
                       (name,model,layer,obs.id,now,sha256(message.encode()).hexdigest(),primary))
        status, choice, tokens = "failed", None, None
        try:
            require(route(root,name,discovery=layer=="discovery")==model and not journal.emergency(), "paused")
            answer, total = transport(name,model,message)
            require(answer in labels, "invalid_vote")
            tokens = total if type(total) is int and 0<=total<1000000 else None
            if time.time()<=obs.origin+120 and not journal.emergency():
                choice, status = identities[labels.index(answer)], "valid"
            else:
                status = "expired"
        except ValueError as exc:
            if re.fullmatch("http_[0-9]{3}|incomplete|oversize",str(exc)):
                status = "failed_"+str(exc)
        except Exception:
            pass  # Never persist raw response, HTTP details or secrets.
        with db:
            finished = time.time()
            if layer=="L3" and status=="valid" and finished>=now and finished<=obs.origin+120:
                db.execute("INSERT INTO completions VALUES(?,?,?,?,?)",
                           (name,layer,obs.id,obs.symbol,finished))
            db.execute("""UPDATE votes SET status=?,vote=?,elapsed=?,tokens=?
                WHERE provider=? AND layer=? AND observation=?""",
                (status,choice,time.time()-now,tokens,name,layer,obs.id))


def submit(provider, layer, obs, data, primary):
    """Run only after primary validation. Workers never change the primary result."""
    try:
        root = provider.root
        if not (root / "panel.local.json").is_file():
            return
        inputs, labels = compact(layer,data)
        identities = labels if layer in ("L1","L3") else ["PASS"]+[o["option_id"] for o in data["options"]]
        message = canonical({"task":"Estimate FX direction or choose best supported option. "
                             "Abstain if uncertain. Reply with one exact label only.",
                             "labels":labels, "input":inputs})
        require(len(message.encode())<=3500 and primary in identities, "invalid_input")
        for name in ROUTES:
            try:
                model = route(root,name)
                POOL.submit(vote,root,provider.journal,name,model,layer,obs,message,labels,identities,primary)
            except Exception:
                continue
    except Exception:
        return


def report(root):
    result = {}
    for name in ROUTES:
        try:
            route(root,name)
            result[name] = "configured"
        except Exception:
            result[name] = "disabled"
    path = root/"panel.sqlite3"
    rows = []
    if path.is_file():
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=0.1)) as db:
            db.row_factory = sqlite3.Row
            rows = [dict(r) for r in db.execute("""SELECT provider,model,layer,status,count(*) AS n,
                    sum(vote=primary_vote) AS agreements, sum(tokens) AS reported_tokens
                    FROM votes WHERE started>? GROUP BY provider,model,layer,status""",(time.time()-86400,))]
    return {"routes":result,"last_24h":rows}
