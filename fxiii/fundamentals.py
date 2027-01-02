"""Price-free public evidence -> one numeric interface for live and frozen observations."""
from hashlib import sha256
from statistics import mean, pstdev

from .contracts import finite, require
from .derived.universe import CURRENCIES
from .journal import canonical

VERSION = 1
PROMPT = 4
TF = ("m15","h1","h4","d1","w1")
SIGNED = ("policy","tightening","stance_change","policy_gap","growth","growth_delta","inflation",
          "jobs","consumption","trade","fiscal","risk_on","expectations","spillover","pressure",*TF)
UNIT = ("hike","cut","pivot","recession","geopolitics","politics","intervention","crisis",
        "uncertainty","conflict","importance","novelty","reliability","surprise","strength",
        *(f"{t}_{k}" for t in TF for k in ("confidence","uncertainty","reversal")))
MINUTES = ("delay_min","half_life_min","duration_min")
SCORES = SIGNED+UNIT+MINUTES
OBSERVED = ("published","received","official_fraction","next_event","policy_rate_pct","release_at",
            "actual","consensus","previous","surprise_raw","surprise_z","release_id")
DERIVED = ("delta","velocity","acceleration","run_hours","percentile","stability","agreement")
FIELDS = ("direction","confidence","calibrated",*SCORES,*OBSERVED,*DERIVED)
GAPS = ("policy_rate_pct","policy","growth","inflation","trade","tightening","pressure","velocity",*TF)
REAL, SIMULATED, ORACLE = 0,1,2
SIGN = {"UP":1,"DOWN":-1,"NEUTRAL":0,"UNKNOWN":None}

GUIDE = (" scoresは根拠のある項目のみ key:整数 の文字列配列。未知は省略。"
         "符号付-100～100（正は強い・増加・タカ派・通貨上昇） "+",".join(SIGNED)+
         "。0～100 "+",".join(UNIT)+"。時間は分 "+",".join(MINUTES)+
         "。m15,h1,h4,d1,w1 は各期間の方向圧力。h4とpressure、重要度、リスク優先。"
         "各通貨最大5項目。推定確率は未較正。根拠のない埋め合わせ禁止。")


def parse(scores):
    require(isinstance(scores,list) and len(scores)<=10,"scores")
    result = {}
    for code in scores:
        require(isinstance(code,str) and code.count(":")==1,"score_format")
        key,raw = code.split(":")
        require(key in SCORES and key not in result and len(raw)<=6 and raw.isascii() and raw.removeprefix("-").isdigit(),"score_key")
        v = int(raw)
        if key in MINUTES:
            require((0 if key=="delay_min" else 1)<=v<=43200,"duration")
            result[key]=v
        else:
            require((-100 if key in SIGNED else 0)<=v<=100,"score_range")
            result[key]=v/100
    if "hike" in result and "cut" in result:
        require(result["hike"]+result["cut"]<=1,"probabilities")
    return result


def leg(**values):
    require(set(values)<=set(FIELDS),"unexpected_feature")
    return {k:values.get(k) for k in FIELDS}


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def signal(x):
    return x["pressure"] if x["pressure"] is not None else x["direction"]


def dynamics(x, currency, at, past):
    value = signal(x)
    if value is None:
        return
    history = []
    for r in reversed(past):
        prev = r["legs"][currency]
        if signal(prev) is None or (history[-1][0] if history else at)-r["at"]>14400:
            break
        history.append((r["at"],prev))
    if history:
        when,p = history[0]
        hours = (at-when)/3600
        x["delta"]=value-signal(p)
        x["velocity"]=x["delta"]/hours
        if p["velocity"] is not None:
            x["acceleration"]=(x["velocity"]-p["velocity"])/hours
        same = (signal(p)>0)==(value>0) and (signal(p)<0)==(value<0)
        x["run_hours"]=(p["run_hours"] or 0)+hours if same else 0.
        values=[signal(v) for _,v in history]
        if len(values)>=4:
            x["percentile"]=mean((int(v<value)+int(v<=value))/2 for v in values)
            x["stability"]=1-pstdev(values+[value])
    votes=[x[t] for t in TF if x[t] is not None]
    if len(votes)>1:
        x["agreement"]=mean((v>0)==(value>0) and (v<0)==(value<0) for v in votes)


def project(record, past=()):
    """Preserve raw text in the source DB only. Numeric projections contain no headlines."""
    data = record["inputs"]
    at = record["at"]
    require(all(r["at"]<data["as_of"] for r in past) and
            all(a["at"]<b["at"] for a,b in zip(past,past[1:])),"history_order")
    legs = {}
    for c,row in record["assessment"]["currencies"].items():
        d = SIGN[row["bias"]]
        x = leg(direction=d,confidence=row["confidence"] if d is not None else None,
                **parse(row.get("scores",[])))
        items=[data["headlines"][i] for i in row["citations"] if c in data["headlines"][i]["currencies"]]
        if items:
            x.update(published=max(r["published"] for r in items),received=max(r["observed"] for r in items),
                     official_fraction=mean(int(r["official"]) for r in items))
        if c in ("USD","EUR"):
            from .central_bank import CURRENCY
            x["next_event"]=min((r["scheduled"] for r in data["calendar"] or []
                                 if CURRENCY.get(r.get("source","BLS"))==c and r["scheduled"]>at),default=None)
        releases=sorted((r for r in data["releases"] if r["currency"]==c),key=lambda r:r["published"])
        for r in releases:
            if r["indicator"].casefold() in ("policy rate","policy_rate","政策金利") and r["unit"] in ("%","pct"):
                x["policy_rate_pct"]=r["actual"]
        if releases:
            r=releases[-1]
            ident=int(digest([c,r["indicator"],r["unit"]])[:12],16)
            surprise=None if r["consensus"] is None else r["actual"]-r["consensus"]
            x.update(release_id=ident,release_at=r["published"],actual=r["actual"],
                     consensus=r["consensus"],previous=r["previous"],surprise_raw=surprise)
            values={v["release_at"]:v["surprise_raw"] for prev in past for v in [prev["legs"][c]]
                    if v["release_id"]==ident and v["release_at"]<r["published"] and v["surprise_raw"] is not None}
            if surprise is not None and len(values)>=5 and pstdev(values.values())>0:
                x["surprise_z"]=(surprise-mean(values.values()))/pstdev(values.values())
        dynamics(x,c,at,past)
        legs[c]=x
    return dict(version=VERSION,origin=REAL,id=record["id"],as_of=data["as_of"],at=at,
                valid_until=record["valid_until"],legs=legs,
                model_id=int(digest(record["model"])[:12],16),prompt=record.get("prompt_version",1))


def snapshot(record):
    if "numeric_legs" not in record:
        return project(record)
    return dict(version=VERSION,origin=REAL,id=record["id"],as_of=record["as_of"],at=record["at"],
                valid_until=record["valid_until"],legs=record["numeric_legs"],
                model_id=int(digest(record["model"])[:12],16),prompt=record["prompt_version"])


def pair(row,symbol,now):
    if row is None or not row["at"]<=now<row["valid_until"]:
        return None
    a,b=symbol[:3],symbol[3:]
    x,y=row["legs"][a],row["legs"][b]
    gaps={k:x[k]-y[k] if x[k] is not None and y[k] is not None else None for k in GAPS}
    return dict(row,legs={a:x,b:y},symbol=symbol,gaps=gaps)


def validate(m,symbol,now,*,offline=False):
    require(set(m)=={"version","origin","id","as_of","at","valid_until","legs","model_id","prompt","symbol","gaps"}
            and m["version"]==VERSION and type(m["origin"]) is int and m["origin"] in (REAL,SIMULATED,ORACLE)
            and (offline or m["origin"]==REAL) and m["symbol"]==symbol and set(m["legs"])=={symbol[:3],symbol[3:]}
            and isinstance(m["id"],str) and m["id"].startswith("macro:") and len(m["id"])==70
            and all(ch in "0123456789abcdef" for ch in m["id"][6:])
            and all(finite(m[k]) for k in ("at","as_of","valid_until","model_id","prompt"))
            and m["as_of"]<=m["at"]<=now<m["valid_until"]<=m["at"]+7200,"macro_contract")
    for x in m["legs"].values():
        require(set(x)==set(FIELDS) and all(v is None or finite(v) for v in x.values()),"numeric_only")
        require(all(x[k] is None or -1<=x[k]<=1 for k in SIGNED)
                and all(x[k] is None or 0<=x[k]<=1 for k in (*UNIT,"confidence","calibrated","official_fraction"))
                and all(x[k] is None or 0<=x[k]<=43200 for k in MINUTES)
                and all(x[k] is None or x[k]>0 for k in ("duration_min","half_life_min"))
                and (x["hike"] or 0)+(x["cut"] or 0)<=1
                and x["direction"] in (-1,0,1,None),"macro_bounds")
        require(all(x[k] is None or x[k]<=m["as_of"] for k in ("published","received","release_at")),
                "future_material")
    require(pair(m,symbol,now)["gaps"]==m["gaps"],"macro_gaps")


def evaluate(m,symbol,now,*,offline=False):
    """Common L2 feature transform. None means unknown, never a directional vote."""
    if m is None:
        return None
    validate(m,symbol,now,offline=offline)
    values=[]
    risks=[]
    for c in (symbol[:3],symbol[3:]):
        x=m["legs"][c]
        if x["direction"] is None or x["confidence"] is None:
            return None
        age=(now-(x["published"] if x["published"] is not None else m["at"]))/60
        delay=x["delay_min"] or 0
        if age<delay or (x["duration_min"] is not None and age>=x["duration_min"]):
            return None
        freshness=(m["valid_until"]-now)/(m["valid_until"]-m["at"])
        if x["half_life_min"]:
            freshness*=2**(-(age-delay)/x["half_life_min"])
        confidence=x["calibrated"] if x["calibrated"] is not None else x["confidence"]
        estimates=[(signal(x),1.)]
        for k,w in (("h4",.6),("h1",.15),("d1",.25),("w1",.1),
                    ("policy",.2),("growth",.1),("expectations",.1),("stance_change",.1)):
            if x[k] is not None:
                estimates.append((x[k],w))
        direction=sum(v*w for v,w in estimates)/sum(w for v,w in estimates)
        if x["velocity"] is not None:
            direction=max(-1,min(1,direction+.1*max(-1,min(1,x["velocity"]))))
        values.append(direction*confidence*freshness*(1-(x["uncertainty"] or 0)))
        risks.extend(x[k] for k in ("pivot","importance","crisis","intervention","geopolitics","conflict")
                     if x[k] is not None)
        if x["next_event"] is not None and 0<=x["next_event"]-now<=1800:
            risks.append(1.)
    return dict(pressure=(values[0]-values[1])/2,risk=max(risks,default=None))
