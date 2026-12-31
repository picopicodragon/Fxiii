"""Read only recorded L1 decisions. No inference from prices or later releases."""
from bisect import bisect_right
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from .contracts import require
from .layer_one import validate_record
from . import fundamentals as fund
from .journal import canonical


def freeze(home, path):
    if not path:
        return None
    path = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        rows = []
        for at,data in db.execute("SELECT at,data FROM forecasts ORDER BY at"):
            record = json.loads(data)
            validate_record(record)
            require(record["at"]==at,"record_time")
            rows.append(fund.snapshot(record))
    require(bool(rows),"empty_macro_archive")
    raw = canonical(rows).encode()
    key = sha256(raw).hexdigest()
    folder = home/"macro-snapshots"
    folder.mkdir(exist_ok=True)
    dest = folder/(key+".json")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(raw)
    require(dest.read_bytes()==raw,"macro_collision")
    return key


def load(home,key):
    if key is None:
        return Timeline([])
    require(len(key)==64 and all(c in "abcdef0123456789" for c in key),"macro_key")
    raw = (home/"macro-snapshots"/(key+".json")).read_bytes()
    require(sha256(raw).hexdigest()==key,"macro_snapshot")
    return Timeline(json.loads(raw))


class Timeline:
    def __init__(self, rows):
        self.rows = rows
        self.times = [x["at"] for x in rows]
        require(all(a<b for a,b in zip(self.times,self.times[1:])),"macro_order")

    def at(self, now):
        i = bisect_right(self.times, now)-1
        if i>=0:
            row=self.rows[i]
            if now<row.get("valid_until",row.get("until")):
                return row
        return None


def contrast(record, symbol, now):
    """L2 research hypothesis. Require both currencies and discount old evidence."""
    if record and "version" in record:
        value=fund.evaluate(fund.pair(record,symbol,now),symbol,now,offline=True)
        return None if value is None else value["pressure"]
    if not record or not record["at"]<=now<record["until"]:
        return None
    a,b = (record["legs"][k] for k in (symbol[:3],symbol[3:]))
    if "UNKNOWN" in (a[0],b[0]):
        return None
    sign = {"UP":1,"DOWN":-1,"NEUTRAL":0}
    freshness = (record["until"]-now)/(record["until"]-record["at"])
    return (sign[a[0]]*a[1]-sign[b[0]]*b[1])*.5*freshness
