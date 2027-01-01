"""Offline study catalog. Dimensions are indexed independently, never expanded into trades."""
import csv
import io
import json
import math
import zipfile
from datetime import date
from pathlib import Path

from . import macro_lab, macro_replay, fundamentals, linked_market, mt4_bars as mt
from .mesh import core, search
from .dynamic_l2 import digest_file
from .contracts import require

AREAS = dict(XM="EUR",GB="GBP",AU="AUD",NZ="NZD",US="USD",CA="CAD",CH="CHF",MX="MXN",JP="JPY")
HORIZONS = (1,5,15,60,240,720,1440,4320,10080,43200)
PHASES = ("before2010","2010-15","2016-21","2022+")
BOUNDARIES = tuple(mt.period_range(k)[0] for k in ("201001","201601","202201"))
EVENTS = ("neither","peak","bottom","both")
BIS = "https://data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip"


def write(path, obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=1)


def catalog():
    axes = {k:list(v) for k,(_,v) in core.LAYERS.items()}
    return dict(mesh_axes=axes,mesh_size=math.prod(map(len,axes.values())),
                macro_axes=macro_lab.AXES,macro_size=macro_lab.TOTAL,
                technical=linked_market.FAMILIES,frames=mt.SECONDS,horizons_min=HORIZONS,
                periods=PHASES,events=EVENTS,missing=255,
                macro_source="simulated",bis_source=BIS,
                note="Mixed radix, first axis fastest. Definitions only. No inferred availability.",
                execution=False,dispatch=False,promotable=False)


def coordinates(mesh_id, macro_id):
    require(type(mesh_id) is int and 0<=mesh_id<catalog()["mesh_size"],"mesh_id")
    return search.unpack(mesh_id,catalog()["mesh_axes"]),macro_lab.levels(macro_id)


def rates(lines):
    out = {s:{} for s in AREAS.values()}
    for row in csv.reader(lines):
        if not row[3].startswith("D:") or row[4][:2] not in AREAS or not row[6]:
            continue
        require(row[7].startswith("368:") and row[8].startswith("0:"),"rate_units")
        d = (date.fromisoformat(row[5])-date(1970,1,1)).days
        series = out[AREAS[row[4][:2]]]
        v = None if row[6]=="NaN" and row[15].startswith("M:") else float(row[6])
        require(v is None or math.isfinite(v),"rate_nonfinite")
        require(d not in series,"rate_duplicate")
        series[d] = v
    return out


def catalog_files(root, dest, meta):
    import numpy as np
    path = root/"CBPOL.zip"
    require(digest_file(path)==meta["bis"],"bis_digest")
    with zipfile.ZipFile(path) as z, z.open("WS_CBPOL_csv_flat.csv") as f:
        raw = rates(io.TextIOWrapper(f,encoding="utf-8-sig"))
    require(all(raw.values()),"coverage")
    write(dest/"policy.json",raw)
    write(dest/"catalog.json",catalog())
    # Keep the exact grid levels compressed as integral offsets. Recover via levels(id).
    x = np.arange(macro_lab.TOTAL,dtype="i4")
    grid = np.empty((len(x),len(macro_lab.AXES)),dtype="u1")
    for j,n in enumerate(macro_lab.AXES.values()):
        x,grid[:,j] = np.divmod(x,n)
    np.save(dest/"simulated.npy",grid,allow_pickle=False)
    timeline = macro_replay.load(root,meta["macro"])
    require(all(r.get("origin")==fundamentals.REAL for r in timeline.rows),"non_real")
    write(dest/"actual.json",timeline.rows)
    return len(timeline.rows)


def actual(timeline, pair, utc):
    row = timeline.at(utc)
    if not row:
        return None
    require(row["origin"]==fundamentals.REAL,"non_real")
    m = fundamentals.pair(row,pair,utc)
    values = fundamentals.evaluate(m,pair,utc)
    return dict(record=row["id"],issued=row["at"],expires=row["valid_until"],
                known=values is not None,features=values)


def phi(n00,n01,n10,n11):
    den = (n00+n01)*(n10+n11)*(n00+n10)*(n01+n11)
    return (n00*n11-n01*n10)/math.sqrt(den) if den else None


def verify(dest):
    state = json.loads((dest/"manifest.json").read_bytes())
    for name,digest in state["outputs"].items():
        require(digest_file(dest/name)==digest,"output_digest")
    require(not any(state[k] for k in ("execution","dispatch","promotable")),"not_research")
    return state
