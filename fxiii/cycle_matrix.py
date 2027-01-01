"""Read-only, bounded-memory contrasts on verified joint-1 observations."""
import numpy as np

from .contracts import require
from .dynamic_l2 import digest_file
from .joint_catalog import BOUNDARIES
from .mt4_bars import SECONDS

DAY = 86400


def read_frames(root, manifest, spec, symbol):
    frames = {spec["frame"]} | {x["frame"] for x in spec["signal"] + spec["given"]}
    result = {}
    for frame in sorted(frames):
        prefix = f"{spec['source']}_{symbol}_{frame}"
        arrays = []
        for suffix in (".bars.npy", ".events.npy"):
            name = prefix + suffix
            path = root/name
            require(name in manifest["outputs"] and digest_file(path) == manifest["outputs"][name],
                    "changed_series")
            arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
        bars, flags = arrays
        require(len(bars) and flags.shape == (len(bars), 3), "series_alignment")
        result[frame] = (bars, flags)
    return result


def quality(bars, frame, ix, source):
    minutes = 7200 if frame == "W1" else SECONDS[frame]//60
    return (bars["n"][ix] >= max(1, minutes-5)) if source != "R" else np.ones(len(ix),bool)


def feature(frames, item, now, source, start):
    """Locate the last closed bar. Do not read the eventual enclosing candle."""
    tf, kind, lag, limit = (item[k] for k in ("frame","kind","lag","threshold"))
    a, z = frames[tf]
    sec = SECONDS[tf]
    last = np.searchsorted(a["t"], now-sec, side="right")-1
    idx = last-lag
    valid = (idx >= 2) & (now-a["t"][last.clip(min=0)] < 2*sec)
    j = idx.clip(min=0)
    valid &= a["t"][(j-2).clip(min=0)] >= start
    for offset in range(-2, lag+1):
        k = (j+offset).clip(0,len(a)-1)
        valid &= quality(a,tf,k,source)
        if offset > -2:
            valid &= z[k,0] < 4
    before = (j-1).clip(min=0)
    if kind in ("peak","trough"):
        hit = z[j,1] == (1 if kind == "peak" else 2)
    elif kind in ("high","low"):
        hit = (z[j,0] & (1 if kind == "high" else 2)) != 0
    elif kind in ("up","down"):
        change = a["c"][j]-a["c"][before]
        hit = (change > 0) if kind == "up" else (change < 0)
    elif kind == "stall":
        # Decrease in absolute candle-body movement per tick.
        def speed(k):
            return abs(np.log(a["c"][k]/a["o"][k]))/a["v"][k]
        hit = speed(j) < limit*speed(before)
    else:
        ratio = a["v"][j]/a["v"][before]
        hit = ratio >= limit if kind == "surge" else ratio <= limit
    return valid, hit


def matched(keys, signal, values):
    """Standardize controls to the observed stratum mix, omitting unmatched strata."""
    n = np.bincount(keys)
    cases = np.bincount(keys[signal], minlength=len(n))
    refs = n-cases
    keep = (cases > 0) & (refs > 0)
    if not keep.any():
        return None
    sums = np.bincount(keys[signal], weights=values[signal], minlength=len(n))
    controls = np.bincount(keys[~signal], weights=values[~signal], minlength=len(n))
    return dict(events=int(cases[keep].sum()), controls=int(refs[keep].sum()),
                treated_sum=float(sums[keep].sum()),
                expected_sum=float((cases[keep]*controls[keep]/refs[keep]).sum()))


def quarter(frames, spec, ix, start):
    tf, src, h = spec["frame"], spec["source"], spec["horizon"]
    a,z = frames[tf]
    t = a["t"][ix]
    now = t + SECONDS[tf]
    known = np.ones(len(ix),bool)
    for offset in range(-2,h+1):
        k = ix+offset
        known &= quality(a,tf,k,src)
        if offset >= 0:
            known &= z[k,0] < 4
    if spec["bands"]:
        known &= np.isin(z[ix,2], spec["bands"])
    if spec["inside"]:
        known &= now % SECONDS[spec["inside"]] != 0
    signal = np.ones(len(ix),bool)
    for group in ("given", "signal"):
        for item in spec[group]:
            valid, hit = feature(frames,item,now,src,start)
            known &= valid
            if group == "given":
                known &= hit
            else:
                signal &= hit
    if not known.any():
        return None
    j = ix[known]
    end = j+h
    kind = spec["outcome"]
    if kind in ("high","low"):
        flag = 1 if kind == "high" else 2
        values = 100.*((z[end,0] & flag) != 0)
    else:
        ret = np.log(a["c"][end]/a["c"][j])*10000
        if kind == "rise":
            values = 100.*(ret > 0)
        elif kind == "fall":
            values = 100.*(ret < 0)
        else:
            values = abs(ret) if kind == "move" else ret
    keys = np.zeros(len(j),dtype=int)
    if spec["match"] != "pair":
        keys = (now[known]//3600)%24
    if spec["match"] == "hour_range":
        for offset in (-2,-1,0):
            k = j+offset
            width = np.log(a["h"][k]/a["l"][k])*1e4
            keys = keys*8 + np.searchsorted([1,2,4,8,16,32,64], width)
    return matched(keys, signal[known], values)


def analyze(frames, spec):
    """One symbol per checkpoint. Splits use MT4 calendar quarter of bar start."""
    a,_ = frames[spec["frame"]]
    t = a["t"]
    rows = []
    bounds = t[[0,-1]].astype("datetime64[s]").astype("datetime64[M]").astype(int)//3
    for q in range(int(bounds[0]), int(bounds[1])+1):
        dates = np.array([3*q,3*q+3]).astype("datetime64[M]").astype("datetime64[s]").astype("i8")
        period = int(np.searchsorted(BOUNDARIES, dates[0], side="right"))
        if period not in spec["train"]+spec["check"]:
            continue
        lo,hi = np.searchsorted(t, dates)
        ix = np.arange(lo+2,hi-spec["horizon"])
        if len(ix):
            result = quarter(frames, spec, ix, dates[0])
            if result:
                rows.append(dict(quarter=q,period=period,**result))
    return rows
