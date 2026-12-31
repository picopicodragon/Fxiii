"""Replay a sealed generation of local research. No dispatch, promotion or automatic loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import linked_study as prev, swing_policy as policy, swing_replay as replay
from . import dynamic_l2 as d, hypothesis_lab as lab, codex_research as book, opportunity_replay as op

VERSION = "swing-1"
LABELS = {"2倍幅":"double", "中心幅":"scale", "連動追随":"flow"}


def bindings(items):
    if len(items) != 65:
        raise ValueError("proposal_count")
    arms = {}
    for i, item in enumerate(items, 1):
        p = item["design"]
        if not p["claim"].startswith(f"{i:02d}　"):
            raise ValueError("proposal_order")
        if i <= 5:
            if ("損切りと利確", "再参入", "中心足", "上位足", "出来高")[i-1] not in p["claim"]:
                raise ValueError("primary_design")
            continue
        name = prev.proposal_names()[i-6]
        if " "+name+" " not in p["layers"]["l1"]:
            raise ValueError("binding")
        arm, = [v for k, v in LABELS.items() if k in p["layers"]["l3"]]
        arms[name] = arm
    return arms


def plan(home, parent, batch):
    root = home/"linked"/lab.key(parent)
    data = prev.review(home, parent)
    cfg = book.read(root/"plan.json")
    proposals = lab.event(home, batch, "batch")
    if (cfg["version"] != prev.VERSION or cfg["source"] != proposals["source"]
            or cfg["hypotheses"] != prev.proposal_names()
            or max(cfg["months"]["validation"]) >= proposals["reserve_from"]):
        raise ValueError("lineage")
    prior = lab.event(home, cfg["batch"], "batch")["items"]
    arms = bindings(proposals["items"])
    if any(old["id"] not in new["design"]["parents"] for old, new in zip(prior, proposals["items"][5:])):
        raise ValueError("wrong_parent")
    code = sha256()
    for module in (prev, prev.market, prev.mt, prev.hv, prev.market.continuous, policy,
                   policy.lp, policy.lp.allocation, replay, replay.sm):
        code.update(Path(module.__file__).read_bytes())
    code.update(Path(__file__).read_bytes())
    base = {k: cfg[k] for k in ("months", "dataset", "volume", "fee", "switch", "initial", "embargo")}
    anchors = {k: v["cells"]["anchor"] for k, v in data["phases"].items()}
    return dict(**base, version=VERSION, parent=parent, batch=batch, code=code.hexdigest(),
                summary=d.digest_file(root/"result/summary.json"), arms=arms, anchors=anchors,
                center="H4", backup="H1", track=replay.sm.TRACK, **lab.SAFE)


def seal(home, parent, batch):
    raw = d.encode(plan(home, parent, batch))
    key = sha256(raw).hexdigest()
    root = home/"swing"/key
    root.mkdir(parents=True, exist_ok=True)
    path = root/"plan.json"
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    op.verify(path, key)
    return key


def run(home, key, workers):
    if not 1 <= workers <= 10:
        raise ValueError("workers")
    root = home/"swing"/lab.key(key)
    op.verify(root/"plan.json", key)
    cfg = book.read(root/"plan.json")
    if d.encode(plan(home, cfg["parent"], cfg["batch"])) != d.encode(cfg):
        raise ValueError("changed_input")
    dest = root/"result"
    if dest.exists():
        raise FileExistsError(dest)
    source = home/"linked"/cfg["parent"]/"result"
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        pairs = {}
        for p in prev.PHASES:
            (stage/p).mkdir()
            pairs[p] = sorted(f.name.split(".")[0] for f in (source/p).glob("*.paths.gz"))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(replay.replay, source, stage, p, s, cfg)
                    for p in reversed(prev.PHASES) for s in pairs[p]]
            for i, future in enumerate(as_completed(jobs), 1):
                phase, symbol, hours = future.result()
                print("paths", i, len(jobs), phase, symbol, hours, flush=True)
        data = {}
        model = None
        for p in prev.PHASES:
            out = policy.score(stage/p, pairs[p], cfg, p, model)
            a, b = out["stats"]["anchor"], cfg["anchors"][p]
            if a["n"] != b["n"] or a["wins"] != b["wins"] or abs(a["net"]-b["net"]) > 1e-4:
                raise ValueError("anchor_drift")
            data[p] = out
            if p == "training":
                model = policy.fit(stage/p, pairs[p])
                (stage/"model.json").write_bytes(d.encode(model))
            print("score", p, flush=True)
        files = {f.relative_to(stage).as_posix(): d.digest_file(f)
                 for f in sorted(stage.rglob("*")) if f.is_file()}
        (stage/"summary.json").write_bytes(d.encode(dict(plan=key, files=files, phases=data, **lab.SAFE)))
        stage.rename(dest)
    return dest


def review(home, key):
    root = home/"swing"/lab.key(key)
    op.verify(root/"plan.json", key)
    folder = root/"result"
    data = book.read(folder/"summary.json")
    if (data["plan"] != key or set(data["phases"]) != set(prev.PHASES)
            or any(obj[k] is not False for obj in (data, book.read(root/"plan.json")) for k in lab.SAFE)):
        raise ValueError("unsafe")
    files = {f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()}
    if set(data["files"]) != files-{"summary.json"} or "model.json" not in files:
        raise ValueError("missing")
    for name, digest in data["files"].items():
        op.verify(folder/name, digest)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parent")
    cli.add_argument("batch")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    home = d.c.HOME
    key = seal(home, args.parent, args.batch)
    print("sealed", key, flush=True)
    print(run(home, key, args.workers), flush=True)
    review(home, key)
    print("verified", key, flush=True)
