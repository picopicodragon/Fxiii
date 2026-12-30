"""Interactive selection and cumulative metrics for independent search seeds."""
from pathlib import Path
import json

DEFAULT_RUNS=20


def choose_runs(value=None):
    if value is not None:
        if type(value) is not int or value<0:
            raise ValueError("runs")
        return value
    while True:
        try:
            raw=input(f"戦略探索を何回実施しますか？ [Enter={DEFAULT_RUNS}回、0=探索なし] ").strip()
        except EOFError:
            raise SystemExit("回数未指定。無人実行は --runs で回数を指定してください。") from None
        if not raw:
            return DEFAULT_RUNS
        if raw.isascii() and raw.isdecimal():
            try:
                return int(raw)
            except ValueError:
                pass
        print("0以上の整数を入力してください。")


class Curve:
    def __init__(self):
        self.tried=set()
        self.hits=set()
        self.rows=[]

    def add(self,seed,folder,report):
        # Blind audit candidates must not inflate discovery coverage.
        lock=json.loads((Path(folder)/"locked.json").read_text(encoding="utf-8"))
        ids={int(i) for i in lock["proposals"]}
        found=set(report["hit_ids"])
        if len(ids)!=report["unique"] or not found<=ids or len(found)!=report["hits"]:
            raise ValueError("inconsistent_search")
        new=len(found-self.hits)
        self.tried.update(ids)
        self.hits.update(found)
        ref=report["reference"]
        total=ref["promising"] if ref is not None else None
        self.rows.append(dict(run=len(self.rows)+1,seed=seed,hits=len(found),new_hits=new,
            cumulative_hits=len(self.hits),distinct_configs=len(self.tried),
            cumulative_recall=len(self.hits)/total if total else None,
            remaining_hits=total-len(self.hits) if total is not None else None))
