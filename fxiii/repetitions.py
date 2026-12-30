"""Interactive selection and cumulative metrics for coordinated search seeds."""
from pathlib import Path
import json
import sys

DEFAULT_RUNS=36


def message(stream,japanese,english):
    try:
        japanese.encode(getattr(stream,"encoding",None) or "ascii")
    except UnicodeEncodeError:
        return english
    return japanese


def choose_runs(value=None):
    if value is not None:
        if type(value) is not int or value<0:
            raise ValueError("runs")
        return value
    while True:
        try:
            raw=input(message(sys.stdout,
                f"戦略探索を何回実施しますか？ [Enter={DEFAULT_RUNS}回、0=探索なし] ",
                f"Search runs [Enter={DEFAULT_RUNS}, 0=skip]: ")).strip()
        except EOFError:
            raise SystemExit(message(sys.stderr,"回数未指定。無人実行は --runs で回数を指定してください。",
                                     "Specify --runs for unattended execution.")) from None
        if not raw:
            return DEFAULT_RUNS
        if raw.isascii() and raw.isdecimal():
            try:
                return int(raw)
            except ValueError:
                pass
        print(message(sys.stdout,"0以上の整数を入力してください。","Enter a nonnegative integer."))


class Curve:
    def __init__(self):
        self.tried=set()
        self.hits=set()
        self.rows=[]
        self.random_hits=0
        self.additional=set()

    def add(self,seed,folder,report):
        # Blind audit candidates must not inflate discovery coverage.
        lock=json.loads((Path(folder)/"locked.json").read_text(encoding="utf-8"))
        ids={int(i) for i in lock["proposals"]}
        found=set(report["hit_ids"])
        if len(ids)!=report["unique"] or not found<=ids or len(found)!=report["hits"]:
            raise ValueError("inconsistent_search")
        if ids & self.tried:
            raise ValueError("repeated_config")
        self.random_hits+=report["random_hits"]
        self.additional.update(report["control_hit_ids"])
        self.additional.update(report["audit_hit_ids"])
        new=len(found-self.hits)
        self.tried.update(ids)
        self.hits.update(found)
        ref=report["reference"]
        total=ref["promising"] if ref is not None else None
        self.rows.append(dict(run=len(self.rows)+1,seed=seed,hits=len(found),new_hits=new,
            random_hits=report["random_hits"],cumulative_random_hits=self.random_hits,
            advantage=len(self.hits)-self.random_hits,
            remaining_configs=report["space"]-len(self.tried),
            coverage=len(self.tried)/report["space"],
            additional_hits=len(self.additional-self.hits),
            cumulative_hits=len(self.hits),distinct_configs=len(self.tried),
            cumulative_recall=len(self.hits)/total if total else None,
            remaining_hits=total-len(self.hits) if total is not None else None))
