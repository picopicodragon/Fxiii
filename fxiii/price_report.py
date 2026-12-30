"""Stream exhaustive price results without loading all months into memory."""
from collections import Counter
from contextlib import ExitStack
import csv
import heapq
import json
from pathlib import Path
import tempfile

from . import coverage as c
from .fast_price import GRID, TOTAL, RECORD, verified, VERSION


def metrics(records,monthly):
    first=last=stress=observed=dd=0.
    fills=missing=clean=active=positive=0
    for period,(net,shock,drawdown,_,_,known,n,empty,entry,exit_gap) in records:
        gap=empty+entry+exit_gap
        net=round(net,2)
        shock=round(shock,2)
        if period<"201401":
            first+=net
        else:
            last+=net
        observed+=known
        stress+=shock
        fills+=n
        missing+=gap
        active+=bool(n)
        clean+=bool(n and not gap)
        positive+=bool(n and not gap and net>0)
        dd=max(dd,drawdown)
        row=monthly[period]
        row["filled_paths"]+=n
        row["empty_hour"]+=empty
        row["entry_gap"]+=entry
        row["exit_gap"]+=exit_gap
        row["gap_configs"]+=bool(gap)
        row["clean_active"]+=bool(n and not gap)
        row["positive_clean"]+=bool(n and not gap and net>0)
        row["positive_clean_stress"]+=bool(n and not gap and shock>0)
        row["inactive"]+=not (n or gap)
    return dict(fills=fills,missing=missing,active_months=active,clean_months=clean,
        positive_clean_months=positive,net_sensitivity=round(first+last,2),
        first_four_years=round(first,2),last_two_years=round(last,2),
        stress_sensitivity=round(stress,2),observed_contribution=round(observed,2),
        max_month_dd=dd)


def write(folder,snap):
    # Verify all 72 independent files before publishing any comparative ranking.
    monthly={}
    for label,name in snap["plans"].items():
        summary=verified(folder/label,name,len(snap["ids"]))
        monthly[label]=Counter(unique_schedules=summary["unique_schedules"])
    top=[]
    stats=Counter()
    with tempfile.TemporaryDirectory(dir=folder) as tmp,ExitStack() as stack:
        root=Path(tmp)/"report"
        root.mkdir()
        streams={p:stack.enter_context((folder/p/"results.bin").open("rb")) for p in monthly}
        with (root/"strategies.csv").open("w",newline="",encoding="utf-8") as f:
            for i in range(TOTAL):
                r=metrics(((p,RECORD.unpack(stream.read(RECORD.size))) for p,stream in streams.items()),monthly)
                row=dict(id=i,**c.config(GRID,i),**r)
                if i==0:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stats["active"]+=bool(r["fills"])
                stats["no_gap_active"]+=bool(r["fills"] and not r["missing"])
                stats["positive_sensitivity"]+=bool(r["fills"] and r["net_sensitivity"]>0)
                if (r["clean_months"]>=36 and r["first_four_years"]>0
                        and r["last_two_years"]>0 and r["stress_sensitivity"]>0):
                    stats["screened"]+=1
                    heapq.heappush(top,(r["stress_sensitivity"],i,row))
                    if len(top)>50:
                        heapq.heappop(top)
        report=dict(version=VERSION,execution=False,months=monthly,stats=stats,
                    logical=TOTAL*len(monthly),references=len(snap["ids"])*len(monthly),
                    exploratory=[item[2] for item in sorted(top,reverse=True)])
        (root/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        if not (folder/"report").exists():
            root.rename(folder/"report")
    print(dict(stats),flush=True)
