"""Fixed, resumable offline batches over frozen coverage plans."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import combinations
from math import prod

from . import coverage as c


DEFAULT=9720


def blocks(grid,order,focus=()):
    """Change up to order axes from a common reference. Blocks are disjoint."""
    if (order>3 and not focus) or order not in range(1,6) or order>len(grid):
        raise ValueError("order")
    if focus and (order!=len(focus) or len(set(focus))!=order or set(focus)-grid.keys()):
        raise ValueError("focus")
    names=[k for k in grid if not focus or k in focus]
    for depth in range(order+1):
        for axes in combinations(names,depth):
            yield axes,prod(len(grid[k])-1 for k in axes)


def schedule(grid,order,width=DEFAULT,focus=()):
    if not 1<=width<=10000 or not grid or any(not v for v in grid.values()):
        raise ValueError("bounds")
    if order==0:
        if focus:
            raise ValueError("focus")
        count=c.size(grid)
    else:
        count=sum(n for _,n in blocks(grid,order,focus))
    return dict(configurations=count,batches=(count+width-1)//width,
                width=width,last=(count-1)%width+1)


def indices(grid,order,start,end,focus=()):
    """Seek directly into the requested zero-based half-open range."""
    if order==0:
        yield from range(start,end)
        return
    base={k:v[0] for k,v in grid.items()}
    for key,value in (("frames","control"),("stop",2),("end",30)):
        if key in grid and value in grid[key]:
            base[key]=value
    alternatives={k:[x for x in v if x!=base[k]] for k,v in grid.items()}
    offset=0
    for axes,n in blocks(grid,order,focus):
        if offset>=end:
            break
        for j in range(max(0,start-offset),min(n,end-offset)):
            cfg=base.copy()
            for k in axes:
                j,digit=divmod(j,len(alternatives[k]))
                cfg[k]=alternatives[k][digit]
            yield c.index(grid,cfg)
        offset+=n


def page(grid,order,number,width=DEFAULT,focus=()):
    info=schedule(grid,order,width,focus)
    if not 1<=number<=info["batches"]:
        raise ValueError("number")
    start=(number-1)*width
    return list(indices(grid,order,start,min(start+width,info["configurations"]),focus))


def existing(db,ids):
    for pos in range(0,len(ids),500):
        part=ids[pos:pos+500]
        marks=",".join("?" for _ in part)
        yield from db.execute(f"SELECT i,status FROM results WHERE i IN ({marks})",part)


def worker_home(path):
    # Windows starts a fresh interpreter. Pin the same plan directory on all OSes.
    c.HOME=path
    c.load_plan.cache_clear()
    c.inputs.cache_clear()


def execute(name,ids,workers):
    if not 1<=workers<=4 or not 1<=len(ids)<=10000:
        raise ValueError("bounds")
    with closing(c.ledger(c.HOME/(name+".sqlite3"))) as db:
        todo=sorted(set(ids)-dict(existing(db,ids)).keys())
        # Neighbouring mixed-radix IDs share the more expensive selection step.
        if todo:
            with ProcessPoolExecutor(max_workers=workers,initializer=worker_home,initargs=(c.HOME,)) as pool:
                jobs=((name,todo[i:i+64]) for i in range(0,len(todo),64))
                for rows in pool.map(c.chunk,jobs):
                    with db:
                        db.executemany("INSERT OR IGNORE INTO results VALUES(?,?,?)",rows)
        return dict(requested=len(ids),reused=len(ids)-len(todo),
                    counts=dict(Counter(state for _,state in existing(db,ids))))


def audit(db,grid,order,width=DEFAULT,focus=()):
    """Projection coverage for completed rows of this design only."""
    info=schedule(grid,order,width,focus)
    names=[k for k in grid if not focus or k in focus]
    axes=[a for d in range(1,min(order or 3,3,len(names))+1) for a in combinations(names,d)]
    flags={a:bytearray(prod(len(grid[k]) for k in a)) for a in axes}
    counts=Counter()
    next_batch=None
    def results():
        nonlocal next_batch
        if order==0:
            cursor=0
            for i,state in db.execute("SELECT i,status FROM results ORDER BY i"):
                if i!=cursor and next_batch is None:
                    next_batch=cursor//width+1
                cursor=i+1
                yield i,state
            if next_batch is None and cursor<info["configurations"]:
                next_batch=cursor//width+1
        else:
            for number in range(1,info["batches"]+1):
                ids=page(grid,order,number,width,focus)
                rows=dict(existing(db,ids))
                if next_batch is None and len(rows)<len(ids):
                    next_batch=number
                yield from rows.items()
    for i,state in results():
        counts[state]+=1
        cfg=c.config(grid,i)
        digits={k:grid[k].index(cfg[k]) for k in names}
        mask={"filled":7,"pass":3}.get(state,1)
        for a,seen in flags.items():
            ix=0
            for k in a:
                ix=ix*len(grid[k])+digits[k]
            seen[ix]|=mask
    summary={}
    for a,seen in flags.items():
        gap={}
        if 0 in seen:
            ix=seen.index(0)
            for k in reversed(a):
                ix,digit=divmod(ix,len(grid[k]))
                gap[k]=grid[k][digit]
        summary[",".join(a)]=dict(total=len(seen),attempted=len(seen)-seen.count(0),
            evaluated=seen.count(3)+seen.count(7),filled=seen.count(7),first_untried=gap or None)
    return dict(info,counts=dict(counts),pending=info["configurations"]-sum(counts.values()),
                next_batch=next_batch,projections=summary)


def estimate(width):
    price=dict(c.M1,frames=("aligned","control"))
    volume=dict(price,volume_tf=tuple(c.mt4_bars.SECONDS),volume_filter=("control","above_median"))
    grids=dict(price=price,volume=volume,mesh=dict(c.inventory(c.ROOT)["mesh"]))
    return {key:{str(d):schedule(g,d,width) for d in (1,2,3,0)} for key,g in grids.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("estimate","plan","run","audit"))
    parser.add_argument("name",nargs="?")
    parser.add_argument("--order",type=int,choices=range(6),default=3)
    parser.add_argument("--focus",nargs="+",default=[])
    parser.add_argument("--width",type=int,default=DEFAULT)
    parser.add_argument("--number",type=int)
    parser.add_argument("--workers",type=int,default=1)
    a=parser.parse_args()
    if a.action=="estimate":
        print(c.core.encode(estimate(a.width)))
        return
    if not a.name:
        parser.error("frozen plan ID required")
    plan=c.load_plan(a.name)
    grid=dict(plan["axes"])
    opts=(a.width,a.focus)
    report=dict(plan=a.name,order=a.order,focus=a.focus,execution=False,
                **schedule(grid,a.order,*opts))
    if a.action=="audit":
        path=c.HOME/(a.name+".sqlite3")
        with closing(c.readonly(path) if path.exists() else c.ledger(":memory:")) as db:
            report.update(audit(db,grid,a.order,*opts))
    elif a.number is not None:
        ids=page(grid,a.order,a.number,*opts)
        report.update(number=a.number,first=c.config(grid,ids[0]),last_config=c.config(grid,ids[-1]))
        if a.action=="run":
            report.update(execute(a.name,ids,a.workers))
    elif a.action=="run":
        parser.error("explicit --number required")
    print(c.core.encode(report))


if __name__=="__main__":
    main()
