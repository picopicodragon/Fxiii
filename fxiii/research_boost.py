"""Optional offline comparison of tree models on one frozen training fold."""
import argparse
import json
import random
from hashlib import sha256
from pathlib import Path
from . import coverage as c, scout


def compare(grid,rows,pool,seed):
    import numpy as np
    import lightgbm as lgb
    import catboost as cb

    def matrix(ids):
        return np.array([[values.index(x[k]) for k,values in grid.items()]
                         for x in (c.config(grid,i) for i in ids)],dtype=np.int32)

    ids=sorted(rows)
    y=np.array([rows[i]["reward"] for i in ids])
    if len(ids)<20 or not np.isfinite(y).all() or min(y)==max(y) or not pool or set(ids)&set(pool):
        raise ValueError("insufficient_or_overlapping_sample")
    x=matrix(ids)
    future=matrix(pool)
    axes=list(range(len(grid)))
    booster=lgb.train(dict(objective="regression",num_threads=1,seed=seed,
                            verbosity=-1,deterministic=True,force_col_wise=True,min_data_in_leaf=5),
                      lgb.Dataset(x,label=y,categorical_feature=axes),num_boost_round=48)
    cat=cb.CatBoostRegressor(iterations=48,depth=5,random_seed=seed,verbose=False,
                             thread_count=1,allow_writing_files=False)
    cat.fit(x,y,cat_features=axes)
    scores=[]
    for i,a,b in zip(pool,booster.predict(future,num_threads=1),cat.predict(future,thread_count=1),strict=True):
        scores.append(dict(id=i,lightgbm=float(a),catboost=float(b),mean=float((a+b)/2),
                           disagreement=float(abs(a-b))))
    return dict(versions=[lgb.__version__,cb.__version__],
                predicted=sorted(scores,key=lambda r:-r["mean"])[:64],
                disputed=sorted(scores,key=lambda r:-r["disagreement"])[:64])


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("fold",type=Path)
    args=cli.parse_args()
    def load(filename):
        return json.loads((args.fold/filename).read_text(encoding="utf-8"))
    plan=load("plan.json")
    summary=load("summary.json")
    raw=(args.fold/"locked.json").read_bytes()
    if (plan["execution"] is not False or summary["plan"]!=sha256(c.core.encode(plan).encode()).hexdigest()
            or summary["lock"]!=sha256(raw).hexdigest()):
        raise ValueError("changed_fold")
    grid=dict(plan["axes"])
    rows={int(i):v for i,v in json.loads(raw)["proposals"].items()}
    seed=plan["seed"]
    size=c.size(grid)
    pool=scout.random_ids(random.Random(seed),size,set(rows),min(20000,size-len(rows)))
    result=compare(grid,rows,pool,seed)
    result.update(training=plan["train"],lock=summary["lock"],axes=plan["axes"],
                  execution=False,dispatch=False,independent=False)
    target=c.HOME/"codex"
    target.mkdir(parents=True,exist_ok=True)
    output=c.core.encode(result)
    path=target/("models-"+sha256(output.encode()).hexdigest()+".json")
    if not path.exists():
        with path.open("x",encoding="utf-8") as f:
            f.write(output)
    print(path)


if __name__=="__main__":
    main()
