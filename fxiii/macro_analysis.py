"""Offline attribution. Count each opportunity once, even with multiple seeds and arms."""
from collections import Counter, defaultdict
from itertools import combinations, product
from statistics import fmean

from .contracts import require

AXES = dict(direction=7,confidence=5,duration=5,age=5,uncertainty=5,importance=4,pivot=4,velocity=5)
ACCURACY = (40,45,50,55,60,65,70,80)
TIERS = tuple(f"accuracy_{p}" for p in ACCURACY)
ARMS = ("macro_ignore","macro_reduced","full","macro_emphasis","macro_contrary","conflict_wait")
# Discrete grid indices in AXES order. Include expiration and conflicting pressures.
BOUNDS = ((1,5),(1,4),(0,2),(0,3),(0,3),(0,3),(0,3),(1,3))
TERMS = [(i,) for i in range(8)]+list(combinations(range(8),2))
MIN_EPISODES,MIN_WEEKS = 30,8


def factorial(full):
    """Resolution V fraction G=ABCD, H=ABEF, or the complete 2**8 design."""
    design = {}
    for row in product((-1,1),repeat=8 if full else 6):
        if not full:
            a,b,c,d,e,f=row
            row=(*row,a*b*c*d,a*b*e*f)
        index=0
        for n,levels,s in reversed(list(zip(AXES.values(),BOUNDS,row,strict=True))):
            index=index*n+levels[int(s>0)]
        design["grid_"+str(index)]=row
    return design


def columns(design):
    # Main effects are high minus low. Interactions are differences of differences.
    return {":".join(list(AXES)[i] for i in term):
            tuple(2*r[term[0]] if len(term)==1 else 4*r[term[0]]*r[term[1]] for r in design.values())
            for term in TERMS}


def contexts(steps):
    # Freeze a single reference before intervention. Never stratify by the winning trade.
    first=next((menu["full"] for _,terminal,menu,_ in steps if not terminal and menu["full"]),[])
    if not first:
        return ["all"]
    x=min(first,key=lambda v:(-abs(v.direction),v.ev.route.symbol))
    s=x.ev.route.symbol
    return ["all","state/"+x.state,"pair/"+s,"pair_state/"+s+"/"+x.state]


def add(out,key,week,delta=None,**metrics):
    c=out[key]
    c["attempts"]+=1
    if delta is None:
        return
    c.update(episodes=1,delta=delta,positive=int(delta>0),negative=int(delta<0),**metrics)
    c["w/"+str(week)]+=delta


def effects(out,week,rows,contrasts,policies):
    # One complete block per episode and policy. Nothing is imputed on censoring.
    for policy in policies:
        cells=[values for (scenario,p),values in rows.items() if p==policy]
        ok=all(c["paired"] for c in cells)
        for term,weights in contrasts.items():
            require(len(cells)==len(weights),"factorial_block")
            value=None
            if ok:
                value=fmean(w*c["delta"] for w,c in zip(weights,cells,strict=True))
            add(out,("effect",term,policy),week,value)


def observe(out,week,groups,samples,settings,contrasts):
    # A seed is a scenario replicate. It is never an additional market episode.
    names=settings["names"]
    if contrasts:
        require(len(samples)==1 and list(dict.fromkeys(k[0] for k in samples[0]))==names,"design_order")
        effects(out,week,samples[0],contrasts,settings["policies"])
    diagnostic=settings["future_labels"]
    if diagnostic:
        families={"accuracy":TIERS}
    elif settings["mode"]=="stress":
        families={n:[n] for n in names}
    else:
        families={"design":names}
    for family,scenarios in families.items():
        # All policies, seeds and (for diagnostics) all accuracy tiers share identical support.
        complete=all(rows[n,p]["paired"] for rows in samples for n in scenarios for p in ARMS)
        known=any(rows[n,"full"]["known"] for rows in samples for n in scenarios)
        for name in scenarios if diagnostic else [family]:
            subset=[name] if diagnostic else scenarios
            for p in ARMS:
                cells=[rows[n,p] for rows in samples for n in subset]
                values={}
                delta=None
                if complete and known:
                    delta=fmean(c["delta"] for c in cells)
                    values={k:fmean(c[k] for c in cells) for k in
                            ("lost_opportunity","loss_avoided","dd_delta","actions_changed",
                             "entries","fee_delta","known","observations","correct","labelled")}
                for group in groups:
                    add(out,("profile",name,group,p),week,delta,**values)


def describe(c):
    weeks=[v for k,v in c.items() if k.startswith("w/")]
    n=c["episodes"]
    avg=c["delta"]/n if n else None
    lower=(c["delta"]-max(weeks)) if weeks else None
    enough=n>=MIN_EPISODES and len(weeks)>=MIN_WEEKS
    robust=bool(enough and avg>0 and lower>0 and sum(v>0 for v in weeks)>len(weeks)/2)
    return dict(n=n,attempts=c["attempts"],excluded=c["attempts"]-n,weeks=len(weeks),
                mean_delta=avg,positive=c["positive"],negative=c["negative"],
                net_without_best_week=lower,enough=enough,robust=robust,
                mean_dd_delta=c["dd_delta"]/n if n else None,
                mean_fee_delta=c["fee_delta"]/n if n else None,
                mean_entries=c["entries"]/n if n else None,
                mean_action_changes=c["actions_changed"]/n if n else None,
                loss_avoidance_rate=c["loss_avoided"]/n if n else None,
                opportunity_loss_rate=c["lost_opportunity"]/n if n else None,
                coverage=c["known"]/c["observations"] if c["observations"] else None,
                accuracy=c["correct"]/c["labelled"] if c["labelled"] else None)


def summarize(out):
    result=dict(effects={},profiles={})
    for key,values in sorted(out.items()):
        if key[0]=="effect":
            _,term,p=key
            d=describe(values)
            result["effects"].setdefault(p,{})[term]={k:d[k] for k in
                ("n","excluded","weeks","mean_delta","positive","negative","net_without_best_week","enough")}
        else:
            _,name,group,p=key
            result["profiles"].setdefault(name,{}).setdefault(group,{})[p]=describe(values)
    return result


def choose(arms):
    """Use tuning alone. Absence of evidence must not nominate a strategy."""
    if not arms["macro_ignore"]["enough"]:
        return None
    eligible=[p for p in ARMS if arms[p]["robust"]]
    return max(eligible,key=lambda p:arms[p]["mean_delta"],default="macro_ignore")


def threshold(curve):
    # No interpolation or monotonicity assumption. Require every higher tested tier too.
    if not all(c and c["enough"] for c in curve):
        return None
    return next((p for i,p in enumerate(ACCURACY) if all(c["robust"] for c in curve[i:])),None)


def decide(tuning):
    profiles=tuning["profiles"]
    candidates=[]
    thresholds=[]
    for name,groups in profiles.items():
        if name in TIERS:
            continue
        for group,arms in groups.items():
            policy=choose(arms)
            candidates.append(dict(scenario=name,context=group,policy=policy))
    for group in profiles.get(TIERS[0],{}):
        for p in ARMS[1:]:
            curve=[profiles.get(n,{}).get(group,{}).get(p) for n in TIERS]
            thresholds.append(dict(context=group,policy=p,target_pct=threshold(curve)))
    return dict(candidates=candidates,thresholds=thresholds)


def confirm(frozen,validation):
    profiles=validation["profiles"]
    decisions=[]
    for row in frozen["candidates"]:
        p=row["policy"]
        arms=profiles.get(row["scenario"],{}).get(row["context"],{})
        check=arms.get(p)
        if not check or not check["enough"]:
            status="insufficient"
        elif p=="macro_ignore":
            status="missed_alternative" if any(a["robust"] for a in arms.values()) else "no_advantage"
        else:
            status="supported" if check["robust"] else "refuted"
        decisions.append(dict(**row,status=status,validation=check))
    curves=[]
    for row in frozen["thresholds"]:
        target=row["target_pct"]
        curve=[profiles.get(n,{}).get(row["context"],{}).get(row["policy"]) for n in TIERS]
        if target is None:
            status="undetermined"
        elif not all(c and c["enough"] for c in curve):
            status="insufficient"
        elif any(not c["robust"] for p,c in zip(ACCURACY,curve) if p>=target):
            status="refuted"
        elif any(c["robust"] for p,c in zip(ACCURACY,curve) if p<target):
            status="lower_tier_also_positive"
        else:
            status="supported"
        curves.append(dict(**row,status=status,realized=[c["accuracy"] if c else None for c in curve]))
    return dict(decisions=decisions,diagnostic_curves=curves)


def handoff(plan,settings,phases,frozen):
    """Human-reviewed Codex work queue. No model call, execution or automatic promotion."""
    outcome=confirm(frozen,phases["validation"])
    tasks=[]
    if settings["future_labels"]:
        for row in outcome["diagnostic_curves"]:
            if row["target_pct"] is not None:
                tasks.append(dict(kind="diagnostic",evidence=row,
                    question="実現一致率と指定値の乖離、下位水準の利益、上位水準の破綻を確認する。",
                    reject_if="正答率の閾値を前向きAIの精度や収益性と同一視した場合は棄却する。"))
    else:
        for row in outcome["decisions"]:
            p=row["policy"]
            if not p or row["status"] in ("insufficient","no_advantage"):
                continue
            name,g=row["scenario"],row["context"]
            tune=phases["tuning"]["profiles"][name][g]
            if row["status"]=="missed_alternative":
                alternatives=[k for k,v in phases["validation"]["profiles"][name][g].items() if v["robust"]]
                tasks.append(dict(kind="missed",scenario=name,context=g,policy=p,
                    alternatives=alternatives,status=row["status"],
                    claim="無視を選んだ調整条件が有効な代案を見落とした可能性がある。",
                    counterexample="評価期で発見した代案は事後選択。新規の未使用期間でのみ再検証する。",
                    reject_if="事前固定した代案の費用控除後差益が再現しなければ棄却。"))
                continue
            tasks.append(dict(kind="policy",scenario=name,context=g,policy=p,
                tuning=tune[p],validation=row["validation"],status=row["status"],
                claim=f"{g} で {name} の材料を {p} で扱うと、無視した場合より費用控除後の局面損益が改善する。",
                counterexample="見送りで利益機会を失う、最良週への依存、最大下落幅の拡大、欠測偏りを調べる。",
                reject_if="別の未使用期間で平均差が非正、最良週除外で非正、または過半の週で改善しなければ棄却。"))
        for p,terms in phases["tuning"]["effects"].items():
            for term,a in terms.items():
                if not a["enough"] or not a["mean_delta"]:
                    continue
                b=phases["validation"]["effects"].get(p,{}).get(term)
                state="insufficient" if not b or not b["enough"] else (
                    "same_sign" if a["mean_delta"]*b["mean_delta"]>0 else "refuted")
                tasks.append(dict(kind="interaction" if ":" in term else "main",policy=p,term=term,
                    tuning=a,validation=b,status=state,
                    claim=f"{p} の {term} の対比の符号は独立期間でも維持される。",
                    counterexample="失効や高次交互作用との交絡を完全要因実験で確認する。",
                    reject_if="独立期間の完全要因実験で符号が再現しなければ棄却。"))
    return dict(plan=plan,mode=settings["mode"],future_labels=settings["future_labels"],
                execution=False,dispatch=False,promotable=False,frozen=frozen,results=outcome,
                review=tasks,review_count=len(tasks),
                instructions=["調整期の選定を固定し、反証と見逃した代案を優先して読む。",
                              "仮説の重複、多重比較、費用、欠測を精査し、次の未使用期間を事前登録する。",
                              "Codexの考察と反証を別途台帳に記録する。実測精度と売買権限を推定しない。"])
