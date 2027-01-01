"""Descriptive contrasts. Shadow paths may overlap and are never summed as account P&L."""
from collections import Counter, defaultdict

from .action_policy import CONTROLS, select_episode
from .action_options import ARMS
from . import allocation

CASH = dict(net=0.,cost=0.,entries=0,dd=0.,minutes=0,overrun=False,trades=[],
            floor=0.,peak=0.,reason="pass",exposure=0.)


def ratio(x,n):
    return x/n if n else None


def sample(c,r):
    c["observations"]+=1
    x = r["net"]
    if x is None:
        c["unresolved"]+=1
        return
    c.update(n=1,net=x,entries=r["entries"],active=int(r["entries"]>0),
             minutes=r["minutes"],wins=int(x>0),losses=int(x<0),
             positive=max(0.,x),negative=max(0.,-x),cost=r["cost"],
             stress=x-2*r["cost"],dd_sum=r["dd"],risk_minutes=r["exposure"],
             overrun=int(r["overrun"]))
    for trade in r["trades"]:
        c.update(trades=1,trade_wins=int(trade["net"]>0),
                 stops=int(trade["reason"]=="stop"))
        if "mfe" not in trade:
            continue
        group = "winner" if trade["net"]>0 else "loser" if trade["net"]<0 else "flat"
        c[group+"_mfe"]+=trade["mfe"]
        c[group+"_mae"]+=trade["mae"]
        c[group+"_trades"]+=1
        c.update(mfe=trade["mfe"],mae=trade["mae"],giveback=trade["giveback"])
        if trade["mfe"]>0:
            c.update(had_profit=1,captured=trade["net"],turned_loss=int(trade["net"]<0))
    for item in r.get("recovery",()):
        c.update(tracked=1,recovered=int(item["recovered"] is not None),
                 after_incomplete=int(item["censored"]))
    if r["entries"]>1 and len(r["trades"])>1:
        c.update(reentered=1,reentry_net=r["trades"][-1]["net"])


def compare(c,base,trial):
    left,right = base["net"],trial["net"]
    if left is None or right is None:
        c["unpaired"]+=1
        return
    c.update(paired=1,delta=right-left,improved=int(right>left),worse=int(right<left),
             equal=int(left==right),loss_avoided=int(left<0<=right),
             new_loss=int(right<0<=left),missed=int(left>0 and not trial["entries"]),
             missed_cash=left if left>0 and not trial["entries"] else 0,
             recovered_profit=int(not base["entries"] and right>0))


def metrics(c):
    return dict(c,mean_net=ratio(c["net"],c["n"]),active_win=ratio(c["wins"],c["active"]),
                trade_win=ratio(c["trade_wins"],c["trades"]),profit_factor=ratio(c["positive"],c["negative"]),
                mean_win=ratio(c["positive"],c["wins"]),mean_loss=ratio(c["negative"],c["losses"]),
                capture=ratio(c["captured"],c["mfe"]),net_per_hour=ratio(c["net"]*60,c["minutes"]))


def labels(row):
    yield "arm/"+row["arm"]
    yield "pair/"+row["symbol"]
    yield "timing/"+row["timing"]
    yield "turn/H4/"+row["h4_order"]+"/"+row["arm"]
    yield "turn/M15/"+row["m15_order"]+"/"+row["arm"]
    yield "hour_end/"+str(row["aligned"])+"/"+str(row["minute"]%60)+"/"+row["arm"]
    yield "tick_pivot/"+str(row["pivot"])+"/"+row["arm"]
    yield "phase/"+row["phase"]
    yield "transition/"+str(row["previous"])+"/"+row["phase"]
    yield "clock/"+str(row["minute"])
    yield "threshold/"+str(row["below"])
    yield "signal/"+str(row["signal"])
    yield "joint/"+"/".join((row["macro"],row["phase"],row["arm"]))
    yield "alignment/"+str(row["aligned"])+"/"+row["arm"]


class Report:
    def __init__(self,cfg,memory):
        self.seed = cfg["seed"]
        self.limit = cfg["initial"]*allocation.LIMITS["risk"]
        self.memory = memory
        self.designs = [dict(name=k) for k in CONTROLS]+cfg["designs"]
        self.counts = Counter()
        self.groups = defaultdict(Counter)
        self.books = defaultdict(Counter)
        self.reasons = Counter()
        self.states = Counter()
        self.regrets = defaultdict(Counter)
        self.pairs = defaultdict(Counter)
        self.curves = defaultdict(Counter)
        self.year = defaultdict(Counter)

    def diagnose(self,obs):
        self.counts.update(clocks=1,missing_routes=len(obs["missing"]),
                           empty=int(not obs["menu"]))
        now = {x["symbol"]:r for x,r in zip(obs["menu"],obs["outcomes"],strict=True)
               if x["arm"]=="now"}
        for row,r,pred in zip(obs["menu"],obs["outcomes"],obs["estimates"],strict=True):
            self.reasons[r["reason"]]+=1
            self.states[pred["state"] if pred else "unseen"]+=1
            self.counts.update(alternatives=1,missing_macro=int(row["macro"]=="missing"),
                               missing_pivot=int(row["pivot"] is None))
            for key in labels(row):
                sample(self.groups[key],r)
            if row["arm"]!="now":
                compare(self.groups["vs_now/"+row["arm"]],now[row["symbol"]],r)

    def record(self,meta,observations,incumbent):
        chosen = select_episode(observations,self.memory,self.designs,self.limit,self.seed)
        slots = {obs["at"]:obs for obs in observations}
        for obs in observations:
            self.diagnose(obs)
        books = {"incumbent":incumbent}
        for d in self.designs:
            name = d["name"]
            if name in chosen:
                t,i = chosen[name]
                books[name] = slots[t]["outcomes"][i]
            else:
                books[name] = CASH
        self.counts["episodes"]+=1
        # Hindsight is for diagnosis only. Never feed the best alternative to choice.
        resolved = [r["net"] for o in observations for r in o["outcomes"] if r["net"] is not None]
        best = max([0.,*resolved])
        for name,result in books.items():
            c = self.books[name]
            sample(c,result)
            for ref in ("random","incumbent","baseline_now","cash"):
                compare(self.pairs[name+"/"+ref],books[ref],result)
            if result["net"] is None:
                continue
            if name!="incumbent" and resolved:
                gap = best-result["net"]
                label = "chosen" if result["entries"] else "unfilled" if name in chosen else "pass"
                self.regrets[name+"/"+label].update(episodes=1,better=int(gap>0),gap=gap,
                    profitable_alternative=int(best>0),avoided_loss=int(min(resolved)<0 and not result["entries"]))
            u = self.curves[name]
            u["dd"] = max(u["dd"],result["dd"],u["peak"]-u["sum"]-result["floor"])
            u["peak"] = max(u["peak"],u["sum"]+result["peak"])
            u["sum"]+=result["net"]
            c["drawdown"]=u["dd"]
            self.year[name][str(meta["year"])]+=result["net"]
        return chosen

    def summary(self):
        return dict(counts=self.counts,policies={k:metrics(v) for k,v in self.books.items()},
                    comparisons=dict(self.pairs),years=dict(self.year),
                    shadow={k:metrics(v) for k,v in self.groups.items()},
                    hindsight=dict(self.regrets),outcomes=self.reasons,lifecycle=self.states)


def nominate(tuning):
    # All eligible policies must cover the whole tuning set. Validation cannot re-rank.
    eligible = []
    for name,r in tuning["policies"].items():
        if (not name.startswith("search") or r.get("unresolved") or r.get("overrun")
                or r.get("active",0)<8 or r.get("stress",0)<=0):
            continue
        if r["net"]>r["drawdown"]:
            eligible.append((r["net"]-r["drawdown"],name))
    return max(eligible,default=(0,"cash"))[1]


def handoff(key,cfg,reports,winner):
    v = reports["validation"]
    r = v["policies"][winner]
    rows = v["shadow"]
    misses = {k:d for k,d in rows.items() if k in ("threshold/True","signal/False")}
    questions = ["Compare identical entries with plain, guard, partial, scale and re-entry exits.",
                 "Check rejected and no-signal paths against avoided losses and the random control.",
                 "Stratify by minute, year, macro availability and currency before proposing another run."]
    if r.get("stress",0)<=0:
        questions.append("Investigate negative or unresolved stressed net before any follow-up.")
    if v["counts"]["missing_macro"]:
        questions.append("Separate absent material from observed and simulated fundamentals.")
    return dict(plan=key,parent=cfg["parent"],hypothesis=cfg["note"],source=cfg["source"],
                validation_reused=True,policy=winner,result=r,
                vs={k:v["comparisons"][winner+"/"+k] for k in ("cash","random","incumbent","baseline_now")},
                hindsight={k:d for k,d in v["hindsight"].items() if k.startswith(winner+"/")},
                missed=misses,questions=questions,execution=False,dispatch=False,
                independent=False,promotable=False)
