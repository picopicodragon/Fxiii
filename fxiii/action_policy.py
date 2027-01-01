"""Chronological second-layer paper selection. No account or execution hooks."""
from collections import Counter, defaultdict, deque
from math import sqrt
from random import Random

from .contracts import require
from .action_options import RULE

WINDOW = 32
MINIMUM = 8


def designs(rounds, seed):
    require(type(rounds) is int and 1 <= rounds <= 512, "rounds")
    rng = Random(seed)
    return [dict(name=f"search{i:03d}", uncertainty=rng.uniform(.1,1.6),
                 loss=rng.uniform(.0,.4), drag=rng.uniform(0.,.5),
                 floor=rng.uniform(.0,.04)) for i in range(1,rounds+1)]


def keys(row):
    # Never borrow support from an opposite L1 context or fill a missing record.
    key = (row["arm"],row["macro"],row["side"]==row["swing"])
    yield key
    yield (*key,row["phase"])
    yield (*key,row["phase"],row["symbol"])
    yield (*key,row["phase"],row["symbol"],row["peer"]>0,row["cost"]<.1)
    yield (*key,row["phase"],row["minute"]%60,row["aligned"],row["h4_order"],row["m15_order"])
    yield (*key,row["phase"],row["minute"],row["aligned"],row["tick_change"])


class Record:
    """One equal-weight sample per completed currency episode and feature cell."""
    def __init__(self):
        self.samples = deque(maxlen=WINDOW)
        self.state = "discovery"
        self.estimate = None

    def update(self, sample):
        self.samples.append(sample)
        n = len(self.samples)
        values = [v[0] for v in self.samples]
        mean = sum(values)/n
        recent = sum(values[-4:])/4
        previous = sum(values[-8:-4])/4
        if n<MINIMUM:
            self.state = "discovery" if n<4 else "testing"
        elif recent<=0:
            self.state = "degrading" if previous>0 else "sleeping"
        elif self.state in ("sleeping","degrading"):
            self.state = "reviving"
        elif recent<previous*.5:
            self.state = "degrading"
        else:
            self.state = "active" if mean>0 else "testing"
        error = sqrt(sum((x-mean)**2 for x in values)/(n*max(1,n-1)))
        # These rates weight each episode equally, including waits with zero payoff.
        total = [sum(col) for col in zip(*self.samples)]
        self.estimate = dict(n=n,net=mean,error=error,loss=total[1]/n,
                             win=total[2]/total[3] if total[3] else None,
                             profit=total[4]/total[2] if total[2] else None,
                             losing=total[1]/total[5] if total[5] else None,
                             fees=total[6]/n,drawdown=total[7]/n,
                             minutes=total[8]/n,state=self.state)


class Memory:
    def __init__(self):
        self.records = defaultdict(Record)
        self.transitions = Counter()

    def predict(self, row):
        matched = None
        for key in keys(row):
            rec = self.records.get(key)
            if rec and (not matched or rec.estimate["n"]>=MINIMUM):
                matched = dict(rec.estimate,level=len(key))
        return matched

    def learn(self, observations):
        cells = defaultdict(Counter)
        for obs in observations:
            for row,result in zip(obs["menu"],obs["outcomes"],strict=True):
                gain = result["net"]
                if gain is None:
                    continue
                for key in keys(row):
                    c = cells[key]
                    c.update(n=1,net=gain,loss=max(-gain,0),win=int(gain>0),
                             entered=int(result["entries"]>0),profit=max(0,gain),
                             lost=int(gain<0),fees=result["cost"],dd=result["dd"],
                             minutes=result["minutes"])
        for key,c in cells.items():
            rec = self.records[key]
            previous = rec.state
            rec.update(tuple(c[k]/c["n"] for k in
                             ("net","loss","win","entered","profit","lost","fees","dd","minutes")))
            if previous!=rec.state:
                self.transitions[previous+"->"+rec.state]+=1


def eligible(row):
    return not (row["risk"] is not None and row["risk"]>=.8)


def value(row, pred, design, limit):
    if not eligible(row) or not pred or pred["n"]<MINIMUM:
        return None
    if pred["state"]=="sleeping":
        return None
    penalty = design["uncertainty"]*pred["error"]+design["loss"]*pred["loss"]
    # Realized net includes historical costs. Penalize unusually wide current spreads.
    penalty += max(0.,row["cost"]-.1)*row["size"]*limit
    score = pred["net"]-penalty-design["drag"]*pred["drawdown"]
    if pred["state"] in ("degrading","reviving"):
        score -= pred["error"]+.02*limit
    return score-design["floor"]*limit


def choose(at, menu, estimates, design, limit, seed):
    """Only as-of quantities. None denotes the cash alternative at this clock."""
    name = design["name"]
    if name=="cash":
        return None
    if name=="random":
        allowed = [i for i,row in enumerate(menu) if eligible(row)]
        return Random(seed+at).choice([None,*allowed])
    if name in ("baseline_now","swing"):
        ranked = []
        for i,row in enumerate(menu):
            if not eligible(row):
                continue
            arm = "now"
            if name=="swing":
                if row["day"]==row["swing"] and row["swing"] and row["phase"]=="early_recovery":
                    arm = "early"
                elif at%3600==0 and row["aligned"] and row["hour"]==row["base_side"]:
                    arm = "retest"
                elif row["timing"]!="ready":
                    continue
            if row["arm"]==arm and not row["below"]:
                ranked.append((row["score"],i))
        return max(ranked,default=(0,None))[1]
    best,index = 0.,None
    for i,(row,estimate) in enumerate(zip(menu,estimates,strict=True)):
        score = value(row,estimate,design,limit)
        if score is not None and score>best:
            best,index = score,i
    return index


CONTROLS = ("cash","random","baseline_now","swing")


def select_episode(observations, memory, designs, limit, seed):
    # One independently capped commitment per policy per non-overlapping episode.
    chosen = {}
    for obs in observations:
        menu = obs["menu"]
        predictions = [memory.predict(r) for r in menu]
        if "estimates" in obs:
            require(obs["estimates"]==predictions,"changed_estimates")
        obs["estimates"] = predictions
        for d in designs:
            if d["name"] in chosen:
                continue
            idx = choose(obs["at"],menu,predictions,d,limit,seed)
            if idx is not None:
                chosen[d["name"]] = (obs["at"],idx)
    return chosen
