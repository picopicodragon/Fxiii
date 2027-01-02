"""Shared cost and opportunity diagnostics. Never selects an order or tunes a model."""
from collections import Counter, defaultdict, deque
from math import log, ceil
from statistics import fmean

TARGETS = dict(weighted_hit=.65, onset_recall=.70, onset_false_alarm_max=.05,
               high_confidence_hit=.70, loss_saved=.55, profit_lost_max=.20)


def ratio(a,b):
    return a/b if b else None


def quote(bid, ask):
    if not 0 < bid <= ask < float("inf"):
        raise ValueError("invalid_quote")
    return 5000*(log(bid)+log(ask)),5000*log(ask/bid)


def direction(start, end, signal, take, days):
    """Unit notional. Use exactly the same direction when testing a skipped opportunity."""
    move = end[0]-start[0]
    fee = start[1]+end[1]+.5+2*days
    side = int(signal>0)-int(signal<0)
    return dict(move=move, fee=fee, side=side, take=bool(take and side),
                net=side*move-fee if side else None)


def summarize(samples):
    chosen = [s for s in samples if s["take"]]
    known = [s for s in samples if s["side"]]
    magnitude = sum(abs(s["move"]) for s in chosen)
    fee = sum(s["fee"] for s in chosen)
    gross = sum(s["side"]*s["move"] for s in chosen)
    gains = sum(max(0,s["net"]) for s in known)
    losses = sum(max(0,-s["net"]) for s in known)
    lost = sum(max(0,s["net"]) for s in known if not s["take"])
    saved = sum(max(0,-s["net"]) for s in known if not s["take"])
    def hit(seq):
        return ratio(sum(s["side"]*s["move"]>0 for s in seq),sum(s["move"]!=0 for s in seq))
    # Group boundaries use realised moves for diagnostics only.
    tail = sorted(samples,key=lambda s:-abs(s["move"]))[:ceil(len(samples)/5)]
    large = [s for s in tail if s["take"]]
    day = defaultdict(list)
    for s in samples:
        day[s["day"]].append(s["net"] if s["take"] else 0.)
    best = max(day,key=lambda d:sum(day[d]))
    n = len(samples)
    return dict(n=n, days=len(day), trades=len(chosen), skipped=len(known)-len(chosen),
                no_direction=n-len(known), hit=hit(chosen),
                weighted_hit=ratio(gross+magnitude,2*magnitude),
                break_even=ratio(magnitude+fee,2*magnitude),
                break_even_double=ratio(magnitude+2*fee,2*magnitude),
                tail_hit=hit(large), tail_taken=len(large), tail_n=len(tail),
                net_bp=(gross-fee)/n, double_bp=(gross-2*fee)/n, triple_bp=(gross-3*fee)/n,
                per_trade_bp=ratio(gross-fee,len(chosen)), day_bp=fmean(map(fmean,day.values())),
                ex_best_day_bp=ratio(gross-fee-sum(day[best]),n-len(day[best])),
                cash_bp=0., random_direction_bp=-fee/n,
                random_participation_bp=ratio((gains-losses)*len(chosen),len(known)*n),
                always_bp=(gains-losses)/n, avoided_bp=saved, missed_bp=lost,
                loss_saved=ratio(saved,losses), profit_lost=ratio(lost,gains))


class DailyAbility:
    """One- and five-weekday marks for every audited alternative, including rejected ones."""
    def __init__(self):
        self.queue = deque()
        self.groups = defaultdict(list)
        self.reasons = defaultdict(Counter)
        self.missing = Counter()

    def observe(self, day, quotes, decisions):
        for horizon in (1,5):
            if len(self.queue)<horizon:
                continue
            issued,entry,forecasts = self.queue[-horizon]
            for arm,options in forecasts.items():
                name = f"{arm}/{horizon}d"
                for option in options:
                    s = option["symbol"]
                    if s not in quotes or s not in entry:
                        self.missing[name] += 1
                        continue
                    start,end = entry[s],quotes[s]
                    item = direction(quote(start.bid,start.ask),quote(end.bid,end.ask),
                                     option["expected_bp"],option["reason"]=="chosen",horizon)
                    self.groups[name].append(dict(item,day=issued))
                    self.reasons[name][option["reason"]] += 1
        if len(self.queue)==5:
            self.queue.popleft()
        self.queue.append((day,quotes,{r["arm"]:r["alternatives"] for r in decisions
                                     if r["stress"]==1 and r["arm"]!="cash"}))

    def report(self):
        pending = Counter()
        for age,(_,_,forecasts) in enumerate(reversed(self.queue)):
            for h in (1,5):
                if age<h:
                    for arm,options in forecasts.items():
                        pending[f"{arm}/{h}d"] += len(options)
        return dict(targets=TARGETS, scores={k:summarize(seq) for k,seq in self.groups.items()},
                    by_reason=dict(self.reasons), missing=dict(self.missing), pending=dict(pending), dispatch=False)
