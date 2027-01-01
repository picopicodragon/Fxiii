"""Alternative executions for one episode. Future prices enter settlement only."""
from . import activity_replay as replay, episode_policy as old
from .action_options import RULE, features, offers


class Book(replay.Book):
    """A single paper exposure including its tactical slices and at most one re-entry."""
    def __init__(self,cfg):
        super().__init__(cfg)
        self.best = self.worst = 0.
        self.trades = []
        self.last_pivot = None
        self.core = 0
        self.sliced = False
        self.recovery_gap = False

    def observe(self, price):
        p = self.position
        if p:
            profit = self.net-self.trade+p.gross(price)
            self.best = max(self.best,profit)
            self.worst = min(self.worst,profit)

    def partial_units(self,p,why):
        if why=="reductions" and p.units>self.core:
            return p.units-self.core
        return super().partial_units(p,why)

    def close(self,t,price,why,partial=False):
        self.observe(price)
        before = self.position.units
        super().close(t,price,why,partial)
        if self.position:
            if self.position.units < before:
                self.sliced = True
                self.core = self.position.units
            return
        gain = self.exits[-1][3]
        self.trades.append(dict(open=self.opened,close=t,reason=why,net=gain,
                                mfe=self.best,mae=self.worst,giveback=self.best-gain,
                                capture=gain/self.best if self.best>0 else None))

        self.best = self.worst = 0.
        self.sliced = False

    def touch(self,bar):
        if bar[6] is not None and bar[5]>=0:
            # On a stop bar path ordering is unknown. Do not credit its high.
            p = self.position
            adverse, favorable = (bar[3],bar[2]) if p.side==1 else (bar[7],bar[8])
            if p.side*(adverse-p.stop)>0:
                self.observe(adverse)
                self.observe(favorable)
        super().touch(bar)

    def buy_or_sell(self,t,a,q):
        first = not self.position
        super().buy_or_sell(t,a,q)
        if first and self.position:
            self.core = self.position.units


def signal_delay(option, point, bars):
    if option.wait>=0:
        return option.wait
    # Stop at the FIRST confirmation. Execution is still one minute later.
    start = point.route.view.mark
    direction = option.side
    prices = [start]
    pulled = False
    for i,bar in enumerate(bars[:14],1):
        if bar[6] is None or bar[5]!=0 or (i>1 and bar[0]!=bars[i-2][0]+60):
            return None
        close = bar[4]
        pulled |= direction*(close-start)<0
        prices.append(close)
        if pulled and direction*(close-prices[-2])>0:
            if option.arm=="bounce" or (i>=5 and direction*(close-prices[-6])>0):
                return i
    return None


def manage(b, point, option, terminal):
    if terminal:
        return old.Action("exit",reason="thesis_end")
    if point is None:
        return old.Action("hold",reason="missing")
    p, side = b.position, option.side
    v, x = point.route.view, point.candidate
    e, method = point.evidence(side), option.management
    if v.day==v.h4==-side:
        return old.Action("exit",e,reason="structure_lost")
    if x.macro_risk is not None and x.macro_risk>=.8:
        return old.Action("hold",e,style="protect",reason="event_risk")
    mark = v.mark if side>0 else v.mark*(1+x.spread/10000)
    profit = side*(mark-p.price)/p.width
    peak = point.pulse.pivot==1 and point.pulse.bucket!=b.last_pivot
    protect = method in ("guard","harvest","combined")
    if protect and profit>0 and peak:
        b.last_pivot = point.pulse.bucket
        if method!="guard" and not b.sliced:
            return old.Action("reduce",e,style="protect",reason="harvest")
        return old.Action("hold",e,style="protect",reason="volume_peak")
    if protect and profit>.45 and x.timing.short==-side:
        return old.Action("hold",e,style="protect",reason="opposition")
    if method in ("scale","combined"):
        if p.units>b.core and (peak or x.timing.short==-side):
            # Sell the tactical units only. The core retains its protective stop.
            return old.Action("reduce",e,style="protect",reason="satellite")
        if (p.units<=b.core and profit>0 and v.h4==v.day==side and
                point.phase in ("resuming","early_recovery") and
                x.timing.setup==x.timing.execution==side and point.macro(side)!="against"):
            return old.Action("add",e,fraction=.16,style="trend",reason="restore")
    return old.Action("hold",e,style=p.style,reason="maintain")


def recover(b, point, option):
    if not b.stopped or not point or b.recovery_gap:
        return False
    _,price,side = b.stopped
    v,x = point.route.view,point.candidate
    mark = v.mark if side>0 else v.mark*(1+x.spread/10000)
    return (side*(mark-price)>=0 and v.day==v.h4==side and
            x.timing.setup==x.timing.execution==side and point.macro(side)!="against"
            and (x.macro_risk is None or x.macro_risk<.8))


def incomplete(bars, at, since=None):
    start = max(at,since or at)
    part = [bar for bar in bars if bar[0]>=start]
    return (len(part)!=(at+900-start)//60 or any(
        q[0]!=start+i*60 or q[5]<0 or q[6] is None for i,q in enumerate(part)))


def settle(steps, panels, index, option, cfg):
    """Independent alternative. Never splice another alternative's balance or fills."""
    b = Book(cfg)
    s,side = option.symbol,option.side
    start,_,_,paths = steps[index]
    initial = panels[index][s]
    first = paths.get(s,())
    delay = signal_delay(option,initial,first)
    if option.wait<0 and delay is None and (len(first)<14 or any(
            q[0]!=start+i*60 or q[6] is None or q[5]!=0 for i,q in enumerate(first[:14]))):
        b.censor = "missing_confirmation"
    reason = "unconfirmed" if delay is None else "pending"
    management = option.management
    retry = management in ("retry","combined")
    if delay is not None:
        j = index+int(delay==15)
        if j>=len(steps) or steps[j][0]!=start+900*(j-index):
            b.censor = "no_clock"
        else:
            at = start+delay*60
            point = panels[j].get(s)
            if steps[j][1]:
                reason = "expired"
            elif not point or not point.route.fx or point.route.fx<=0:
                reason = "unavailable"
            elif delay and (point.route.view.day==point.route.view.h4==-side or
                            (point.candidate.macro_risk is not None and point.candidate.macro_risk>=.8)):
                reason = "refuted"
            else:
                if delay<15 and delay>0 and (not first or first[0][0]!=start):
                    b.censor = "missing_prefix"
                a = old.Action("open",point.evidence(side),fraction=option.size,
                               style="trend",reason="entry")
                for k in range(j,len(steps)):
                    if b.censor:
                        break
                    tick,terminal,_,paths = steps[k]
                    p = panels[k].get(s)
                    slot = at if k==j else tick
                    if k!=j:
                        if b.position:
                            a = manage(b,p,option,terminal)
                        elif not retry or not b.stopped or b.entries>=2 or terminal:
                            break
                        elif b.recovery_gap or tick!=steps[k-1][0]+900:
                            b.censor = "missing_recovery"
                            break
                        elif recover(b,p,option):
                            a = old.Action("open",p.evidence(side),fraction=option.size,
                                           style="trend",reason="reentry")
                        else:
                            b.recovery_gap = incomplete(paths.get(s,()),tick)
                            continue
                    bars = paths.get(s,())
                    if slot!=tick:
                        bars = [bar for bar in bars if bar[0]>=slot]
                    if (not bars or bars[0][0]!=slot or bars[0][5]<0 or bars[0][6] is None or
                            len(bars)<2 or bars[1][0]!=slot+60 or bars[1][5]<0):
                        if b.position or a.kind=="open":
                            b.censor = "missing_window"
                            break
                    b.execute(slot,a,{s:bars},RULE)
                    if b.stopped and retry and b.entries<2:
                        b.recovery_gap = incomplete(paths.get(s,()),tick,b.exits[-1][0])
                    if k==j:
                        reason = "filled" if b.entries else "budget" if b.counts["budget"] else "unfilled"
                    if not b.position and (not b.stopped or not retry or b.entries>=2):
                        break
    if b.position and not b.censor:
        b.censor = "unresolved"
    recoveries = []
    if b.stopped or any(tr["reason"]=="stop" for tr in b.trades):
        for row in replay.aftermath(steps,dict(exits=b.exits)):
            if row[2]=="stop":
                recoveries.append(dict(at=row[0],recovered=row[4],best=row[6],end=row[7],
                                       censored=row[8] or row[7] is None))
    return dict(net=None if b.censor else b.net,reason=b.censor or reason,entries=b.entries,
                cost=b.spread+b.fees,dd=b.dd,exposure=b.exposure,minutes=b.counts["minutes"],
                loss=b.loss,peak=b.peak,floor=b.floor,overrun=b.loss>b.limit+1e-7,trades=b.trades,fills=b.fills,
                recovery=recoveries,delay=delay)


def experiment(steps,panels,cfg):
    """Record the whole menu before examining each alternative's outcome."""
    observations = []
    for i,(at,terminal,menus,_) in enumerate(steps):
        if terminal:
            break
        present = panels[i]
        missing = sorted({e.route.symbol for e in menus["legacy"]}-set(present))
        candidates = []
        for s,p in sorted(present.items()):
            options = offers(p,at)
            if not options:
                missing.append(s)
            for action in options:
                candidates.append((features(p,action,at),action))
        outcomes = [settle(steps,panels,i,opt,cfg) for _,opt in candidates]
        observations.append(dict(at=at,missing=missing,menu=[x for x,_ in candidates],outcomes=outcomes))
    return observations
