"""Non-overlapping research episodes with a shared cap and sequential minute execution."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import floor

from . import allocation, event_paths, mt4_bars as mt
from . import episode_policy as policy


@dataclass
class Holding:
    symbol: str
    side: int
    price: float
    width: float
    fx: float
    units: int
    size: float
    style: str
    stop: float
    peak: float = 0.
    trough: float = 0.

    def gross(self, mark):
        return self.units*self.fx*self.side*(mark-self.price)


class Book:
    """All monetary fields use JPY with conversion locked at observation, per episode."""
    def __init__(self,cfg):
        self.initial = cfg["initial"]
        self.limit = self.initial*allocation.LIMITS["risk"]
        self.fee,self.switch = cfg["fee"],cfg["switch"]
        self.position = self.waiting = self.stopped = None
        self.entries = self.net = self.fees = self.loss = 0
        self.peak = self.dd = self.floor = 0.
        self.counts = Counter()
        self.censor = ""
        self.actions = []
        self.exits = []
        self.trade = self.opened = 0
        self.origin = None

    def value(self, pnl=0.):
        equity = self.net+pnl
        self.floor = min(self.floor,equity)
        self.peak = max(self.peak,equity)
        self.dd = max(self.dd,self.peak-equity)

    def reserve(self):
        p = self.position
        return max(0.,-p.gross(p.stop)) if p else 0.

    def charge(self, fee):
        self.net -= fee
        self.fees += fee
        self.loss += fee

    def enter(self,t,a,price,opposite=False):
        r = a.evidence.route
        side = -r.side if opposite else r.side
        p = self.position
        if not r.fx or (p and (p.symbol!=r.symbol or p.side!=side)):
            self.counts["unavailable"] += 1
            return
        width = p.width if p else r.view.width
        stop = p.stop if p else price-side*width
        risk = max(0.,side*(price-stop))
        cost = self.fee+(self.switch if self.entries else 0.)
        used = p.units if p else 0
        room = self.limit-self.loss-self.reserve()
        cap = self.initial*allocation.LIMITS["currency"]/(price*r.fx)-used
        cap = min(cap, allocation.PAPER.size*allocation.PAPER.maximum-used)
        budget = min(room,self.limit*a.fraction)
        units = min(cap,budget/(r.fx*(risk+price*cost/10000)))
        lot = int(allocation.PAPER.size*allocation.PAPER.step)
        units = floor(units/lot)*lot
        if units<allocation.PAPER.size*allocation.PAPER.minimum:
            self.counts["budget"] += 1
            return
        if p is None:
            self.trade,self.opened = self.net,t
            self.origin = (a.reason, price, side, width)
            self.position = Holding(r.symbol,side,price,width,r.fx,units,a.fraction,a.style,stop)
            self.entries += 1
            self.counts[a.reason] += 1
        else:
            p.price = (used*p.price+units*price)/(used+units)
            p.units += units
            p.size += a.fraction
            self.counts["adds"] += 1
        self.charge(price*units*r.fx*cost/10000)
        self.waiting = self.stopped = None
        self.value(self.position.gross(price))

    def partial_units(self,p,why):
        unit = int(allocation.PAPER.step*allocation.PAPER.size)
        return (p.units//(2*unit))*unit

    def close(self,t,price,why,partial=False):
        p = self.position
        n = self.partial_units(p,why) if partial else p.units
        if not n:
            return
        pnl = p.gross(price)*n/p.units
        self.net += pnl
        self.loss += max(0.,-pnl)
        self.counts[why] += 1
        p.size *= 1-n/p.units
        p.units -= n
        if p.units:
            return
        gain = self.net-self.trade
        self.exits.append((t,p.symbol,why,gain,p.peak,p.trough,(t-self.opened)/60,p.style,*self.origin))
        if why=="stop" and gain<0:
            self.stopped = (p.symbol,p.price,p.side)
            self.counts["stopped_loss"] += 1
        self.position = None
        self.value()

    def touch(self,bar):
        p = self.position
        t,o,h,l,c,gap = bar
        if gap<0:
            self.censor = "gap"
            return
        self.counts["short_gap"] += gap
        self.counts["minutes"] += 1
        low,high = (l,h) if p.side==1 else (h,l)
        distance = p.side*(low-p.stop)
        if distance<=0:
            fill = min(o,p.stop) if p.side==1 else max(o,p.stop)
            p.trough = min(p.trough,p.side*(fill-p.price)/p.width)
            self.close(t+60,fill,"stop")
            return
        if p.style in ("bracket","turn") and p.side*(high-p.price)>=1.5*p.width:
            p.peak = max(p.peak,1.5)
            self.close(t+60,p.price+p.side*1.5*p.width,"target")
            return
        p.peak = max(p.peak,p.side*(high-p.price)/p.width)
        p.trough = min(p.trough,p.side*(low-p.price)/p.width)
        self.value(p.gross(c))

    def manage(self,a,rule):
        p = self.position
        if not p or not a.style or not a.evidence:
            return
        if p.style!=a.style:
            cost = self.switch*p.units*p.price*p.fx/10000
            if self.loss+self.reserve()+cost<=self.limit:
                self.charge(cost)
                self.counts[p.style+"->"+a.style] += 1
                self.counts["transitions"] += 1
                p.style = a.style
        if p.style in ("protect","swing","trend"):
            mark = a.evidence.route.view.mark
            k = rule.trail*{"protect":.5,"swing":1.35,"trend":1.}[p.style]
            if p.side*(mark-p.price)>p.width*.5 or p.style=="protect":
                p.stop = p.side*max(p.side*p.stop,p.side*mark-p.width*k)

    def execute(self,at,a,paths,rule):
        """Decide before looking up presence of the fill. Stops during lag cancel the action."""
        p = self.position
        held = paths.get(p.symbol,[]) if p else []
        if p and held and held[0][0]==at:
            self.touch(held[0])
            if self.censor or not self.position:
                return
        t = at+60
        def fill(bars):
            if len(bars)>=2 and bars[0][0]==at and bars[1][0]==t and event_paths.open_session(t):
                return bars[1][1]
        quote = fill(held) if p else None
        if p and quote and p.side*(quote-p.stop)<=0:
            self.close(t,quote,"stop")
            return
        if p and a.kind in ("reduce","exit","rotate","flip","add","hold") and quote:
            if a.kind in ("exit","rotate","flip"):
                self.close(t,quote,a.reason)
            else:
                self.manage(a,rule)
                if a.kind=="reduce":
                    self.close(t,quote,"reductions",True)
                elif a.kind=="add":
                    self.enter(t,a,quote)
        elif p and a.kind!="hold":
            self.counts["unfilled"] += 1
        if a.kind in ("open","rotate","flip") and not self.position:
            price = fill(paths.get(a.evidence.route.symbol,[]))
            if price:
                self.enter(t,a,price,rule.name=="opposite" or a.kind=="flip")
            else:
                self.counts["unfilled"] += 1
        if self.position:
            for bar in paths.get(self.position.symbol,()):
                if bar[0]>=t:
                    self.touch(bar)
                    if not self.position or self.censor:
                        break


def play(steps,rule,learned,cfg,detail=False):
    b = Book(cfg)
    signature = None
    mode = None
    for at,terminal,menus,paths in steps:
        variant = -1 if rule.name=="price" else rule.omit if rule.omit in (1,2,4,9) else 0
        menu = menus[variant]
        check,signature = policy.trigger(at,menu,signature,b)
        if check or terminal:
            a = policy.review(at,menu,b,rule,learned,terminal)
            b.counts["reviews"] += 1
            b.counts[a.kind+"_decisions"] += 1
            if a.mode:
                b.counts["mode_"+a.mode] += 1
                b.counts["mode_changes"] += int(bool(mode and mode!=a.mode))
                mode = a.mode
            if a.kind in ("pass","wait"):
                b.counts["skip_"+a.reason] += 1
            if detail:
                ev = a.evidence
                b.actions.append((at,a.kind,a.reason,a.mode,a.style,a.score,
                                  ev.route.symbol if ev else None,b.net,b.loss,b.reserve(),
                                  [(x.route.symbol,x.probabilities,policy.evaluate(x,rule,policy.method(rule,x,learned)))
                                   for x in menu]))
        else:
            a = policy.Action("hold")
        b.execute(at,a,paths,rule)
        if b.censor:
            break
    if b.position and not b.censor:
        b.censor = "unresolved"
    if b.loss>b.limit+1e-7:
        b.counts["overrun"] += 1
    return dict(net=None if b.censor else b.net,partial=b.net,fees=b.fees,
                dd=b.dd,floor=b.floor,peak=b.peak,loss=b.loss,entries=b.entries,
                counts=b.counts,exits=b.exits,censor=b.censor,actions=b.actions)


def decode(record,cfg):
    rows = []
    for at,terminal,routes,paths in record:
        evidence = [policy.Route(*r[:-1],policy.View(*r[-1])) for r in routes]
        menus = {k:[policy.outlook(r,cfg["fee"],k) for r in evidence] for k in (0,1,2,4,9,-1)}
        rows.append((at,terminal,menus,paths))
    return rows


def fit(results):
    groups = defaultdict(lambda:defaultdict(list))
    for meta,books in results:
        if all(books[k]["net"] is not None for k in policy.METHODS):
            for k in policy.METHODS:
                groups[meta["regime"]][k].append(books[k]["net"])
    model = {}
    for regime,scores in groups.items():
        if min(map(len,scores.values()))>=20:
            model[regime] = max(scores,key=lambda k:sum(scores[k]))
    return model


def summarize(results,names):
    totals = {}
    for name in names:
        z, counts, weeks, currencies, years = Counter(),Counter(),Counter(),Counter(),Counter()
        peak = equity = dd = 0.
        for meta,books in results:
            b = books[name]
            x = b["net"]
            counts.update(b["counts"])
            if x is None:
                z[b["censor"]] += 1
                continue
            z.update(n=1,net=x,active=int(b["entries"]>0),positive=int(x>0),cost=b["fees"],
                     trades=len(b["exits"]),wins=sum(t[3]>0 for t in b["exits"]),
                     time=b["counts"].get("minutes",0),stress=x-2*b["fees"],double=x-b["fees"],
                     positive_peak=b["peak"],giveback=b["peak"]-x)
            dd = max(dd,b["dd"],peak-equity-b["floor"])
            peak = max(peak,equity+b["peak"])
            equity += x
            weeks[str(meta["week"])] += x
            currencies[meta["anchor"][0]] += x
            years[meta["year"]] += x
            ref = books["full"]
            if ref["net"] is not None:
                delta = ref["net"]-x
                z.update(paired=1,delta=delta,better=int(delta>0),worse=int(delta<0),
                         missed=max(0.,x) if not ref["entries"] else 0.,
                         avoided=max(0.,-x) if not ref["entries"] else 0.)
        z.update(drawdown=dd,ex_week=z["net"]-max(weeks.values(),default=0),
                 ex_currency=z["net"]-max(currencies.values(),default=0))
        z["capture"] = z["net"]/z["positive_peak"] if z["positive_peak"] else None
        z["per_hour"] = z["net"]*60/z["time"] if z["time"] else None
        totals[name] = dict(stats=z,counts=counts,years=years,weeks=weeks,currencies=currencies)
    return totals
