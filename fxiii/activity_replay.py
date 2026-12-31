"""Executable-side paper replay. Rollovers, financing and depth remain unobserved."""
from copy import copy
from . import timeframes

from . import activity_policy as policy, episode_replay as prev, episode_policy as old
from . import event_paths, mt4_bars as mt, macro_replay, fundamentals as fund


def align(bars,quotes):
    """Preserve the parent opportunity clock including missing execution data."""
    if not bars:
        return []
    j = int(quotes["t"].searchsorted(bars[0][0]))
    part = quotes[j:j+len(bars)]
    if len(part)==len(bars) and all(b[0]==q for b,q in zip(bars,part['t'])):
        return [(b[0],*q[1:5],b[5],*q[5:9]) if abs(q[1]-b[1])<1e-8 else (*b,None,None,None,None)
                for b,q in zip(bars,part.tolist())]
    available = {x[0]:x for x in quotes[j:int(quotes["t"].searchsorted(bars[-1][0]+1))].tolist()}
    return [(b[0],*available[b[0]][1:5],b[5],*available[b[0]][5:9]) if b[0] in available and abs(available[b[0]][1]-b[1])<1e-8
            else (*b,None,None,None,None) for b in bars]


class Book(prev.Book):
    def __init__(self,cfg):
        # Only explicit additional friction; the quote spread is already in realized prices.
        super().__init__({**cfg,"fee":cfg["friction"]})
        self.spread = self.half = self.exposure = 0.
        self.later = "hold"
        self.fills = []

    def close(self,t,price,why,partial=False):
        p = self.position
        units = p.units
        super().close(t,price,why,partial)
        if units!=p.units:
            self.spread += self.half*(units-p.units)*p.fx
            self.fills.append((t,p.symbol,-p.side,price,units-p.units,why,self.half))
            if not self.position:
                self.later = "hold"

    def buy_or_sell(self,t,a,q):
        p = self.position
        n = p.units if p else 0
        side = a.evidence.route.side
        price = q[6] if side>0 else q[1]
        super().enter(t,a,price)
        if self.position and self.position.units>n:
            diff = self.position.units-n
            self.spread += (q[6]-q[1])*.5*diff*self.position.fx
            self.fills.append((t,self.position.symbol,side,price,diff,a.reason,(q[6]-q[1])*.5))

    def touch(self,bar):
        if bar[6] is None:
            self.censor = "no_quote"
            return
        self.half = (bar[6]-bar[1])*.5
        self.exposure += self.reserve()
        if self.position.side<0:
            bar = (bar[0],*bar[6:10],bar[5])
        super().touch(bar[:6])

    def execute(self,at,a,paths,rule):
        pos = self.position
        bars = paths.get(pos.symbol,()) if pos else ()
        if pos and not bars and event_paths.open_session(at):
            # The parent gap marker at the next available bar governs closure.
            self.counts["missing_block"] += 1
        if pos and bars and bars[0][0]==at:
            self.touch(bars[0])
            if self.censor or not self.position:
                return
        t = at+60

        def quote(block):
            if len(block)<2 or block[0][0]!=at or block[1][0]!=t or not event_paths.open_session(t):
                return None
            q = block[1]
            if q[6] is None:
                self.censor = "no_quote"
                return None
            return q

        if pos:
            q = quote(bars)
            if self.censor:
                return
            if q:
                self.half = (q[6]-q[1])*.5
                price = q[1] if pos.side==1 else q[6]
                if pos.side*(price-pos.stop)<=0:
                    self.close(t,price,"stop")
                    return
                if a.kind in ("exit","rotate","flip"):
                    self.close(t,price,a.reason)
                else:
                    self.manage(a,rule)
                    if a.kind=="reduce":
                        self.close(t,price,"reductions",True)
                    elif a.kind=="add":
                        self.buy_or_sell(t,a,q)
            elif a.kind!="hold":
                self.counts["unfilled"] += 1
        if a.kind in ("open","rotate","flip") and not self.position:
            q = quote(paths.get(a.evidence.route.symbol,()))
            if q:
                self.buy_or_sell(t,a,q)
            else:
                self.counts["unfilled"] += 1
        if self.position:
            for bar in paths.get(self.position.symbol,()):
                if bar[0]>=t:
                    self.touch(bar)
                    if not self.position or self.censor:
                        break

    def fork(self):
        replica = copy(self)
        replica.position = copy(self.position)
        replica.counts = self.counts.copy()
        replica.actions,replica.exits,replica.fills = [],[],[]
        return replica


def decode(record,cfg,tape,signals,model,timeline=None):
    steps = []
    for at,terminal,routes,paths in record:
        server = mt.broker_time(at)
        ctx, timings = {}, {}
        for s,*_ in routes:
            c = signals.get((s,server//3600*3600))
            if c is None:
                continue
            rows = tape[s]
            j = int(rows["t"].searchsorted(at-60))
            if j<len(rows) and rows[j]["t"]==at-60:
                timings[s] = timeframes.closed_timing(rows,j+1,at)
                q = rows[j]
                bid,ask = float(q["bc"]),float(q["ac"])
                ctx[s] = c._replace(spread=10000*(ask-bid)/bid)
        menu = [old.outlook(old.Route(*r[:-1],old.View(*r[-1])),cfg["fee"]) for r in routes]
        menus = {mask:policy.candidates(menu,ctx,model,mask,timings) for mask in policy.inputs.MASKS}
        menus["legacy"] = menu
        menus["macro"] = timeline.at(at) if timeline is not None else None
        actual = {s:align(bars,tape[s]) for s,bars in paths.items()}
        steps.append((at,terminal,menus,actual))
    return steps


def reason(a,menu,rule):
    # Choices and runner-up diagnostics are recorded before any future bar is inspected.
    rows = []
    for x in menu:
        value,e,_ = policy.rank(x,rule)
        rows.append((e.route.symbol,e.route.side,value,x.state,x.forecasts,x.phase,x.source,
                     x.direction,x.support,x.failure,x.pressure,x.cost,
                     policy.center(x,rule),x.timing,policy.timing(x,e.route.side,rule),
                     policy.timeframe_phase(x)))
    return (a.kind,a.reason,a.mode,a.score,a.style,
            a.evidence.route.symbol if a.evidence else None,rows)


def attach(x,record,at):
    symbol=x.ev.route.symbol
    if "pairs" in record:
        m=record["pairs"].get(symbol)
    elif "version" in record:
        m=fund.pair(record,symbol,at)
    else:
        return x._replace(macro=macro_replay.contrast(record,symbol,at))
    view=fund.evaluate(m,symbol,at,offline=True)
    return x._replace(macro=view["pressure"],macro_risk=view["risk"]) if view else x


def play(steps,rule,cfg,legacy,detail=False,branch=None,trace=None):
    if branch is None:
        b = Book(cfg)
        start,signature = 0,None
    else:
        start,b,signature = branch
    legacy_mode = rule.name=="legacy"
    forks = []
    sources = []
    for i in range(start,len(steps)):
        at,terminal,menus,paths = steps[i]
        menu = menus["legacy" if legacy_mode else rule.mask]
        if legacy_mode:
            check,signature = old.trigger(at,menu,signature,b)
            a = old.review(at,menu,b,old.Rule("full"),legacy,terminal) if check or terminal else old.Action("hold")
        else:
            record = menus.get("macro") if rule.macro_weight else None
            if record:
                menu = [attach(x,record,at) for x in menu]
            if rule.name=="full":
                b.counts["pair_observations"] += len(menu)
                b.counts["paired_macro"] += sum(x.macro is not None for x in menu)
            macro_id = record["id"] if record and any(x.macro is not None for x in menu) else None
            new = (macro_id,tuple((x.ev.route.symbol,x.state,x.phase,x.failure and rule.name!="no_order",x.direction>0,
                    policy.center(x,rule),x.timing[:3] if rule.timing else None,
                    x.ev.route.view.h4,x.ev.route.view.hour,x.ev.route.view.day,x.ev.route.view.week)
                    for x in menu))
            event = not signature or new!=signature or b.waiting or b.stopped
            check = (event and rule.name!="clock") or at%3600==0
            signature = new
            a = policy.review(at,menu,b,rule,terminal) if check or terminal else old.Action("hold")
        if check or terminal:
            b.counts["reviews"] += 1
            b.counts[a.kind+"_decisions"] += 1
            if a.kind in ("pass","wait"):
                b.counts["skip_"+a.reason] += 1
            if not legacy_mode and a.evidence:
                route = a.evidence.route
                item = next(x for x in menu if x.ev.route.symbol==route.symbol)
                b.counts["center_"+policy.center(item,rule)] += 1
                b.counts["phase_"+policy.timeframe_phase(item)] += 1
                b.counts["timing_"+policy.timing(item,route.side,rule)] += 1
            if detail and not legacy_mode:
                b.actions.append((at,*reason(a,menu,rule)))
                if not legacy_mode and macro_id:
                    sources.append((at,macro_id,[(x.ev.route.symbol,x.macro) for x in menu]))
                p = b.position
                if p and not terminal and (a.kind!="hold" or (a.style and a.style!=p.style)):
                    shadow = b.fork()
                    shadow.execute(at,old.Action("hold"),paths,rule)
                    other = None if shadow.censor else play(steps,rule,cfg,legacy,branch=(i+1,shadow,signature))["net"]
                    forks.append((at,a.kind if a.kind!="hold" else a.style,p.symbol,other))
        if trace is not None:
            route=a.evidence.route if a.evidence else None
            trace.append((a.kind,route.symbol if route else None,route.side if route else None,a.fraction,a.style))
        b.execute(at,a,paths,rule)
        if b.censor:
            break
    if b.position and not b.censor:
        b.censor = "unresolved"
    if b.loss>b.limit+1e-7:
        b.counts["overrun"] += 1
    return dict(net=None if b.censor else b.net,partial=b.net,fees=b.fees+b.spread,
                spread=b.spread,friction=b.fees,exposure=b.exposure,dd=b.dd,floor=b.floor,
                peak=b.peak,loss=b.loss,entries=b.entries,counts=b.counts,exits=b.exits,
                censor=b.censor,actions=b.actions,macro_sources=sources,fills=b.fills if detail else [],forks=forks)


def aftermath(steps,result):
    """Post-close observations. A stop recovery is checked on the liquidation side."""
    records = []
    for t,s,why,gain,peak,trough,minutes,style,source,price,side,width in result["exits"]:
        stamp = end = support = half = second = None
        best = None
        broken = False
        for at,_,menus,paths in steps:
            if at+900<=t:
                continue
            for q in paths.get(s,()):
                if q[0]<t:
                    continue
                if q[5]<0 or q[6] is None:
                    broken = True
                    break
                end = side*((q[4] if side==1 else q[9])-price)/width
                best = max(best,end) if best is not None else end
                if peak>0 and end<=peak*.5 and half is None:
                    half = q[0]+60
                if half is not None and end>peak and second is None:
                    second = q[0]+60
                if end>=0 and stamp is None:
                    stamp = q[0]+60
                    support = next((x.support*side for x in menus["full"] if x.ev.route.symbol==s),None)
            if broken:
                break
        records.append((t,s,why,gain,stamp,support,best,end,broken,half,second))
    return records
