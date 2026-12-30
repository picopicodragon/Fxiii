"""Fx_II e1fd145 profit_trailing/exit_research_v2: 決済条件のみ・IOなし。"""
import math
from ..mesh.trailing import advance, VARIANTS
from .shadow import PRE_VARIANTS,pre_advance
from . import rollover

PRIMARY='TR-20'

NO_TIME='TR-20-NO-TIME'

UNTIMED_VARIANTS={v+'-NO-TIME':v for v in ('TR-10','TR-20','TR-30','TR-40','TR-ATR')}

THESIS_VARIANTS={'TR-20-FUND-REV':'TR-20','TR-20-FUND-CONF':'TR-20','TR-20-MOOD-REV':'TR-20','TR-20-FUND-OR-MOOD':'TR-20','TR-20-FUND-NEUTRAL':'TR-20','TR-20-FUND-AND-MOOD':'TR-20'}


TIMED_THESIS={'TR-20-FUND-REV-TIMED':'TR-20','TR-20-FUND-OR-FRESH-MOOD-TIMED':'TR-20'}

UNTIMED_VARIANTS.update(THESIS_VARIANTS)
THESIS_VARIANTS.update(TIMED_THESIS)

def thesis_reason(r,contexts,moods,now):
    variant=r['variant']
    if variant not in THESIS_VARIANTS:return None
    f=(contexts or {}).get(r['symbol'],{}).get('fundamental',{})
    opp='SELL' if r['side']=='BUY' else 'BUY'
    at=f.get('at')
    verified=f.get('server_verified') is True and f.get('assessment')=='sufficient' and type(at) in (float,int) and r['opened']<at<=now and now-at<=7200
    conf=f.get('confidence')
    rev=verified and f.get('direction')==opp and type(conf) in (int,float) and conf>=.65
    weak=verified and type(conf) in (int,float) and 0<=conf<.6
    mood=(moods or {}).get(r['symbol'],{})
    mood_rev=mood.get('state')==('down' if r['side']=='BUY' else 'up')
    if variant in TIMED_THESIS and rev:return 'FUND_REV'
    if variant=='TR-20-FUND-OR-FRESH-MOOD-TIMED' and mood_rev and all(type((mood.get(frame) or {}).get('closed_at')) in (int,float) and r['opened']<(mood[frame]['closed_at'])<=now and now-mood[frame]['closed_at']<=limit for frame,limit in (('D1',4*86400),('H4',8*3600))):return 'MOOD_REV'
    if variant=='TR-20-FUND-NEUTRAL' and verified and f.get('direction')=='NEUTRAL' and type(conf) in (int,float) and conf>=.65:return 'FUND_NEUTRAL'
    if variant=='TR-20-FUND-AND-MOOD' and rev and mood_rev and all(r['opened']<(mood.get(frame) or {}).get('closed_at',0)<=now for frame in ('D1','H4')):return 'FUND_AND_MOOD'
    if variant in ('TR-20-FUND-REV','TR-20-FUND-OR-MOOD') and rev:return 'FUND_REV'
    if variant=='TR-20-FUND-CONF' and weak:return 'FUND_CONF'
    if variant in ('TR-20-MOOD-REV','TR-20-FUND-OR-MOOD') and mood_rev:return 'MOOD_REV'
    return None

def partial_exit_reason(p,t,net,peak,declines):
    risk=p['risk']; arm=p['arm']; held=t-p['entry_at']
    if net<=-risk: return 'common_stop'
    if p['deadline'] is not None and t>=p['deadline']: return 'time_limit'
    if arm=='THESIS' and p['thesis_at'] is not None and t>p['thesis_at']: return 'thesis_invalidated'
    if arm=='TRAIL' and peak>=risk and peak-net>=risk/2: return 'trailing_profit'
    if arm=='TARGET' and net>=1.5*risk: return 'profit_target'
    limit=1800 if p['deadline'] is None else max(180,min(1800,(p['deadline']-p['entry_at'])/3))
    if arm=='STAGNATION' and held>=limit and peak<.25*risk: return 'stagnation'
    if arm=='EXHAUSTION' and declines>=2 and peak>=.75*risk and peak-net>=.35*risk: return 'exhaustion'
    if arm=='REVERSAL' and declines>=2 and peak-net>=.75*risk: return 'reversal'
    if arm=='ADAPTIVE':
        if p['regime']=='trend' and peak>=risk and peak-net>=.75*risk: return 'adaptive_trend_trail'
        if p['regime']=='range' and net>=risk: return 'adaptive_range_target'
        if p['deadline'] is not None and p['regime']=='mixed' and held>=limit: return 'adaptive_mixed_time'
    if arm=='PARTIAL' and p['part_at'] is not None and peak-net>=risk/2: return 'partial_remainder_trail'
    if arm=='BREAKEVEN' and peak>=risk and net<=0: return 'breakeven_trigger'
    return None

def advance_native(position, quote, now, *, contexts=None,moods=None):
    """旧仮想帳簿と同じ出口条件。1観測ずつ、実測約定価格で返す。
    期限なしは観測終了時に未決済のまま保持。口座・MT4操作なし。
    """
    if position["execution_enabled"] is not False or position.get("closed") is not None:
        raise ValueError("invalid research position")
    if not all(type(x) in (int,float) and math.isfinite(x) for x in (quote["at"],quote["bid"],quote["ask"],now)) or not 0<quote["bid"]<=quote["ask"] or not position["opened"]<quote["at"]<=now or quote["at"]<=position.get("last_at",position["opened"]):
        raise ValueError("invalid observed exit quote")
    r=dict(position);at=quote["at"];v=r["variant"]
    untimed=v in UNTIMED_VARIANTS
    if (untimed or v in TIMED_THESIS) and r["strategy"]!="G_FUND":raise ValueError("G_FUND only")
    bid,ask=quote["bid"],quote["ask"]
    price=bid if r["side"]=="BUY" else ask
    if v in PRE_VARIANTS:
        armed,peak,line,reason=pre_advance(r["side"],r["entry"],r["sl"],r["tp"],price,r["atr"],v,r.get("armed",False),r.get("peak",0))
    else:
        variant=UNTIMED_VARIANTS.get(v,TIMED_THESIS.get(v,v))
        armed,peak,line,reason=advance(r["side"],r["entry"],r["sl"],r["tp"],price,variant,r["atr"],r.get("armed",False),r.get("peak",0))
    if reason is None and not untimed and at>=r["deadline"]:reason="TIME"
    if reason is None and (untimed or v in TIMED_THESIS):reason=thesis_reason(r,contexts,moods,at)
    if r["strategy"]=="E_ROLLOVER" and reason!="PRE_TRAIL":
        from types import SimpleNamespace
        reason=rollover.exit_reason(r,SimpleNamespace(bid=bid,ask=ask),at,reason)
    r.update(armed=armed,peak=peak,line=line,last_at=at)
    if reason:
        fx=(1 if r["side"]=="BUY" else -1)*(price-r["entry"])*r["size"]*r["lots"]*r["quote_to_jpy"]
        swap=r["daily_swap"]*max(0,int((at-r["opened"])//86400))
        if r["strategy"]=="E_ROLLOVER":swap=rollover.hypothetical_credit(r,at,reason)
        r.update(closed=at,exit=price,reason=reason,price_pnl_jpy=fx,nominal_carry_jpy=swap,broker_settlement_verified=False)
    return r

EXIT_ARMS = ("TIME", "THESIS", "TRAIL", "TARGET", "STAGNATION", "EXHAUSTION",
             "REVERSAL", "ADAPTIVE", "PARTIAL", "BREAKEVEN")


def partial_path(symbol,side,risk,deadline,quotes,*,carry_by_at=None):
    return exit_path(symbol, side, risk, deadline, quotes, arm="PARTIAL", carry_by_at=carry_by_at)


def exit_path(symbol, side, risk, deadline, quotes, *, arm, regime=None, thesis_at=None,
              carry_by_at=None, recorded_thesis_absent=False):
    """旧exit_research_v2 の共通決済経路。先頭気配での仮想約定から評価する。
    価格・スプレッド・1bp費用・キャリーを分離。期限前に終われば未決済。
    """
    from ..contracts import finite, pair
    if (not pair(symbol) or side not in ("BUY","SELL") or not finite(risk) or risk<=0
            or not quotes or arm not in EXIT_ARMS or not finite(deadline)):
        raise ValueError("invalid exit path")
    if arm == "ADAPTIVE" and regime not in ("trend", "range", "mixed"):
        return {"status":"missing", "reason":"unknown_regime", "execution":False}
    if arm == "THESIS" and not finite(thesis_at) and not (recorded_thesis_absent and thesis_at is None):
        return {"status":"missing", "reason":"thesis_evidence_required", "execution":False}
    sg=1 if side=="BUY" else -1
    from ..mesh.economics import valid
    if not all(valid(q) for q in quotes):raise ValueError("invalid quote")
    a=quotes[0]
    if deadline<=a["at"]:raise ValueError("invalid deadline")
    pip=.01 if symbol.endswith("JPY") else .0001
    if (a["ask"]-a["bid"])/pip>2.5:return {"status":"missing","reason":"entry_spread","execution":False}
    mid=(a["bid"]+a["ask"])/2
    initial=-(a["ask"]-a["bid"])/mid*10000-1
    if arm == "THESIS" and thesis_at is not None and thesis_at <= a["at"]:
        return {"status":"missing", "reason":"invalid_thesis_time", "execution":False}
    p={"risk":risk,"arm":arm,"deadline":deadline,"entry_at":a["at"],"part_at":None,
       "regime":regime,"thesis_at":thesis_at}
    peak=prev=initial;declines=0;last=a["at"];part=None
    carries=carry_by_at or {}
    for q in quotes[1:]:
        t=q["at"]
        if not last<t<=deadline+120 or t-last>120:return {"status":"missing","reason":"quote_gap_or_invalid","execution":False}
        last=t
        price=sg*((q["bid"]+q["ask"])/2-mid)/mid*10000
        spread=((a["ask"]-a["bid"])+(q["ask"]-q["bid"]))/2/mid*10000
        net=price-spread-1
        peak=max(peak,net);declines=declines+1 if net<prev else 0;prev=net
        reason=partial_exit_reason(p,t,net,peak,declines)
        if reason:
            carry=carries.get(t)
            if not finite(carry):
                carry = None
            if part:
                price=(price+part["price_bp"])/2;spread=(spread+part["spread_bp"])/2
                other=part["carry_bp"]
                carry=(carry+other)/2 if type(carry) in (int,float) and math.isfinite(carry) and type(other) in (int,float) and math.isfinite(other) else None
            return {"status":"closed","reason":reason,"exit_at":t,"partial":part,"price_bp":price,"spread_bp":spread,
                    "friction_bp":1,"net_price_bp":price-spread-1,"stress2_bp":price-2*(spread+1),
                    "stress3_bp":price-3*(spread+1),"nominal_carry_bp":carry,"execution":False}
        if arm == "PARTIAL" and part is None and net>=risk:
            p["part_at"]=t
            part={"at":t,"price_bp":price,"spread_bp":spread,
                  "carry_bp":carries.get(t) if finite(carries.get(t)) else None}
            peak=net
    return {"status":"pending","partial":part,"execution":False}
