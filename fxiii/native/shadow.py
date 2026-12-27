"""Fx_II e1fd145 disagreement_research.py: G〜Lの純粋候補計算。"""
import math, statistics
from dataclasses import replace
from .quality import POLICY as AI_POLICY,RISK_POLICY,forecasts,risk
from .sizing import research_plan,TRIAL_RISK,TRIAL_CONFIDENCE
from .economics import DAILY_BASES,cash
TRAIN,HOLDOUT=30,20

POLICY='disagreement_shadow_v1'

STRATEGIES=('G_FUND','H_TECH','I_HORIZON','J_DIVERGENCE','K_PROPAGATION','L_ADAPTIVE')

FIXED=STRATEGIES[:-1]

PRE_VARIANTS=('PRE-BE','PRE-ATR','PRE-50')

def number(x):return type(x) in (int,float) and math.isfinite(x)

def sign(side):
    if side not in ('BUY','SELL'):raise ValueError('Invalid side')
    return 1 if side=='BUY' else -1

def horizon(v,h,now):
    at=v.get('at')
    if v.get('quality_phase')!=AI_POLICY or not number(at) or not 0<=now-at<min(7200,h*60):
        raise ValueError('Horizon origin missing or expired')
    p=forecasts(v.get('horizon_forecasts'))[str(h)]
    if p['direction']=='UNKNOWN':raise ValueError('Horizon direction unknown')
    return p

def signed(p):return {'BUY':1,'SELL':-1,'NEUTRAL':0}[p['direction']]*p['confidence']

def safe_context(ctx,now):
    for kind in ('fundamental','technical'):
        v=ctx.get(kind,{})
        if v.get('server_verified') is not True:raise ValueError(kind+' server provenance unavailable')
        if v.get('assessment')!='sufficient' or v.get('direction') not in ('BUY','SELL','NEUTRAL'):
            raise ValueError(kind+' context insufficient')
        if not number(v.get('at')) or not 0<=now-v['at']<=7200:raise ValueError(kind+' context stale')
        flags=v.get('risk_flags')
        if not isinstance(flags,list) or any(not isinstance(x,str) or risk(x)>=2 for x in flags):
            raise ValueError(kind+' unresolved/material risk')

def aligned(f,t,h):return abs(f['at']-t['at'])<=min(300,h*60/4)

def regime(p):
    h,m=(p['frames'][k] for k in ('H1','H4'))
    if not all(number(v) for v in (h['atr_ratio'],m['atr_ratio'],h['adx'],m['adx'],h['ema20'],h['ema50'],m['ema20'],m['ema50'])):raise ValueError('Invalid regime evidence')
    if max(h['atr_ratio'],m['atr_ratio'])>1.5:return 'volatile'
    if min(h['adx'],m['adx'])>=25 and (h['ema20']-h['ema50'])*(m['ema20']-m['ema50'])>0:return 'trend'
    return 'range_or_transition'

def hypothesis(strategy,side,p,ctx,prior,model,c,now,floor,anchor=None):
    safe_context(ctx,now)
    if regime(p)=='volatile':raise ValueError('High volatility')
    f,t=(ctx[k] for k in ('fundamental','technical'))
    h=p['frames']['H1'];sgn=sign(side);atr=h['atr']
    if not number(atr) or atr<=0:raise ValueError('Invalid ATR')
    def require(v):
        if v['direction']!=side or v['confidence']<floor:raise ValueError('Selected forecast direction/confidence insufficient')
    if strategy=='G_FUND':
        v=horizon(f,240,now);require(v)
        return 4,atr,dict(source='fundamental',horizon=240,confidence=v['confidence'])
    if strategy=='H_TECH':
        v=horizon(t,60,now);require(v)
        return 1,atr,dict(source='technical',horizon=60,confidence=v['confidence'])
    if strategy=='I_HORIZON':
        long=horizon(f,240,now);short=horizon(t,60,now)
        if long['direction'] not in ('BUY','SELL') or short['direction'] not in ('BUY','SELL') or long['direction']==short['direction'] or min(long['confidence'],short['confidence'])<floor:
            raise ValueError('No supported cross-horizon opposition')
        if short['direction']==side:return 1,atr,dict(source='short_leg',long=long,short=short)
        early=horizon(t,15,now);require(early)
        if long['direction']!=side:raise ValueError('Recovery direction unavailable')
        return 4,atr,dict(source='recovery_leg',long=long,short=short,early=early)
    if strategy=='J_DIVERGENCE':
        if not aligned(f,t,60):raise ValueError('Same-horizon origins not aligned')
        a,b=horizon(f,60,now),horizon(t,60,now)
        oldf,oldt=(prior.get(k,{}) for k in ('fundamental','technical'))
        prev_at=prior.get('observed_at')
        if not number(prev_at) or not 0<now-prev_at<=3600:raise ValueError('Prior observation expired')
        safe_context(prior,prev_at)
        if not aligned(oldf,oldt,60):raise ValueError('Prior aligned evidence unavailable')
        oa,ob=horizon(oldf,60,prev_at),horizon(oldt,60,prev_at)
        if oa['direction'] not in ('BUY','SELL') or ob['direction'] not in ('BUY','SELL') or oa['direction']==ob['direction'] or min(oa['confidence'],ob['confidence'])<floor:
            raise ValueError('Prior opposition unavailable')
        if (f['at'],t['at'])==(oldf['at'],oldt['at']):raise ValueError('No new AI observation')
        before,after=abs(signed(oa)-signed(ob)),abs(signed(a)-signed(b))
        if before-after<.2 or sgn*(signed(a)+signed(b))<floor or not any(v['direction']==side and v['confidence']>=floor for v in (a,b)):
            raise ValueError('No directional divergence contraction')
        return 1,atr,dict(source='contraction',before=before,after=after,prior_at=prev_at)
    if strategy=='K_PROPAGATION':
        if model and model.get('usable') and number(model.get('close_utc')) and 0<=now-model['close_utc']<=300 and number(model.get('predicted_bp')) and sgn*model['predicted_bp']>0:
            move=sgn*math.expm1(model['predicted_bp']/10000)*h['close']
            return 1,min(atr,move),dict(source='validated_cross_fx',model=model)
        a=horizon(f,60,now);require(a);b=horizon(t,60,now)
        old=prior.get('fundamental',{});prev_at=prior.get('observed_at')
        if not number(prev_at) or not 0<now-prev_at<=3600 or not number(old.get('at')) or not old['at']<f['at'] or not t['at']<f['at']:
            raise ValueError('No fresh fundamental-first transition')
        safe_context(prior,prev_at)
        olda=horizon(old,60,prev_at)
        if olda['direction']==side or b['direction']==side or anchor is None:raise ValueError('No unreflected AI transition')
        if abs((c.bid+c.ask)/2-anchor)>.25*atr:raise ValueError('Price already moved from observed origin')
        return 1,atr,dict(source='fundamental_update_proxy',anchor=anchor,prior_at=prev_at)
    raise ValueError('Unknown shadow hypothesis')

def candidate(strategy,symbol,side,p,ctx,prior,model,c,reference,primary,settings,limits,now,anchor=None,selected=None):
    row=dict(strategy=strategy,symbol=symbol,side=side,eligible=False,policy=POLICY,risk_policy=RISK_POLICY,execution_enabled=False)
    try:
        if not reference or reference['basis'] not in DAILY_BASES:raise ValueError('Daily swap reference unavailable')
        floor=max(TRIAL_CONFIDENCE,settings.min_confidence)
        source=selected if strategy=='L_ADAPTIVE' else strategy
        if source not in FIXED:raise ValueError('Adaptive holdout gate not met')
        hours,move,evidence=hypothesis(source,side,p,ctx,prior,model,c,now,floor,anchor)
        row['opportunity_setup']=True
        h=p['frames']['H1']
        f,t=(ctx[k] for k in ('fundamental','technical'))
        deadline=(f['at']+14400 if source=='G_FUND' or (source=='I_HORIZON' and hours==4) else t['at']+3600 if source in ('H_TECH','I_HORIZON') else min(f['at'],t['at'])+3600 if source=='J_DIVERGENCE' else model['close_utc']+3600 if evidence['source']=='validated_cross_fx' else f['at']+3600)
        if deadline<=now:raise ValueError('Forecast deadline expired')
        limits=replace(limits,leverage_cap=min(limits.leverage_cap,2 if symbol=='MXNJPY' else 3))
        cap=min(limits.risk_cap,TRIAL_RISK[symbol])
        # Reserve 20% of allowed risk for costs, then check full combined risk.
        limits=replace(limits,risk_cap=cap*.8)
        plan=research_plan(c,limits,side,h['atr'],2,'open',spread_cap_pips=min(2.5,settings.max_spread_pips))
        daily=cash(reference,symbol,side,plan['lots'],c.size,primary)
        downside=max(0,-daily)
        cost=(.01 if symbol.endswith('JPY') else .0001)*c.size*plan['lots']*c.quote_to_jpy
        if plan['planned_loss_jpy']+downside+cost>limits.equity*cap+1e-8:raise ValueError('Combined risk exceeds limit')
        scenario=(.5*move-(c.ask-c.bid))*c.size*plan['lots']*c.quote_to_jpy-downside-cost
        if not number(scenario) or scenario<=0:raise ValueError('Nonpositive stressed price scenario')
        return dict(row,eligible=True,bar=h['t'],plan=plan,hours=hours,exit_target=deadline,daily_swap=daily,score_jpy=scenario,
                    stress_jpy=scenario,regime=regime(p),hypothesis=evidence,selected_strategy=source,
                    reference=reference,settlement_verified=False,stress_cost_jpy=cost,
                    reserved_negative_swap_jpy=downside,confidence_floor=floor)
    except (ValueError,KeyError,TypeError,ArithmeticError) as ex:return dict(row,reason=str(ex))

def pre_advance(side,entry,sl,tp,price,atr,variant,armed=False,peak=0):
    s=sign(side)
    if not number(peak) or peak<0:raise ValueError('Invalid peak')
    if variant not in PRE_VARIANTS or not all(number(v) and v>0 for v in (entry,sl,tp,price,atr)) or s*(entry-sl)<=0 or s*(tp-entry)<=0:raise ValueError('Invalid pre-target exit')
    gain=s*(price-entry);peak=max(0,peak,gain)
    was=bool(armed);threshold=.5*atr if variant=='PRE-BE' else atr
    armed=was or peak>=threshold
    kept=0 if variant=='PRE-BE' else max(0,peak-atr) if variant=='PRE-ATR' else .5*peak
    line=entry+s*kept if armed else None
    reason='SL' if s*(price-sl)<=0 else 'TP' if s*(price-tp)>=0 else 'PRE_TRAIL' if was and s*(price-line)<=0 else None
    return armed,peak,line,reason
