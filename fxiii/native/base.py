"""Fx_II e1fd145 strategy_research.py: A〜Fの純粋候補計算。"""
import math
from dataclasses import replace
from . import pullback
from .quality import OBS as OBSERVATION_FLAGS,RISK_POLICY
from .sizing import research_plan,TRIAL_CONFIDENCE,TRIAL_RISK
from .economics import DAILY_BASES,cash,scenario,SWAP_WEIGHT

STRATEGIES=('A_TREND','B_LEAD','C_REVERSAL','D_CARRY','E_ROLLOVER','F_PULLBACK')

RESEARCH_POLICY='independent_context_v2'

def context_blockers(ctx):
    blockers=[];observations=[]
    for kind in ('fundamental','technical'):
        v=ctx.get(kind,{})
        if v.get('direction') not in ('BUY','SELL','NEUTRAL') or v.get('assessment')!='sufficient':blockers.append(kind+': insufficient/conflicting direction')
        for flag in v.get('risk_flags',[]):
            if flag in OBSERVATION_FLAGS:observations.append(kind+': '+flag)
            else:blockers.append(kind+': '+flag)
    return blockers,observations

def hypothesis(strategy,side,p,ctx,model):
    sign=1 if side=='BUY' else -1
    h,m=p['frames']['H1'],p['frames']['H4'];fast=p['frames']['M15']
    a=h['atr'];atr_ratio=max(h['atr_ratio'],m['atr_ratio'])
    if not math.isfinite(a) or a<=0 or not math.isfinite(atr_ratio):raise ValueError('Invalid volatility')
    f,t=(ctx.get(k,{}) for k in ('fundamental','technical'))
    opposing='SELL' if side=='BUY' else 'BUY'
    strong_adverse=any(v['adx']>=25 and sign*(v['ema20']-v['ema50'])<0 for v in (h,m))
    aligned=all(sign*(v['ema20']-v['ema50'])>0 for v in (h,m))
    if strategy=='A_TREND':
        if any(v.get('direction')!=side or v.get('assessment')!='sufficient' for v in (f,t)) or not aligned:raise ValueError('AI/EMA direction not aligned')
        if context_blockers(ctx)[0]:raise ValueError('AI context insufficient, conflicting or unresolved risk')
        return None
    # Independent numerical hypotheses, not relaxation of the broker dispatch gate.
    if atr_ratio>1.5:raise ValueError('High volatility')
    if strong_adverse:raise ValueError('Strong adverse trend')
    if context_blockers(ctx)[0]:raise ValueError('AI context insufficient, conflicting or unresolved risk')
    if f.get('direction')==opposing and f.get('confidence',0)>=.65:raise ValueError('Opposing macro direction')
    if strategy=='F_PULLBACK':
        return pullback.signal(side,p['frames'],p.get('pullback_prior',{}),model)['move']
    if strategy=='B_LEAD':
        if not model or not model.get('usable') or sign*model['predicted_bp']<=0:raise ValueError('No validated-direction lead hypothesis')
        return math.expm1(model['predicted_bp']/10000)*h['close']
    if strategy=='C_REVERSAL':
        extreme=(h['rsi']<=35 and h['close']<=h['bb_lower']) if sign>0 else (h['rsi']>=65 and h['close']>=h['bb_upper'])
        turn=sign*fast['change_pct']>0 and sign*(fast['macd']-fast['macd_signal'])>0
        if not extreme or not turn:raise ValueError('No overshoot and reversal confirmation')
        # Partial reversion to middle band, capped at one H1 ATR.
        return sign*min(a,abs(h['bb_middle']-h['close'])*.5)
    if strategy in ('D_CARRY','E_ROLLOVER'):
        if max(h['adx'],m['adx'])>=25 or abs(h['ema20']-h['ema50'])>a:raise ValueError('Not a quiet/range market')
        # Stress scenario: adverse H1 ATR quarter; no claim about probability.
        return -sign*(.10 if strategy=='E_ROLLOVER' else .25)*a
    raise ValueError('Unknown strategy')

def evaluate(strategy,symbol,side,p,c,ctx,model,reference,primary,settings,limits,now):
    blockers,observations=context_blockers(ctx)
    base=dict(strategy=strategy,symbol=symbol,side=side,eligible=False,risk_policy=RISK_POLICY,policy=pullback.POLICY if strategy=='F_PULLBACK' else RESEARCH_POLICY,context_blockers=blockers,context_observations=observations)
    try:
        if not reference or reference['basis'] not in DAILY_BASES:raise ValueError('Daily swap reference unavailable')
        if strategy=='F_PULLBACK' and (not model or not model.get('usable') or not 0<=now-model.get('close_utc',0)<=300):model=None
        move=hypothesis(strategy,side,p,ctx,model)
        base['opportunity_setup']=True
        h=p['frames']['H1'];sign=1 if side=='BUY' else -1
        setup=pullback.signal(side,p['frames'],p.get('pullback_prior',{}),model) if strategy=='F_PULLBACK' else None
        if setup:
            base['pullback']=setup
            # Avoid chasing a rebound or entering a fresh breakdown after the closed signal.
            if abs((c.ask+c.bid)/2-h['close'])>.35*h['atr']:raise ValueError('Pullback quote moved away from setup')
            if ctx['fundamental']['direction'] not in (side,'NEUTRAL') or ctx['technical']['direction'] not in (side,'NEUTRAL'):raise ValueError('Pullback AI direction opposing')
            if min(ctx['fundamental']['confidence'],ctx['technical']['confidence'])<settings.min_confidence:raise ValueError('Pullback AI confidence insufficient')
        conf=min(ctx['fundamental']['confidence'],ctx['technical']['confidence']) if strategy=='A_TREND' else None
        # Independent research sizing, not the real position's KEEP/CLOSE leverage.
        advisory=2
        h4=p['frames']['H4']
        dynamic=(1 if symbol=='MXNJPY' else 2) if max(h['atr_ratio'],h4['atr_ratio'])>1.5 else (2 if symbol=='MXNJPY' else 3)
        limits=replace(limits,leverage_cap=min(limits.leverage_cap,dynamic))
        if strategy=='A_TREND' and conf<max(TRIAL_CONFIDENCE,settings.min_confidence):raise ValueError('AI confidence insufficient')
        r=research_plan(c,limits,side,h['atr'],advisory,'open',spread_cap_pips=min(2.5,settings.max_spread_pips))
        if strategy=='E_ROLLOVER':
            from .rollover import scenario as rollover_scenario
            return dict(base,eligible=True,bar=h['t'],plan=r,reference=reference,settlement_verified=False,margin_model='paper_notional_5pct_v1',broker_margin_verified=False,prediction=None,**rollover_scenario(c,r,side,reference,primary,move,now))
        days=settings.swing_days
        # B uses 1h model; do not assign seven days of carry to that prediction.
        # C uses a 24h target; A/D retain the configured swing horizon.
        hours=1 if strategy=='B_LEAD' else pullback.HOURS if strategy=='F_PULLBACK' else 24 if strategy=='C_REVERSAL' else days*24
        credits=hours//24
        daily=cash(reference,symbol,side,r['lots'],c.size,primary)
        swap=daily*credits
        if strategy=='A_TREND':fx=scenario(c,dict(r,equity=limits.equity),side,conf,swap,days)['fx_scenario_jpy']
        else:
            if strategy in ('B_LEAD','C_REVERSAL','F_PULLBACK'):move+=h['close']-(c.ask+c.bid)/2
            fx=(sign*move-(c.ask-c.bid))*c.size*r['lots']*c.quote_to_jpy
        if strategy=='D_CARRY' and daily<=0:raise ValueError('Positive carry required')
        # Positive swap is halved for the D adverse-move eligibility test.
        # Negative carry always charged in full; no ranking multiplier in net.
        stress=fx+(swap*.5 if strategy=='D_CARRY' and swap>0 else swap)
        net=fx+swap;score=fx+SWAP_WEIGHT*swap
        if setup:
            # Stress half of favorable scenario, full spread, full negative carry.
            unit=c.size*r['lots']*c.quote_to_jpy
            stress=(.5*sign*move-(c.ask-c.bid))*unit+(swap*.5 if swap>0 else swap)
            if fx<=0:raise ValueError('Pullback price scenario nonpositive')
            if setup['model_support']:score+=.05*max(0,fx)
        if stress<=0 or net<=0 or score<=0:raise ValueError('Nonpositive unweighted/stress scenario')
        downside=max(0,-daily)*max(1,credits)
        if r['planned_loss_jpy']+downside>limits.equity*min(limits.risk_cap,TRIAL_RISK[symbol])+1e-8:raise ValueError('Combined risk exceeds limit')
        return dict(base,eligible=True,bar=setup['signal_bar'] if setup else h['t'],plan=r,net_jpy=net,fx_jpy=fx,swap_jpy=swap,score_jpy=score,
                    daily_swap=daily,hours=hours,reference=reference,stress_jpy=stress,confidence_proxy=conf,settlement_verified=False,
                    margin_model='paper_notional_5pct_v1',broker_margin_verified=False,
                    prediction=model if strategy=='B_LEAD' else None)
    except (ValueError,KeyError,TypeError,ArithmeticError) as ex:return dict(base,reason=str(ex))
