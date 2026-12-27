"""Fx_II e1fd145 frequency_focus.py: 純粋研究判定の移植。"""
import math
from datetime import datetime
from zoneinfo import ZoneInfo

def num(x):return type(x) in (int,float) and math.isfinite(x)

def minutes_to_roll(now):
    t=datetime.fromtimestamp(now,ZoneInfo('America/New_York'))
    cut=t.replace(hour=17,minute=0,second=0,microsecond=0)
    minutes=(cut.timestamp()-now)/60
    return minutes if t.weekday()<5 and 0<minutes else None

def hypothesis(family,side,tier,f,frame,ctx,model,prior,now,ev):
    from .frequency import context,hypothesis as v1
    b=tier=='balanced_focus'; s=1 if side=='BUY' else -1
    other='SELL' if s==1 else 'BUY'
    a,blocked=context(ctx,now)
    if blocked:return 'blocked','material_or_unresolved_ai_risk'
    if f['volatility']>1.5:return 'blocked','high_volatility'
    if f['higher_adx']>=25 and f['higher']==-s:return 'blocked','strong_adverse_higher_trend'
    macro=a.get('fundamental',{});tech=a.get('technical',{})
    if macro.get('direction')==other and macro['confidence']>=.65:return 'blocked','opposing_verified_macro'
    direction=lambda r,k,c:r.get('direction')==k and r.get('confidence',0)>=c
    momentum=s*frame['ret']>0
    turn=momentum and s*frame['prior']<0
    original=v1(family,side,'balanced' if b else 'exploratory',f,frame,ctx,model,prior,now)
    # Earlier J/K hypotheses are kept in the v1 books; the focused versions
    # also retain eligible paths subject to the (stricter) common focus veto.
    if original[0]=='enter' and family!='K_PROPAGATION':return 'enter','v1_'+original[1]
    if family=='K_PROPAGATION' and original[0]=='enter' and model.get('frequency_usable') is True and num(model.get('predicted_bp')) and s*model['predicted_bp']>0 and num(model.get('close_utc')) and 0<=now-model['close_utc']<3600:
        return 'enter','qualified_forecast_proxy'
    if family=='B_LEAD':
        # No quality-gate override: this is a separately named, unvalidated
        # cross-pair lead/lag hypothesis based only on equal-origin bars.
        lead=[s*r for r in ev.get('peers',{}).values() if num(r)]
        if momentum and (f['trend']==s or f['higher']==s) and any(x>=(8 if b else 5) and x-s*frame['ret']>=(4 if b else 2) for x in lead) and not any(x<=-5 for x in lead):
            return 'enter','cross_pair_lag_unvalidated_proxy'
        return 'abstain','qualified_forecast_or_cross_pair_lag_missing'
    if family=='E_ROLLOVER':
        t=minutes_to_roll(now)
        if t is None or t>(180 if b else 360):return 'abstain','outside_pre_roll_window'
        if not num(f['carry'].get(side)) or f['carry'][side]<=0:return 'abstain','positive_nominal_carry_missing'
        if max(f['adx'],f['higher_adx'])>=(25 if b else 30):return 'abstain','range_required'
        if momentum and (f['trend']==s or (not b and turn)):
            # One-hour outcome: outside the crossing interval this tests PRICE
            # preparation only and never credits future carry.
            return 'enter','pre_roll_price_preparation_proxy'
        return 'abstain','pre_roll_price_confirmation_missing'
    if family=='J_DIVERGENCE':
        if not macro or not tech or abs(macro['at']-tech['at'])>(900 if b else 1800):
            return 'abstain','verified_ai_pair_or_alignment_missing'
        if direction(macro,side,.65 if b else .55) and turn and direction(tech,other,.55) and tech['confidence']<.85:
            return 'enter','current_directional_conflict_recovery_proxy'
        # Explicit same-horizon neutral/directional difference, not invented
        # opposition or a generic trend signal.
        if not b and direction(macro,side,.55) and momentum:
            mh=macro.get('horizon_forecasts',{}).get('15',{});th=tech.get('horizon_forecasts',{}).get('15',{})
            if direction(mh,'NEUTRAL',.35) and direction(th,side,.55):
                return 'enter','same_horizon_neutral_direction_gap_proxy'
        return 'abstain','divergence_recovery_evidence_missing'
    if family=='K_PROPAGATION':
        anchor=ev.get('anchor')
        if not direction(macro,side,.65 if b else .55) or not tech or not 0<=now-macro['at']<=(1800 if b else 3600) or tech['at']>=macro['at']:
            return 'abstain','fresh_macro_first_evidence_missing'
        if not anchor or anchor.get('macro_at')!=macro['at'] or not num(anchor.get('move_bp')) or abs(anchor['move_bp'])>(8 if b else 12):
            return 'abstain','anchor_missing_or_already_priced'
        if momentum and (f['trend']==s or (not b and turn)) and not direction(tech,other,.75):
            if tech['direction']!=side:
                return 'enter','anchored_macro_lag_proxy'
            if not b and turn:
                return 'enter','anchored_macro_reacceleration_proxy'
        return 'abstain','macro_price_confirmation_missing'
    return 'blocked','unknown_focus_family'

def divergence(side,tier,f,frame,ctx,now,ev,bars):
    """Predeclared new research-only J variants. No mutation of v1 books."""
    from .frequency import context
    from . import pullback as pb
    a,blocked=context(ctx,now);s=1 if side=='BUY' else -1
    if blocked:return 'blocked','material_or_unresolved_ai_risk'
    if f['volatility']>1.5 or f['higher_adx']>=25 and f['higher']==-s:return 'blocked','adverse_or_high_volatility'
    macro=a.get('fundamental',{});other='SELL' if s==1 else 'BUY'
    if macro.get('direction')==other and macro.get('confidence',0)>=.65:return 'blocked','opposing_verified_macro'
    if s*frame['ret']<=0 or s*frame['prior']>=0:return 'abstain','reversal_missing'
    if tier=='divergence_macro_price':
        anchor=ev.get('anchor')
        if macro.get('direction')==side and macro.get('confidence',0)>=.55 and anchor and anchor.get('macro_at')==macro.get('at') and num(anchor.get('move_bp')) and s*anchor['move_bp']<=-5:
            return 'enter','macro_price_gap_reversal'
    elif tier=='divergence_peer':
        peers=[s*x for x in ev.get('peers',{}).values() if num(x)]
        if peers and max(peers)>=5 and max(peers)-s*frame['prior']>=8 and min(peers)>-5:
            return 'enter','peer_gap_reversal'
    elif tier in ('divergence_oscillator','divergence_volume'):
        if len(bars)<24 or not all(pb.valid_bar(x) for x in bars[-24:]):return 'missing','closed_history_missing'
        # Compare two preceding 10-bar windows, with current closed reversal
        # held out of extrema. RSI-like up/down ratio and EMA spread are separate evidence.
        old,new=bars[-21:-11],bars[-11:-1]
        def osc(x):
            close=[b['c'] for b in x];changes=[b-a for a,b in zip(close,close[1:])]
            rsi=100*sum(max(0,v) for v in changes)/max(1e-12,sum(abs(v) for v in changes))
            def ema(n):
                v=close[0]
                for x in close[1:]:v+=(x-v)*2/(n+1)
                return v
            return rsi,(ema(4)-ema(9))/close[-1]
        price=s*(new[-1]['c']-old[-1]['c'])<0
        if tier=='divergence_oscillator':
            o1,m1=osc(old);o2,m2=osc(new)
            if price and s*(o2-o1)>=5 and s*(m2-m1)>0:return 'enter','oscillator_price_divergence'
        else:
            ov=sum(b['v'] for b in old);nv=sum(b['v'] for b in new)
            if ov>0 and nv>0 and price and nv/ov<=.8:return 'enter','volume_price_divergence'
    return 'abstain','divergence_condition_not_met'
