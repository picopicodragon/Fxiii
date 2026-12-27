"""Fx_II e1fd145 frequency_research.py: 純粋研究判定の移植。"""
import math, statistics as st
from itertools import product
from ..native.quality import risk
from datetime import datetime
from zoneinfo import ZoneInfo

FAMILIES=('A_TREND','B_LEAD','C_REVERSAL','D_CARRY','E_ROLLOVER','F_PULLBACK','G_FUND','H_TECH','I_HORIZON','J_DIVERGENCE','K_PROPAGATION','L_ADAPTIVE')

TIERS=('strict','balanced','exploratory')

FRAMES=(15,30)

COOLDOWNS=(180,60,15)

def number(x):return type(x) in (int,float) and math.isfinite(x)

def sign(x):return 1 if x>0 else -1 if x<0 else 0

def context(ctx,now):
    """Unknown/insufficient context isn't a direction. Material/unknown risk is a veto."""
    dirs={};blocked=False
    for k in ('fundamental','technical'):
        r=ctx.get(k,{})
        if not r:continue
        flags=r.get('risk_flags')
        if not isinstance(flags,list) or any(not isinstance(f,str) or risk(f)>=2 and f!='INSUFFICIENT_EVIDENCE' for f in flags):blocked=True
        if r.get('server_verified') is True and r.get('assessment')=='sufficient' and number(r.get('at')) and 0<=now-r['at']<=7200 and r.get('direction') in ('BUY','SELL','NEUTRAL') and number(r.get('confidence')) and 0<=r['confidence']<=1:
            dirs[k]=r
    return dirs,blocked

def roll_due(now):
    t=datetime.fromtimestamp(now,ZoneInfo('America/New_York'));cut=t.replace(hour=17,minute=0,second=0,microsecond=0)
    return cut.weekday()<5 and 0<cut.timestamp()-now<=3600

def hypothesis(family,side,tier,f,frame,ctx,model,prior,now):
    """Family-specific relaxed proxy. No fake AI consensus or model qualification."""
    s=1 if side=='BUY' else -1;b=tier=='balanced'
    a,blocked=context(ctx,now)
    if blocked:return 'blocked','material_or_unresolved_ai_risk'
    if f['volatility']>1.5:return 'blocked','high_volatility'
    if f['higher_adx']>=25 and f['higher']==-s and family not in ('I_HORIZON','J_DIVERGENCE'):return 'blocked','strong_adverse_higher_trend'
    def agrees(k):return a.get(k,{}).get('direction')==side and a[k]['confidence']>=(.65 if b else .55)
    def opposed(k):return a.get(k,{}).get('direction')==('SELL' if s>0 else 'BUY') and a[k]['confidence']>=.65
    momentum=s*frame['ret']>0;turn=momentum and s*frame['prior']<0
    trend=f['trend']==s;higher=f['higher']==s
    rsi=f['rsi'] if s==1 else 100-f['rsi']
    prediction=model.get('frequency_usable') is True and number(model.get('predicted_bp')) and s*model['predicted_bp']>0 and number(model.get('close_utc')) and 0<=now-model['close_utc']<3600
    source=family.lower()+'_relaxed_proxy'
    if family not in ('I_HORIZON','J_DIVERGENCE') and opposed('fundamental'):return 'blocked','opposing_verified_macro'
    if family=='A_TREND':ok=momentum and (trend and higher and (agrees('fundamental') or agrees('technical')) if b else (trend or higher))
    elif family=='B_LEAD':ok=momentum and prediction
    elif family=='C_REVERSAL':ok=turn and rsi<=(42 if b else 48)
    elif family=='D_CARRY':ok=number(f['carry'].get(side)) and f['carry'][side]>0 and max(f['adx'],f['higher_adx'])<(25 if b else 30) and (momentum or not b and trend)
    elif family=='E_ROLLOVER':ok=number(f['carry'].get(side)) and f['carry'][side]>0 and roll_due(now) and max(f['adx'],f['higher_adx'])<(25 if b else 30)
    elif family=='F_PULLBACK':ok=higher and turn and rsi<=(50 if b else 58)
    elif family=='G_FUND':ok=agrees('fundamental') and (trend if b else momentum or trend)
    elif family=='H_TECH':
        ok=momentum and (agrees('technical') and trend if b else agrees('technical') or trend and not opposed('technical'))
        if ok and not agrees('technical'):source='local_technical_without_ai_proxy'
    elif family=='I_HORIZON':ok=f['trend']!=0 and f['higher']==-f['trend'] and momentum and (agrees('technical') if b else True)
    elif family=='J_DIVERGENCE':
        old,_=context(prior,now)
        old_dirs=[v['direction'] for v in old.values()]
        ok=len(old_dirs)==2 and set(old_dirs)=={'BUY','SELL'} and agrees('fundamental') and (agrees('technical') if b else momentum and not opposed('technical'))
        if ok and all(prior.get(k,{}).get('at')==a.get(k,{}).get('at') for k in ('fundamental','technical')):ok=False
    elif family=='K_PROPAGATION':
        old,_=context(prior,now)
        transition=agrees('fundamental') and old.get('fundamental',{}).get('direction') in ('BUY','SELL','NEUTRAL') and old['fundamental']['direction']!=side and old['fundamental']['at']<a['fundamental']['at']
        ok=momentum and (prediction or transition and (trend if b else True))
    elif family=='L_ADAPTIVE':
        # Fixed regime-based challenger, not holdout-qualified adaptive selection.
        ok=(higher and trend and momentum if min(f['adx'],f['higher_adx'])>=25 else turn and rsi<=(42 if b else 48))
        if b:ok=ok and (agrees('fundamental') or agrees('technical'))
        source='predeclared_regime_switch_proxy'
    else:return 'blocked','unknown_family'
    return ('enter',source) if ok else ('abstain','setup_not_met')
