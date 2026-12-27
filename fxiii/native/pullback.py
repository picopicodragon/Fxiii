"""Fx_II e1fd145 pullback_strategy.py: 閉足指標に対する旧条件。"""
import math

POLICY='trend_pullback_early_v1'

HOURS=24

def signal(side,frames,prior,model=None):
    if side not in ('BUY','SELL'):raise ValueError('Invalid pullback side')
    sign=1 if side=='BUY' else -1
    try:
        h,m,d,fast=(frames[k] for k in ('H1','H4','D1','M15'))
        ph,pm,pd,pf=(prior[k] for k in ('H1','H4','D1','M15'))
        a=h['atr'];r=h['rsi'] if sign>0 else 100-h['rsi'];old=ph['rsi'] if sign>0 else 100-ph['rsi']
        hist=sign*(fast['macd']-fast['macd_signal']);oldhist=sign*(pf['macd']-pf['macd_signal'])
        gap=sign*(h['bb_middle']-h['close'])
        edge=h['bb_lower'] if sign>0 else h['bb_upper']
        oldedge=ph['bb_lower'] if sign>0 else ph['bb_upper']
        distance=sign*(h['close']-edge)
        previous_distance=sign*(ph['close']-oldedge)
        nums=[a,r,old,hist,oldhist,gap,distance,previous_distance,m['adx'],h['atr_ratio'],m['atr_ratio'],fast['change_pct']]
        for cur,prev in ((m,pm),(d,pd)):nums.extend((cur['ema20'],cur['ema50'],prev['ema20']))
        if not all(math.isfinite(v) for v in nums) or a<=0 or not 0<=r<=100 or not 0<=old<=100:raise ValueError('Invalid pullback indicators')
        if max(h['atr_ratio'],m['atr_ratio'])>1.5:raise ValueError('Pullback high volatility')
        if m['adx']<20 or any(sign*(v['ema20']-v['ema50'])<=0 or sign*(v['ema20']-prev['ema20'])<=0 for v,prev in ((m,pm),(d,pd))):raise ValueError('Pullback higher trend not aligned')
        if not 30<=r<=45 or not old<r or min(distance,previous_distance)>.25*a or not -.5*a<=distance<=.5*a or gap<=0:raise ValueError('Pullback location or RSI recovery absent')
        # Momentum may still be adverse: seek improvement before a MACD crossover.
        if not oldhist<hist<0:raise ValueError('Pullback pre-crossover momentum recovery absent')
        if sign*fast['change_pct']<-.1:raise ValueError('Pullback rapid adverse move')
        move=min(1.5*a,gap)
        model_support=False
        if model and model.get('usable') is True:
            bp=model.get('predicted_bp')
            if type(bp) not in (int,float) or not math.isfinite(bp):raise ValueError('Invalid validated pullback forecast')
            if sign*bp<0:raise ValueError('Validated forecast opposes pullback')
            model_support=sign*bp>0
        return dict(policy=POLICY,move=sign*move,scenario_target=h['close']+sign*move,
            h1_rsi=h['rsi'],previous_h1_rsi=ph['rsi'],m15_histogram=sign*hist,
            previous_m15_histogram=sign*oldhist,upper_adx=m['adx'],distance_atr=distance/a,
            model_support=model_support,signal_bar=fast['t'],scenario_hours=HOURS)
    except (KeyError,TypeError,ArithmeticError) as ex:raise ValueError('Pullback closed-bar evidence unavailable') from ex
