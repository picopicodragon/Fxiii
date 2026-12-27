"""Fx_II e1fd145 quality_phase2.py: 旧根拠・リスク語彙。"""
import math

POLICY='ai_quality_phase2_v1'

RISK_POLICY='risk_codes_v2'

HORIZONS=(15,60,240,1440,10080)

FRAMES=('M5','M15','H1','H4','D1','W1','MN1')

OBS=frozenset(('日足強い下落トレンド','日足強い上昇トレンド','日足弱気','日足強気','日足弱含み','短期反発不持続','短期反落不持続','OBS_TREND_UP','OBS_TREND_DOWN','downtrend','uptrend','price_downtrend','price_uptrend','weak_short_term_momentum')+tuple('OBS_TREND_'+d+'_'+f for d in ('UP','DOWN') for f in FRAMES))

CRITICAL=frozenset(('INTERVENTION','ABNORMAL_VOLATILITY','STALE_PRICE','重大イベント','為替介入','異常ボラティリティ','intervention_risk'))

UNRESOLVED=frozenset(('MARKET_CONTEXT_CONFLICT','INSUFFICIENT_EVIDENCE','NEWS_CONFLICT','UNCERTAIN_CARRY','重大情報不足','high_volatility','conflicting_trend','policy_uncertainty','insufficient_macro_support','OTHER_UNRESOLVED'))

def risk(flag):
    return 1 if flag in OBS else 3 if flag in CRITICAL else 2

def forecasts(value):
    # Invalid/missing forecasts cannot become actionable. Preserve baseline decision.
    out={}
    for h in HORIZONS:
        v=value.get(str(h)) if isinstance(value,dict) else None
        d=v.get('direction') if isinstance(v,dict) else None
        c=v.get('confidence') if isinstance(v,dict) else None
        valid=d in ('BUY','SELL','NEUTRAL','UNKNOWN') and type(c) in (int,float) and math.isfinite(c) and 0<=c<=1
        out[str(h)]=dict(direction=d if valid else 'UNKNOWN',confidence=float(c) if valid and d!='UNKNOWN' else 0.)
    return out
