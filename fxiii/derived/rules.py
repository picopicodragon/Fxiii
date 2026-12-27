"""Fx_II e1fd145 nextgen_research.py: 純粋研究判定の移植。"""
import hashlib, json, math

STRATEGIES = ('A_TREND','B_LEAD','C_REVERSAL','D_CARRY','E_ROLLOVER','F_PULLBACK',
              'G_FUND','H_TECH','I_HORIZON','J_DIVERGENCE','K_PROPAGATION','L_ADAPTIVE')

FEATURES = {'h1_bp':(-1000,1000),'h4_bp':(-2000,2000),'d1_bp':(-5000,5000),
            'adx':(0,100),'trend':(-1,1),'tick_ratio':(0,100),'volume_ratio':(0,100),
            'oi_expanding':(0,1),'cot':(-2,2),'technical':(-1,1),'fundamental':(-1,1),
            'forecast_bp':(-2000,2000)}

HORIZONS = (1,4,24)

def finite(value):
    return float(value) if type(value) in (float,int) and math.isfinite(value) else None

def dump(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))

# Same bounded feature extensions as the reference nextgen_research.py.
from .volume import FEATURES as VOLUME_FEATURES
FEATURES.update(VOLUME_FEATURES)
INDICATORS={'talib_rsi':(0,100),'talib_adx':(0,100),'talib_macd_bp':(-2000,2000),'talib_ema_gap_bp':(-2000,2000),'talib_atr_bp':(0,2000),'talib_bb_position':(-10,10),'talib_stoch':(0,100),'timesfm_bp':(-2000,2000),'timesfm3_bp':(-2000,2000),'timesfm_h4_bp':(-2000,2000),'timesfm3_h4_bp':(-2000,2000)}
FEATURES.update(INDICATORS)
FEATURES.update(pm_score=(-100,100),pm_risk=(0,100),forecast_shadow_bp=(-2000,2000),cot_weekly_oi_change_pct=(-100,1000))
