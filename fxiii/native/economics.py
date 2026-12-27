"""Fx_II e1fd145 demo_rank/manual_swap/settlement_audit: 名目仮想計算。"""
from decimal import Decimal, ROUND_FLOOR
import math
from .sizing import positive

def number(x):
    if isinstance(x,bool): raise ValueError('Boolean is not an amount')
    d = Decimal(str(x))
    if not d.is_finite(): raise ValueError('Nonfinite amount')
    return d

def settlement_scenario(amount, units, currency, *, basis, days=None, close_bid=None, close_ask=None):
    """One hypothetical rollover, with explicitly supplied basis and close rate.

    Signed floor implements receipt truncation and payment round-up in magnitude.
    Never infers the days from the displayed amount or position holding duration.
    """
    amount, units = number(amount), number(units)
    if units <= 0 or units != units.to_integral_value(): raise ValueError('Invalid units')
    if basis == 'per_day':
        if type(days) is not int or not 0 <= days <= 30: raise ValueError('Verified day count required')
        amount *= days
    elif basis != 'rollover_total' or days is not None:
        raise ValueError('Explicit, non-duplicated amount basis required')
    v = amount * units / Decimal(10000)
    if currency == 'USD':
        v = v.quantize(Decimal('.01'),rounding=ROUND_FLOOR)
        bid, ask = number(close_bid), number(close_ask)
        if not 0 < bid <= ask: raise ValueError('Invalid rollover closing rate')
        v *= bid if v >= 0 else ask
    elif currency != 'JPY': raise ValueError('Unsupported native currency')
    return int(v.to_integral_value(rounding=ROUND_FLOOR))


CURRENCIES={'USDJPY':'JPY','MXNJPY':'JPY','AUDJPY':'JPY','AUDUSD':'USD'}

DAILY_BASES=('assume_daily','confirmed_daily')

def cash(reference,symbol,side,lots,size,primary):
    """One displayed amount as a hypothetical rollover total, not actual cash."""
    if side not in ('BUY','SELL') or symbol not in CURRENCIES:raise ValueError('Invalid pair or side')
    if not reference:return None
    kw={}
    if symbol=='AUDUSD':
        if not 0<=primary.get('quote_age_seconds',999)<=120:raise ValueError('Stale USD conversion')
        kw=dict(close_bid=primary['bid'],close_ask=primary['ask'])
    units=Decimal(str(lots))*Decimal(str(size))
    return settlement_scenario(reference['pairs'][symbol][side.lower()],units,CURRENCIES[symbol],basis='rollover_total',**kw)


SWAP_WEIGHT=3.0

def scenario(c,r,side,confidence,swap,days):
    """Pure scenario; callers must provide explicit carry basis. No order IO."""
    if side not in ('BUY','SELL') or type(confidence) not in (float,int) or not .65<=confidence<=1:
        raise ValueError('Invalid ranking confidence')
    if type(days)!=int or not 1<=days<=30:raise ValueError('Invalid carry horizon')
    if swap is not None and (type(swap) not in (float,int) or not math.isfinite(swap)):
        raise ValueError('Invalid scenario swap')
    # TP/SL distances measured from executable entry already include entry spread.
    # Do not deduct the same spread again; commissions and slippage are not verified.
    price=c.ask if side=='BUY' else c.bid
    unit=c.size*r['lots']*c.quote_to_jpy
    gain=positive((r['tp']-price)*unit if side=='BUY' else (price-r['tp'])*unit)
    loss=positive(r['planned_loss_jpy'])
    # Shrink model confidence toward 0.5. This is a hypothetical probability,
    # not a calibrated hit rate; the two-outcome model ignores intermediate exits.
    p=.5+(confidence-.5)*.5
    fx=p*gain-(1-p)*loss
    ev=fx+swap if swap is not None else None
    score=fx+SWAP_WEIGHT*swap if swap is not None else fx
    if not all(math.isfinite(v) for v in (gain,loss,fx,score)) or (ev is not None and not math.isfinite(ev)):raise ValueError('Nonfinite ranking')
    return dict(probability_proxy=p,confidence=confidence,tp_gain_jpy=gain,sl_loss_jpy=loss,
                fx_scenario_jpy=fx,swap_jpy=swap,days=days,expected_jpy=ev,score_jpy=score,
                swap_weight=SWAP_WEIGHT,return_pct=100*ev/r['equity'] if 'equity' in r and ev is not None else None)
