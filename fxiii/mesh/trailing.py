# Fx_II e1fd145, fxii/profit_trailing.py — research math only; no I/O.
import math

LEGACY_VARIANTS=('TP-00','TR-10','TR-20','TR-30','TR-40','TR-ATR')

FLOOR_VARIANTS=('TR-10F','TR-20F','TR-30F','TR-40F','TR-ATRF')

VARIANTS=LEGACY_VARIANTS+FLOOR_VARIANTS

def advance(side,entry,sl,target,price,variant,atr,armed=False,peak=0.):
    """Peak is favorable price distance from entry, using observed quotes only."""
    if side not in ('BUY','SELL') or variant not in VARIANTS:raise ValueError('Invalid exit policy')
    if not all(math.isfinite(v) and v>0 for v in (entry,sl,target,price,atr)) or not math.isfinite(peak) or peak<0:
        raise ValueError('Invalid exit inputs')
    sign=1 if side=='BUY' else -1
    if sign*(target-entry)<=0 or sign*(entry-sl)<=0:raise ValueError('Invalid target or SL')
    gain=sign*(price-entry)
    peak=max(peak,gain,0.)
    eps=1e-12*max(1.,abs(entry))
    if variant=='TP-00':
        return False,peak,None,'SL' if sign*(price-sl)<=eps else 'TP' if sign*(price-target)>=-eps else None
    was_armed=bool(armed)
    armed=bool(armed or sign*(price-target)>=-eps)
    floor=variant in FLOOR_VARIANTS
    base=variant[:-1] if floor else variant
    line=None
    if armed:
        kept=max(0.,peak-atr) if base=='TR-ATR' else peak*(1-int(base[3:])/100)
        if floor:kept=max(sign*(target-entry),kept)
        line=entry+sign*kept
    # On first target observation allow continuation, even at the exact target.
    # Subsequent executable quote at/beyond the line triggers an observed-price
    # exit; never fabricate a fill at the floor after a price gap.
    reason='SL' if sign*(price-sl)<=eps else 'TRAIL' if armed and (not floor or was_armed) and sign*(price-line)<=eps else None
    return armed,peak,line,reason
