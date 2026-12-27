"""独立した口座全体リスク判定。ブローカー送信機能は存在しない。"""
from dataclasses import dataclass
from .contracts import finite

@dataclass(frozen=True)
class Limits:
    max_account_loss_jpy: float
    max_total_lots: float
    max_order_lots: float
    max_positions: int
    max_daily_drawdown_jpy: float

@dataclass(frozen=True)
class AccountRisk:
    observed: float
    connected: bool
    complete: bool
    currency: str
    position_count: int
    pending_count: int
    total_lots: float
    daily_realized_and_floating_jpy: float
    daily_drawdown_jpy: float
    risk_to_stops_jpy: float | None

def evaluate(limits, account, lots, incremental_risk, now, *, emergency=True, ai_ok=False, strategy_approved=False):
    blockers=["release_no_dispatch"] # hard boundary, even if all hypothetical gates pass
    if emergency is not False: blockers.append("emergency_latched")
    if ai_ok is not True: blockers.append("ai_unavailable")
    if strategy_approved is not True: blockers.append("no_strategy_approval")
    if account is None: return tuple(blockers+["account_unavailable"])
    if account.connected is not True or account.complete is not True or account.currency!="JPY":
        blockers.append("account_incomplete")
    vals=(now,account.observed,account.total_lots,account.daily_realized_and_floating_jpy,
          account.daily_drawdown_jpy,account.risk_to_stops_jpy,lots,incremental_risk,
          limits.max_account_loss_jpy,limits.max_total_lots,limits.max_order_lots,limits.max_daily_drawdown_jpy)
    if not all(finite(v) for v in vals) or any(type(v) is not int or v<0 for v in (account.position_count,account.pending_count,limits.max_positions)):
        return tuple(blockers+["invalid_or_missing_risk"])
    if not 0<=now-account.observed<=15: blockers.append("account_stale")
    if any(v<=0 for v in (limits.max_account_loss_jpy,limits.max_total_lots,limits.max_order_lots,limits.max_daily_drawdown_jpy,limits.max_positions,lots,incremental_risk)) or min(account.total_lots,account.daily_drawdown_jpy,account.risk_to_stops_jpy)<0:
        blockers.append("invalid_limits_or_amount")
    if account.position_count+account.pending_count+1>limits.max_positions: blockers.append("account_position_limit")
    if lots>limits.max_order_lots or account.total_lots+lots>limits.max_total_lots: blockers.append("account_lot_limit")
    if max(0,-account.daily_realized_and_floating_jpy)+account.risk_to_stops_jpy+incremental_risk>=limits.max_account_loss_jpy: blockers.append("account_loss_limit")
    if account.daily_drawdown_jpy+incremental_risk>=limits.max_daily_drawdown_jpy: blockers.append("drawdown_limit")
    return tuple(blockers)
