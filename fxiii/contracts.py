"""三層の交換可能な入出力。AIの出力は発注命令にならない。"""
from dataclasses import dataclass, asdict
from typing import Protocol
import math, re

def finite(x):
    return type(x) in (int, float) and math.isfinite(x)

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def pair(s):
    return isinstance(s, str) and re.fullmatch(r"[A-Z]{6}", s) is not None and s[:3] != s[3:]

@dataclass(frozen=True)
class Observation:
    id: str
    symbol: str
    origin: float
    received: float
    bid: float
    ask: float
    evidence_ids: tuple[str, ...]
    def validate(self, now):
        require(bool(self.id) and pair(self.symbol), "invalid_identity")
        require(all(finite(x) for x in (self.origin,self.received,self.bid,self.ask,now)), "nonfinite")
        require(0 < self.origin <= self.received <= now and 0 <= now-self.origin <= 120, "stale_or_future")
        require(0 < self.bid <= self.ask and bool(self.evidence_ids) and all(isinstance(x,str) and x for x in self.evidence_ids), "missing_evidence_or_quote")

@dataclass(frozen=True)
class Outlook:
    observation_id: str
    regime: str
    direction: str
    confidence: float
    valid_until: float
    evidence_ids: tuple[str, ...]
    reason: str
    def validate(self, obs, now):
        require(self.observation_id == obs.id, "observation_mismatch")
        require(self.regime in ("trend","range","high_vol","normal_vol","unknown"), "unknown_regime")
        require(self.direction in ("BUY","SELL","NEUTRAL","UNKNOWN"), "invalid_direction")
        require(finite(self.confidence) and 0 <= self.confidence <= 1 and finite(self.valid_until) and now < self.valid_until <= now+86400, "outlook_invalid")
        require(isinstance(self.reason,str) and bool(self.reason.strip()), "missing_reason")
        require(bool(self.evidence_ids) and set(self.evidence_ids)<=set(obs.evidence_ids), "unverified_evidence")

@dataclass(frozen=True)
class Selection:
    observation_id: str
    strategy_id: str | None
    reason: str
    def validate(self, obs, permitted):
        require(obs.id == self.observation_id and isinstance(self.reason,str) and bool(self.reason.strip()), "invalid_selection")
        require(self.strategy_id is None or self.strategy_id in permitted, "unregistered_or_unapproved_candidate")

@dataclass(frozen=True)
class ResearchCandidate:
    id: str
    config: dict
    state: str
    validation_complete: bool
    approved: bool
    def eligible(self):
        # This release records research only; approval is deliberately never
        # granted by a model or inferred from a legacy ranking.
        return self.state == "research_candidate" and self.validation_complete is True and self.approved is True

@dataclass(frozen=True)
class ModelSettings:
    model: str
    interval_seconds: int
    enabled: bool = False
    def __post_init__(self):
        require(isinstance(self.model,str) and bool(self.model.strip()) and type(self.interval_seconds) is int and self.interval_seconds>=60 and type(self.enabled) is bool,"invalid_model_settings")

@dataclass(frozen=True)
class Usage:
    layer: str
    operation: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    estimated_jpy: float | None
    status: str
    def validate(self):
        require(self.layer in ("L1","L2","L3") and all(isinstance(x,str) and x for x in (self.operation,self.model,self.status)), "usage_identity")
        for n in (self.input_tokens,self.output_tokens):
            require(n is None or type(n) is int and n>=0, "invalid_tokens")
        require(self.estimated_jpy is None or finite(self.estimated_jpy) and self.estimated_jpy>=0,"invalid_cost")

class Analyst(Protocol):
    def outlook(self, obs: Observation, settings: ModelSettings) -> tuple[Outlook,Usage]: ...
class Selector(Protocol):
    def select(self, obs: Observation, outlook: Outlook, candidates: tuple[ResearchCandidate,...], settings: ModelSettings) -> tuple[Selection,Usage]: ...
