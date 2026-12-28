"""単一の非発注フォワード観測とローカルUI。"""
import argparse
from contextlib import closing
import json
import os
import threading
import time

from .ai_budget import Budget, Ledger
from .ai_openai import Provider
from .contracts import ModelSettings, require
from .journal import canonical
from .market_feed import default_root
from .runtime import Runtime
from .web import make_server, runtime_home


def consent(root):
    data = json.loads((root / "communication-consent.local.json").read_text(encoding="utf-8-sig"))
    require(data.get("external_communication_approved") is True
            and data.get("destination") == "https://api.openai.com/v1/responses"
            and data.get("scope") == "Fxiii research L1 outlook and L2 contextual selection"
            and set(data.get("data", [])) == {"market observations", "derived evidence",
                                             "strategy options", "validation metrics"},
            "research_consent_required")


class ResearchProvider(Provider):
    def __init__(self, root, runtime):
        self.root = root
        self.journal = runtime.journal
        ledger = Ledger(root / "ai-budget.sqlite3")
        config = json.loads((root / "forward.local.json").read_text(encoding="utf-8-sig"))
        limit = ledger.monthly_limit()
        require(limit is not None and os.environ.get("OPENAI_API_KEY"), "missing_budget_or_key")
        policy = Budget(monthly_jpy=limit, **config["budget"])
        policy.validate()
        require(min(policy.input_jpy_per_million, policy.output_jpy_per_million) > 0, "missing_rates")
        self.settings = ModelSettings(config["model"], config["interval_seconds"], True)
        self.failure = None
        super().__init__(ledger, policy, time.time, network_enabled=True)

    def call(self, layer, operation, settings, payload, schema):
        require((layer, operation) in {("L1", "outlook"), ("L2", "contextual_selection")}
                and settings == self.settings and self.failure is None, "invalid_research_scope")
        consent(self.root)
        require(not self.journal.emergency() and self.ledger.monthly_limit() is not None, "paused")
        try:
            return super().call(layer, operation, settings, payload, schema)
        except Exception as exc:
            code = str(exc)
            if code not in ("interval_gate", "monthly_budget_gate", "daily_call_gate", "call_gate_invalid"):
                self.failure = code if code.startswith("provider_http_") and code[14:].isdigit() else type(exc).__name__
            raise

    def ready(self, now):
        if self.failure or self.journal.emergency():
            return False
        consent(self.root)
        with closing(self.ledger.connect()) as db:
            last = db.execute("SELECT MAX(at) FROM ai_calls WHERE layer='L1'").fetchone()[0]
        return last is None or now - last >= self.settings.interval_seconds


def observe(runtime, provider, bridge, spread):
    options = {}
    if provider:
        try:
            if provider.ready(time.time()):
                options = dict(provider1=provider, provider2=provider, settings1=provider.settings,
                               settings2=provider.settings, exploratory=True)
        except (ValueError, OSError, TypeError, AttributeError):
            provider.failure = "configuration_unavailable"
    return runtime.cycle(bridge, spread, **options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--research-ai", action="store_true")
    parser.add_argument("--spread-cap-pips", type=float, required=True)
    args = parser.parse_args()
    require(0 < args.spread_cap_pips <= 10, "invalid_spread")
    root = runtime_home()
    runtime = Runtime(root)
    provider = ResearchProvider(root, runtime) if args.research_ai else None
    with make_server(root) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cycles = 0
        failures = 0
        while not (root / "forward.stop").exists():
            started = time.monotonic()
            try:
                row = observe(runtime, provider, default_root(), args.spread_cap_pips)
                cycles += 1
                failures = 0
            except Exception as exc:
                failures += 1
                row = {"error": type(exc).__name__, "execution": False}
            row.update(pid=os.getpid(), at=time.time(), cycles=cycles, failures=failures,
                       ai_failure=provider.failure if provider else None,
                       model=provider.settings.model if provider else None, dispatch=False)
            temp = root / "forward.tmp"
            temp.write_text(canonical(row), encoding="utf-8")
            temp.replace(root / "forward-status.local.json")
            if failures >= 3:
                raise RuntimeError("repeated_observation_failure")
            time.sleep(max(1, 15 - (time.monotonic() - started)))
        server.shutdown()


if __name__ == "__main__":
    main()
