"""単一の非発注フォワード観測とローカルUI。"""
import argparse
from contextlib import closing
import json
import os
import sqlite3
import threading
import time

from .ai_budget import Budget, Ledger
from .ai_openai import Provider
from . import panel, timesfm, discovery, research_link
from .contracts import ModelSettings, require
from .journal import canonical
from .market_feed import default_root
from .runtime import Runtime
from . import layer_one, public_macro
from .mesh import search
from .status_file import publish_text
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
    def __init__(self, root, runtime, *, role="L1", config=None):
        self.root = root
        self.journal = runtime.journal
        ledger = Ledger(root / "ai-budget.sqlite3")
        if config is None:
            config = json.loads((root / "forward.local.json").read_text(encoding="utf-8-sig"))
        limit = ledger.monthly_limit()
        require(limit is not None and os.environ.get("OPENAI_API_KEY"), "missing_budget_or_key")
        self.role = role
        self.selection = self if role == "L1" else None
        self.challenger = None
        self.legacy = "layers" not in config
        if not self.legacy:
            layers = config["layers"]
            if role == "L1":
                require(set(layers) in ({"L1","L2"}, {"L1","L2","comparison"}), "invalid_layers")
                self.cloud_enabled = config.get("google_cloud_timesfm") is True
                require(sum(c["budget"]["operation_monthly_jpy"] for c in layers.values()) <= limit,
                        "allocation_over_budget")
                self.selection = ResearchProvider(root, runtime, role="L2", config=config)
                if "comparison" in layers:
                    self.selection.challenger = ResearchProvider(root, runtime, role="comparison", config=config)
            config = layers[role]
        self.effort = config.get("effort")
        require(self.effort in (None, "none", "low", "medium"), "invalid_effort")
        policy = Budget(monthly_jpy=limit, **config["budget"])
        policy.validate()
        require(min(policy.input_jpy_per_million, policy.output_jpy_per_million) > 0, "missing_rates")
        self.settings = ModelSettings(config["model"], config["interval_seconds"], True)
        self.failure = None
        self.prefer_signals_until = 0
        super().__init__(ledger, policy, time.time, network_enabled=True)

    def call(self, layer, operation, settings, payload, schema):
        scopes = {"L1": ("L1", "outlook"), "L2": ("L2", "contextual_selection"),
                  "comparison": ("L2", "independent_selection")}
        allowed = (scopes["L1"], scopes["L2"]) if self.legacy else (scopes[self.role],)
        require((layer, operation) in allowed
                and settings == self.settings and self.failure is None, "invalid_research_scope")
        consent(self.root)
        if layer=="L1":
            require(schema==layer_one.MACRO,"fundamental_only")
            layer_one.validate_request(payload)
        if layer=="L1" or payload.get("layer_one"):
            require(public_macro.approved(self.root,"openai_analysis"),"macro_consent_required")
        require(not (self.root/"forward.stop").exists(),"stopped")
        require(not self.journal.emergency() and self.ledger.monthly_limit() is not None, "paused")
        try:
            return super().call(layer, operation, settings, payload, schema)
        except Exception as exc:
            code = str(exc)
            if code not in ("interval_gate", "monthly_budget_gate", "daily_call_gate", "call_gate_invalid", "operation_budget_gate"):
                self.failure = code if code.startswith("provider_http_") and code[14:].isdigit() else type(exc).__name__
            raise

    def ready(self, now, *, selection=False):
        if self.failure or self.journal.emergency():
            return False
        consent(self.root)
        with closing(self.ledger.connect()) as db:
            if self.legacy:
                last = db.execute("SELECT MAX(at) FROM ai_calls WHERE operation IN ('outlook','contextual_selection')").fetchone()[0]
            else:
                operation = "contextual_selection" if selection or self.role=="L2" else "outlook"
                last = db.execute("SELECT MAX(at) FROM ai_calls WHERE operation=?",(operation,)).fetchone()[0]
        if not self.legacy:
            self.prefer_signals_until = (last or 0) + self.settings.interval_seconds + 300
        return last is None or now - last >= self.settings.interval_seconds


def observe(runtime, provider, bridge, spread):
    options = {}
    if provider:
        try:
            if provider.ready(time.time()):
                layer_one.refresh(runtime,provider)
        except (ValueError,OSError,TypeError,AttributeError,sqlite3.Error,KeyError):
            runtime.macro_health = "unavailable"
        selector = provider.selection
        try:
            if selector.ready(time.time(),selection=True):
                options = dict(provider2=selector,settings2=selector.settings,exploratory=True)
            else:
                options["idle_reason"] = ("emergency_stop" if runtime.journal.emergency() else
                                          "provider_paused" if selector.failure else "interval_wait")
        except (ValueError, OSError, TypeError, AttributeError,sqlite3.Error):
            selector.failure = "configuration_unavailable"
            options["idle_reason"] = "provider_paused"
    if getattr(provider,"cloud_enabled",False):
        options["cloud_provider"] = provider
    return runtime.cycle(bridge, spread, **options)


def sample(runtime,bridge,stop):
    # Independent market receipts while research or approved model requests run.
    total=errors=0
    while not stop.wait(2):
        try:
            total+=runtime.sample_quotes(bridge)
        except (ValueError,IndexError,OSError,OverflowError,sqlite3.Error):
            errors+=1
        runtime.sampling=dict(at=time.time(),quotes=total,errors=errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--research-ai", action="store_true")
    parser.add_argument("--spread-cap-pips", type=float, required=True)
    args = parser.parse_args()
    require(0 < args.spread_cap_pips <= 10, "invalid_spread")
    root = runtime_home()
    from .notifications import ensure
    ensure(root)
    runtime = Runtime(root)
    provider = ResearchProvider(root, runtime) if args.research_ai else None
    with make_server(root) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stop=threading.Event()
        sampler=threading.Thread(target=sample,args=(runtime,default_root(),stop),daemon=True)
        sampler.start()
        link=threading.Thread(target=research_link.worker,args=(runtime,stop),daemon=True)
        link.start()
        collector = threading.Thread(target=public_macro.worker,args=(runtime,stop),daemon=True)
        collector.start()
        cycles = 0
        failures = 0
        missed_updates = 0
        while not (root / "forward.stop").exists():
            started = time.monotonic()
            try:
                row = observe(runtime, provider, default_root(), args.spread_cap_pips)
                cycles += 1
                failures = 0
            except Exception as exc:
                failures += 1
                row = {"error": type(exc).__name__, "execution": False}
            roles = {}
            row["research_link"]=getattr(runtime,"link_report",None)
            row["mesh_search"]=search.schedule(runtime)
            if provider:
                row["discovery"] = discovery.schedule(runtime)
                try:
                    row["panel"] = panel.report(root)
                    row["timesfm"] = timesfm.report(provider)
                except Exception:
                    row["comparison_status"] = "unavailable"
                for client in (provider, provider.selection, provider.selection.challenger):
                    if client:
                        roles[client.role] = dict(model=client.settings.model, failure=client.failure,
                                                  monthly_jpy=client.policy.operation_monthly_jpy,
                                                  daily_jpy=client.policy.operation_daily_jpy)
            row.update(pid=os.getpid(), at=time.time(), cycles=cycles, failures=failures, roles=roles,
                       sampling=getattr(runtime,"sampling",None),
                       ai_failure=next((r["failure"] for r in roles.values() if r["failure"]), None),
                       model=provider.settings.model if provider else None, dispatch=False)
            row["missed_status_updates"]=missed_updates
            if not publish_text(root/"forward-status.local.json",canonical(row)):
                missed_updates+=1
            if failures >= 3:
                raise RuntimeError("repeated_observation_failure")
            time.sleep(max(1, 15 - (time.monotonic() - started)))
        stop.set()
        sampler.join(timeout=12)
        link.join(timeout=5)
        collector.join(timeout=10)
        server.shutdown()


if __name__ == "__main__":
    main()
