"""Local-only portfolio research. Records have no route to an execution service."""
import argparse
import json
from datetime import date
from pathlib import Path
import time

from .rakuten import observe
from .study import HISTORY, HOME, ROOT, make_plan, replay


def main(argv=None):
    cli = argparse.ArgumentParser(description="Offline currency portfolio research")
    modes = cli.add_subparsers(dest="mode", required=True)
    audit = modes.add_parser("quality", help="audit prepared quotes without running a simulation")
    for flag in ("start", "last"):
        audit.add_argument("--"+flag, required=True, type=date.fromisoformat)
    setup = modes.add_parser("plan", help="pin sources, code, policies and time boundaries")
    for flag in ("warmup", "start", "last"):
        setup.add_argument("--" + flag, required=True, type=date.fromisoformat)
    setup.add_argument("--capital-jpy", type=int, required=True, help="hypothetical trading capital")
    setup.add_argument("--seed", type=int, required=True)
    setup.add_argument("--swaps", type=Path, help="realized Rakuten daily swap ledger")
    from .virtual import FACTORS, experiment, presets
    from .sensitivity import configuration, template, decision_template
    modes.add_parser("decision-template", help="joint gap, risk, loss and opportunity design")
    modes.add_parser("sensitivity-template", help="print editable levels and crossed axes")
    preview = modes.add_parser("sensitivity-size", help="show scope without loading history")
    preview.add_argument("design", type=Path)
    preview.add_argument("--repeats", type=int, required=True)
    setup.add_argument("--sensitivity", type=Path, help="JSON design of a paired ability study")
    modes.add_parser("virtual-template", help="print editable simulation profiles, no replay")
    setup.add_argument("--virtual-ai", help="presets or a local JSON profile array")
    setup.add_argument("--repeats", type=int, help="required for virtual AI, paired draws per profile")
    setup.add_argument("--ridge-weight", type=float, help="optional price-forecast share [0,1), adds two controls")
    setup.add_argument("--ai-cost-jpy", type=int, help="simulated additional monthly fee, default 0")
    setup.add_argument("--ablate", nargs="+", choices=FACTORS, help="one additional contrast per factor")
    simulate = modes.add_parser("replay", help="execute one locked research plan")
    simulate.add_argument("key")
    capture = modes.add_parser("observe", help="extract two existing read-only demo snapshots")
    capture.add_argument("day", type=date.fromisoformat, help="server date")
    prepare = modes.add_parser("prepare", help="pin local repaired inputs for future research plans")
    inputs = prepare.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archive", help="local repair directory name inside history")
    inputs.add_argument("--job", help="completed HistData history key")
    prepare.add_argument("--start", type=date.fromisoformat, required=True)
    prepare.add_argument("--activate", action="store_true")
    from .history import configure
    configure(modes.add_parser("history", help="prepare free, isolated historical data"))
    args = cli.parse_args(argv)
    if args.mode in ("sensitivity-template", "decision-template"):
        design = template if args.mode == "sensitivity-template" else decision_template
        print(json.dumps(design(), indent=2))
        return
    if args.mode == "sensitivity-size":
        config = configuration(json.loads(args.design.read_text(encoding="utf-8-sig")), args.repeats)
        config.pop("design")
        config["virtual_accounts"] = config["cells"] * config["repeats"] * 4 * 3
        print(json.dumps(config, sort_keys=True))
        return
    if args.mode == "virtual-template":
        print(json.dumps(presets(), indent=2))
        return
    if args.mode == "quality":
        from .quality import inventory
        print(inventory(HOME, HISTORY, args.start, args.last))
        return
    if args.mode == "prepare":
        from .prepared import build
        print(build(HISTORY,args.archive,args.job,args.start,args.activate))
        return
    if args.mode == "history":
        return args.action(args)
    if args.mode == "plan":
        config = None
        if args.sensitivity is not None:
            if args.virtual_ai is not None or args.ablate or args.ridge_weight is not None or args.repeats is None:
                cli.error("--sensitivity requires --repeats and its own settings")
            config = configuration(json.loads(args.sensitivity.read_text(encoding="utf-8-sig")),
                                   args.repeats, args.ai_cost_jpy or 0)
        elif args.virtual_ai is not None:
            if args.repeats is None:
                cli.error("--virtual-ai requires --repeats")
            profiles = (presets() if args.virtual_ai == "presets" else
                        json.loads(Path(args.virtual_ai).read_text(encoding="utf-8-sig")))
            config = experiment(profiles, args.repeats, args.ablate or (), args.ai_cost_jpy or 0,
                                args.ridge_weight or 0.)
        elif args.repeats is not None or args.ablate or args.ai_cost_jpy is not None or args.ridge_weight is not None:
            cli.error("choose a virtual experiment before adding options")
        print(make_plan(HOME, HISTORY, args.warmup, args.start, args.last,
                        args.capital_jpy, args.seed, args.swaps, virtual_ai=config))
    elif args.mode == "replay":
        replay(HOME, HISTORY, args.key, lambda m: print("month", m, flush=True))
        print("research only, result sealed")
    else:
        print(*observe(HOME, ROOT / "currency.sqlite3", args.day, time.time()))


if __name__ == "__main__":
    main()
