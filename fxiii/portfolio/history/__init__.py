"""Free history acquisition and formation, independent from live and portfolio ledgers."""
from datetime import date, datetime, timezone
from contextlib import closing
import json

from ...history import PAIRS, ROOT

FEEDS = ("histdata", "forexite", "dukascopy")


def configure(cli):
    cli.add_argument("operation", choices=("plan","run","resume","pause","status"))
    cli.add_argument("--source", choices=FEEDS)
    cli.add_argument("--start", type=date.fromisoformat, help="first UTC date")
    cli.add_argument("--last", type=date.fromisoformat, help="last closed UTC date, inclusive")
    cli.add_argument("--symbols", nargs="+", choices=PAIRS)
    cli.add_argument("--key", help="job key for status/resume")
    cli.add_argument("--online", action="store_true", help="allow this free provider for this invocation")
    cli.add_argument("--wait", action="store_true", help="wait through long cooldowns")
    cli.add_argument("--retry-missing", action="store_true", help="revisit unlisted, empty and 404 files")
    cli.add_argument("--gaps", action="store_true", help="omit hours covered by 60 verified HistData minutes")
    cli.set_defaults(action=execute)


def execute(args):
    from .pipeline import connect, plan, report, run, summary
    home = ROOT/"free-history"
    if args.operation not in ("run","resume") and (args.online or args.wait or args.retry_missing):
        raise SystemExit("network flags only apply to run/resume")
    if (args.retry_missing or args.wait) and not args.online:
        raise SystemExit("--online required")
    if args.operation in ("status","resume"):
        if any((args.source,args.start,args.last,args.symbols,args.gaps)):
            raise SystemExit("status/resume uses the saved scope")
        with closing(connect(home)) as db:
            if args.operation=="status":
                keys = [args.key] if args.key else [x[0] for x in db.execute("select run from runs")]
                print(json.dumps([report(db,key,home) if args.key else summary(db,key) for key in keys],indent=2))
                return
            row = db.execute("select config from runs where run=?",(args.key,)).fetchone()
            if not row:
                raise SystemExit("saved job --key required")
            cfg = json.loads(row[0])
            if plan(cfg)["key"] != args.key:
                raise SystemExit("job version or parameters changed")
    elif not args.source:
        raise SystemExit("--source required")
    elif args.operation=="pause":
        home.mkdir(exist_ok=True,parents=True)
        (home/(args.source+".pause")).touch()
        return
    else:
        if not args.start or not args.last or not date(2000,1,1) <= args.start <= args.last < datetime.now(timezone.utc).date():
            raise SystemExit("specify a closed date interval from 2000")
        if args.gaps and args.source!="dukascopy":
            raise SystemExit("--gaps only applies to dukascopy")
        cfg = dict(source=args.source,start=str(args.start),last=str(args.last),
                   symbols=sorted(set(args.symbols or PAIRS)),gaps=args.gaps)
    if args.operation=="plan":
        print(json.dumps(plan(cfg),indent=2))
        return
    result = run(ROOT,cfg,online=args.online,wait=args.wait,retry=args.retry_missing,
                 resume=args.operation=="resume")
    print(json.dumps(result,indent=2))
    if result["state"] not in ("complete","review"):
        raise SystemExit(2)
