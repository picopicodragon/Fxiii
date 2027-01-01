"""localhost 上の新規研究ダッシュボード。発注/API送信はなし。"""
import argparse,json,os,secrets,re,time
from urllib.parse import urlsplit,parse_qs
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .journal import Journal
from .evaluation import report as selection_report
from .research import ResearchLedger
from .registry import catalog,native_mapping
from .contracts import ModelSettings
from .ai_budget import Ledger as BudgetLedger

def runtime_home():
    return Path(os.environ.get("LOCALAPPDATA",str(Path.home()))) / "Fxiii"

def make_server(root,port=8766,archive=None,derived_registry=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    j=Journal(root/"journal.sqlite3");r=ResearchLedger(root/"mesh.sqlite3");r.tick();budget=BudgetLedger(root/"ai-budget.sqlite3")
    token=secrets.token_urlsafe(32)
    settings_path=root/"models.local.json"
    def read_settings():
        if settings_path.exists():
            raw=json.loads(settings_path.read_text(encoding="utf-8"))
            result={k:vars(ModelSettings(**raw[k])) for k in ("L1","L2","L3")}
            # Only inert configuration in this build.
            if any(x["enabled"] for x in result.values()):raise ValueError("provider_disabled")
            return result
        return {k:vars(ModelSettings("not-configured",t)) for k,t in (("L1",7200),("L2",300),("L3",3600))}
    def archive_index():
        if archive is None:return []
        root=Path(archive)
        if (root/"summary.json").is_file():
            raw=json.loads((root/"summary.json").read_text(encoding="utf-8"))
            if raw["status"]!="LEGACY_ARCHIVE_VERIFIED":raise ValueError("archive_unverified")
            rows=raw["partitions"]
            if any(not re.fullmatch(r"partition-\d{3,}",v["partition"]) for v in rows) or len({r["partition"] for r in rows})!=len(rows):raise ValueError("archive_partition_invalid")
            return rows
        if (root/"audit-summary.json").is_file():
            row=json.loads((root/"audit-summary.json").read_text(encoding="utf-8"))
            return [{"partition":row.get("partition","legacy-audit"),"mesh_counts":row["mesh_counts"],"candidate_count":row["candidate_count"],"rule_count":row["rule_count"]}]
        return []
    def read_archive(partition):
        choices=archive_index()
        if not choices:return None,choices
        wanted=partition or max(choices,key=lambda r:r["mesh_counts"]["events"])["partition"]
        if wanted not in {r["partition"] for r in choices}:raise ValueError("unknown_archive_partition")
        root=Path(archive)
        path=(root/wanted/"audit-summary.json") if (root/"summary.json").is_file() else root/"audit-summary.json"
        data=json.loads(path.read_text(encoding="utf-8"))
        if data.get("partition",wanted)!=wanted or data.get("execution") is not False:raise ValueError("archive_partition_mismatch")
        return data,choices
    class Handler(BaseHTTPRequestHandler):
        def allowed(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}")
        def respond(self,data,status=200,kind="application/json; charset=utf-8"):
            self.send_response(status);self.send_header("Content-Type",kind);self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff");self.send_header("X-Frame-Options","DENY");self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'");self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
        def data(self,value,status=200):
            self.respond(json.dumps(value,ensure_ascii=False,allow_nan=False).encode(),status)
        def do_GET(self):
            if not self.allowed():return self.data({"error":"invalid_host"},403)
            if self.path in ("/","/app.js","/style.css"):
                filename={"/":"index.html","/app.js":"app.js","/style.css":"style.css"}[self.path]
                payload=(Path(__file__).parent/"static"/filename).read_text(encoding="utf-8")
                if filename=="index.html":payload=payload.replace("__CSRF__",token)
                return self.respond(payload.encode(),kind={".html":"text/html",".js":"text/javascript",".css":"text/css"}[Path(filename).suffix]+"; charset=utf-8")
            if urlsplit(self.path).path=="/api/overview":
                try:
                    params=parse_qs(urlsplit(self.path).query)
                    if set(params)-{"partition"} or len(params.get("partition",[]))>1:raise ValueError("invalid_archive_query")
                    archived,choices=read_archive(params.get("partition",[None])[0])
                    derived=None
                    if derived_registry is not None:
                        derived=json.loads((Path(derived_registry)/"summary.json").read_text(encoding="utf-8"))
                        if derived.get("status")!="DERIVED_REGISTRY_VERIFIED" or derived.get("execution") is not False:raise ValueError("derived_registry_invalid")
                    report=r.report(); cat=catalog()
                    cat["direction"]["options"]+=sorted({c["config"]["direction"] for c in report["candidates"] if c["config"]["direction"].startswith("source/derived/")})
                    evaluation = selection_report(j, r, time.time(), latest_only=True)
                    replay = None
                    try:
                        data=json.loads((root/"three-layer.local.json").read_text(encoding="utf-8"))
                        if isinstance(data,dict) and data.get("execution") is False and data.get("version")=="0.5.0":
                            replay=data
                    except (OSError,ValueError):
                        pass
                    status = root / "forward-status.local.json"
                    forward = None
                    if status.exists():
                        snapshot = json.loads(status.read_text(encoding="utf-8"))
                        forward = {k:snapshot.get(k) for k in ("at","model","roles","cycles","failures","ai_failure","quotes_recorded","currency","abstention","discovery","tick_volume","sampling","mesh_search","research_link")}
                    from .notification_queue import status as notice_status
                    try:
                        notices = notice_status(root)
                    except Exception:
                        notices = {"unavailable":True}
                    return self.data({"notifications":notices,"mode":"research_only","dispatch":False,"account":None,"risk":"not_connected",
                        "three_layer":replay,"selection_evaluation":evaluation,"forward":forward,
                        "catalog":cat,"legacy_mapping":native_mapping(),"research":report,"derived_registry":derived,"journal":j.view(),"settings":read_settings(),"archive":archived,"archive_partitions":choices,"budget":budget.report(time.time())})
                except (OSError,ValueError,KeyError,TypeError):return self.data({"error":"local_data_invalid","dispatch":False},500)
            return self.data({"error":"not_found"},404)
        def do_POST(self):
            if not self.allowed() or self.headers.get("Origin") not in (f"http://127.0.0.1:{self.server.server_port}",f"http://localhost:{self.server.server_port}") or not secrets.compare_digest(self.headers.get("X-Fxiii-CSRF",""), token):
                return self.data({"error":"forbidden"},403)
            if self.path=="/api/emergency-stop":
                j.latch();return self.data({"emergency":True,"dispatch":False})
            if self.path=="/api/settings":
                try:
                    size=int(self.headers.get("Content-Length","0"))
                    if not 0<size<=8192:raise ValueError()
                    raw=json.loads(self.rfile.read(size))
                    if set(raw)!={"L1","L2","L3"}:raise ValueError()
                    vals={k:vars(ModelSettings(**x)) for k,x in raw.items()}
                    if any(x["enabled"] for x in vals.values()):raise ValueError()
                    temp=settings_path.with_suffix(".tmp")
                    temp.write_text(json.dumps(vals,ensure_ascii=False),encoding="utf-8");temp.replace(settings_path)
                    return self.data(vals)
                except (OSError,ValueError,TypeError,KeyError):return self.data({"error":"invalid_settings"},400)
            return self.data({"error":"not_found"},404)
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)

def main():
    p=argparse.ArgumentParser();p.add_argument("--home",type=Path,default=runtime_home());p.add_argument("--port",type=int,default=8766);p.add_argument("--archive",type=Path);p.add_argument("--derived-registry",type=Path)
    args=p.parse_args();server=make_server(args.home,args.port,args.archive,args.derived_registry)
    print(f"FXIII_READY http://127.0.0.1:{server.server_port} RESEARCH_ONLY",flush=True)
    server.serve_forever()
if __name__=="__main__":main()
