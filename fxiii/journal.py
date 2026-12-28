"""ローカル監査台帳。原本の発注・設定とは完全に分離。"""
import json, sqlite3, time
from dataclasses import asdict
from pathlib import Path
from contextlib import contextmanager

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",",":"))

class Journal:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY, at REAL NOT NULL, layer TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS usage(id INTEGER PRIMARY KEY, at REAL NOT NULL, layer TEXT NOT NULL, operation TEXT NOT NULL, model TEXT NOT NULL, input_tokens INTEGER, output_tokens INTEGER, estimated_jpy REAL,status TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS control(name TEXT PRIMARY KEY,value TEXT NOT NULL);
            INSERT OR IGNORE INTO control VALUES('emergency','1');
            """)
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10)
        db.row_factory=sqlite3.Row
        try:
            with db: yield db
        finally: db.close()
    def decision(self,layer,payload,at=None):
        with self.connect() as db: db.execute("INSERT INTO decisions(at,layer,payload) VALUES(?,?,?)",(time.time() if at is None else at,layer,canonical(payload)))
    def record_selection(self, review, started, result, finished):
        review = dict(review,abstention_version=1)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if "decided_at" in result and self._stopped(db):
                result = {"observation_id": result["observation_id"], "symbol": result["symbol"],
                          "status": "no_trade", "reason": "emergency_stop", "strategy_id": None,
                          "option_id": None, "side": None, "horizon_seconds": None,
                          "dispatch": False, "execution": False}
            db.executemany("INSERT INTO decisions(at,layer,payload) VALUES(?,?,?)", [
                (started, "L2_REVIEW", canonical(review)),
                (finished, "L2", canonical(result)),
            ])
        return result

    def use(self,usage,at):
        usage.validate()
        with self.connect() as db:
            db.execute("INSERT INTO usage(at,layer,operation,model,input_tokens,output_tokens,estimated_jpy,status) VALUES(?,?,?,?,?,?,?,?)",(at,usage.layer,usage.operation,usage.model,usage.input_tokens,usage.output_tokens,usage.estimated_jpy,usage.status))
    def latch(self):
        with self.connect() as db:
            db.execute("UPDATE control SET value='1' WHERE name='emergency'")
            db.execute("INSERT INTO decisions(at,layer,payload) VALUES(?,?,?)",(time.time(),"SAFETY",canonical({"reason":"user_emergency_stop","dispatch":False})))
    @staticmethod
    def _stopped(db):
        row = db.execute("SELECT value FROM control WHERE name='emergency'").fetchone()
        return row is None or row[0] != "0"

    def emergency(self):
        with self.connect() as db:
            return self._stopped(db)
    def view(self):
        with self.connect() as db:
            latest=db.execute("SELECT id,at,payload FROM decisions WHERE layer='L2' ORDER BY id DESC LIMIT 1").fetchone()
            chosen={"id":latest["id"],"at":latest["at"],"payload":json.loads(latest["payload"])} if latest else None
            review=None
            if chosen and chosen["payload"].get("observation_id"):
                for r in db.execute("SELECT at,payload FROM decisions WHERE layer='L2_REVIEW' AND id<? ORDER BY id DESC LIMIT 30", (latest["id"],)):
                    payload=json.loads(r["payload"])
                    if payload.get("observation_id")==chosen["payload"]["observation_id"]:
                        review={"at":r["at"],"payload":payload};break
            return {"latest_l2":chosen,"latest_l2_review":review,"emergency":self._stopped(db),
                    "decisions":[{"at":r["at"],"layer":r["layer"],"payload":json.loads(r["payload"])} for r in db.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT 30")],
                    "usage":[dict(r) for r in db.execute("SELECT layer,operation,model,COUNT(*) calls,SUM(input_tokens) input_tokens,SUM(output_tokens) output_tokens,SUM(estimated_jpy) estimated_jpy,SUM(estimated_jpy IS NULL) unknown_cost FROM usage GROUP BY layer,operation,model")]}
