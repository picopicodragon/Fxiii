import json
import sqlite3
import subprocess
import tempfile
import threading
import urllib.request
import urllib.error
import unittest
import zipfile
from contextlib import closing
from pathlib import Path

from fxiii.archive_reference import build, blob_id
from fxiii.legacy_archive import EXPECTED, run as inspect
from fxiii.lineage import inventory
from fxiii.web import make_server
from fxiii.migrate import run as migrate, digest
from fxiii.mesh import core, validation


class ArchiveTests(unittest.TestCase):
    def test_raw_blobs_ignore_checkout_and_export_conversion(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            repo = root / "repo"
            repo.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-C", str(repo), *args])
            git("init", "-q")
            git("config", "core.autocrlf", "true")
            git("config", "user.name", "Regression")
            git("config", "user.email", "regression@example.invalid")
            originals = {"lf.txt": b"hello\nworld\n", "ignore.txt": b"hidden\n",
                         "binary.bin": b"\x00\x01\xff",
                         ".gitattributes": b"ignore.txt export-ignore\n"}
            for name, data in originals.items():
                (repo / name).write_bytes(data)
            git("add", ".")
            git("commit", "-qm", "test")
            rev = git("rev-parse", "HEAD").decode().strip()
            manifest = {"revision":rev,"files":[{"path":n,"blob":blob_id(b),"bytes":len(b)} for n,b in originals.items()]}
            zip_path = root / "source.zip"
            result = build(repo, zip_path, manifest)
            self.assertEqual(result["files"], 4)
            with zipfile.ZipFile(zip_path) as z:
                self.assertEqual({n:z.read(n) for n in z.namelist()}, originals)
            with self.assertRaises(FileExistsError):
                build(repo, zip_path, manifest)
            manifest["files"][0]["blob"] = "0" * 40
            with self.assertRaises(ValueError):
                build(repo, root / "bad.zip", manifest)
            self.assertFalse((root / "bad.zip").exists())

    def test_verified_archive_partition_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = root / "old"
            old.mkdir()
            for name in EXPECTED:
                with closing(sqlite3.connect(old / name)) as db:
                    if name == "mesh-research.sqlite3":
                        db.executescript("""
                            CREATE TABLE mesh_registry(account INTEGER, server TEXT);
                            CREATE TABLE mesh_events(account INTEGER, server TEXT, at REAL, known_at REAL, outcome TEXT, long_outcome TEXT, sources TEXT);
                            CREATE TABLE mesh_modules(account INTEGER,server TEXT,module TEXT);
                        """ + validation.SCHEMA)
                        for account in (1,2):
                            key = (account,"private-server")
                            db.execute("INSERT INTO mesh_registry VALUES(?,?)",key)
                            db.execute("INSERT INTO mesh_modules VALUES(?,?,?)",(*key,"recorded/A_TREND"))
                            ident = validation.register(db,key,core.DEFAULT,1800000000,"forward",1)
                            db.execute("INSERT INTO mv_history VALUES(?,?,?,?,?,?)",(*key,1,ident,1800000000,'{"policy_stress2":0.1}'))
                            db.execute("INSERT INTO mesh_events VALUES(?,?,?,?,?,?,?)",(*key,1800000000,1800003600,'{"immediate":{"status":"filled"}}',None,'{"recorded/A_TREND":{"decision":"accepted"}}'))
                    elif name == "nextgen-research.sqlite3":
                        db.execute("CREATE TABLE rules(account INTEGER,server TEXT,id TEXT,created REAL,source TEXT,strategy TEXT,feature TEXT,op TEXT,threshold REAL,side TEXT,horizon INTEGER,parent TEXT,note TEXT)")
                        db.execute("INSERT INTO rules VALUES(1,'private-server','id',1,'source','strategy','feat','>',1,'BUY',3600,NULL,'private note')")
                    else:
                        db.execute("CREATE TABLE test_data(x)")
                        db.execute("INSERT INTO test_data VALUES(1)")
                    db.commit()
            snapshot = root / "snapshot"
            manifest = migrate(old, snapshot)
            self.assertEqual(manifest["status"], "snapshot_verified")
            hashes = {p.name:digest(p) for p in snapshot.iterdir()}
            out = root / "view"
            result = inspect(snapshot,out)
            self.assertEqual(result["status"], "LEGACY_ARCHIVE_VERIFIED")
            self.assertEqual(len(result["partitions"]),2)
            self.assertEqual(sum(p["candidate_count"] for p in result["partitions"]),2)
            self.assertEqual(sum(p["rule_count"] for p in result["partitions"]),1)
            self.assertEqual(sum(p["mesh_counts"]["closed"] for p in result["partitions"]),2)
            self.assertTrue(all(p["dirty_days"] == 1 for p in result["partitions"]))
            self.assertNotIn("private-server",json.dumps(result))
            body = (out/"partition-001/audit-summary.json").read_text(encoding="utf-8")
            self.assertNotIn("private note",body)
            self.assertNotIn("private-server",body)
            self.assertEqual(json.loads(body)["legacy_rankings"],{})
            self.assertEqual(hashes,{p.name:digest(p) for p in snapshot.iterdir()})
            lineage=inventory(snapshot,root/"lineage",out)
            self.assertEqual(lineage["status"],"LEGACY_LINEAGE_VERIFIED")
            self.assertEqual(sum(p["modules"] for p in lineage["partitions"]),2)
            self.assertEqual(sum(p["rule_count"] for p in lineage["partitions"]),1)
            self.assertEqual(lineage["native"][0]["recorded_module_partitions"],2)
            self.assertGreater(lineage["identifier_scan"]["identifier_groups"],0)
            self.assertNotIn("private-server",json.dumps(lineage))
            # Display both independent partitions without joining data.
            server=make_server(root/"runtime",port=0,archive=out)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                base=f"http://127.0.0.1:{server.server_port}/api/overview"
                with urllib.request.urlopen(base+"?partition=partition-001") as response:
                    first=json.load(response)
                with urllib.request.urlopen(base+"?partition=partition-002") as response:
                    second=json.load(response)
                self.assertEqual(len(first["archive_partitions"]),2)
                self.assertNotEqual(first["archive"]["partition"],second["archive"]["partition"])
                self.assertEqual(first["archive"]["rule_count"],1)
                self.assertEqual(second["archive"]["rule_count"],0)
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(base+"?partition=../snapshot")
            finally:
                server.shutdown();server.server_close();thread.join(timeout=3)
            self.assertEqual(hashes,{p.name:digest(p) for p in snapshot.iterdir()})
            with (snapshot / "strategy-rankings.sqlite3").open("ab") as f:
                f.write(b"tamper")
            with self.assertRaises(ValueError):
                inspect(snapshot,root/"bad")
            self.assertFalse((root/"bad").exists())


if __name__ == "__main__":
    unittest.main()
