import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from fxiii import repetitions as r, fast_price as f, search_audit as a


class RepeatTests(TestCase):
    def test_encoding(self):
        from types import SimpleNamespace
        self.assertEqual(r.message(SimpleNamespace(encoding="cp1252"),"回数","runs"),"runs")
        self.assertEqual(r.message(SimpleNamespace(encoding="utf-8"),"回数","runs"),"回数")

    def test_prompt(self):
        with patch("builtins.input",return_value=""):
            self.assertEqual(r.choose_runs(),36)
        with patch("builtins.input",side_effect=["bad","-2","1.5","0"]):
            self.assertEqual(r.choose_runs(),0)
        with patch("builtins.input",side_effect=EOFError):
            with self.assertRaises(SystemExit):
                r.choose_runs()
            self.assertEqual(r.choose_runs(4),4)
        with self.assertRaises(ValueError):
            r.choose_runs(-1)

    def test_default_after_computation(self):
        with patch("sys.argv",["fast_price",__file__]), patch("builtins.input",return_value=""), \
                patch.object(f,"run",return_value=Path("saved")),patch.object(a,"saved_price") as search:
            f.main()
            self.assertEqual(search.call_args.args[:2],(Path("saved"),36))
        self.assertEqual(r.choose_runs(20),20)

    def test_compute_only_or_paused(self):
        for answer,folder in (("0",Path("saved")),("2",None)):
            with patch("sys.argv",["fast_price",__file__]), patch("builtins.input",return_value=answer), \
                    patch.object(f,"run",return_value=folder) as run,patch.object(a,"saved_price") as search:
                f.main()
                run.assert_called_once()
                search.assert_not_called()

    def test_reuse_without_market_or_executable(self):
        grid=dict(signal=["trend","reverse"],policy=["strength","contrarian"],
                  regime=["range","trend"],end=list(range(50)))
        with tempfile.TemporaryDirectory() as tmp, patch.object(f,"GRID",grid), \
                patch.object(f,"TOTAL",400),patch.object(f,"verify_plan",side_effect=AssertionError), \
                patch.object(f,"run",side_effect=AssertionError):
            root=Path(tmp)
            plans={p:p for p in a.hp.range_of("201001","201512")}
            ids=a.c.size(grid)
            from fxiii import batches
            selected=batches.page(grid,3,1)
            raw=f.RECORD.pack(2,1,0,0,0,2,1,0,0,0)*ids
            checksum=a.sha256(raw).hexdigest()
            for p in plans:
                (root/p).mkdir()
                (root/p/"results.bin").write_bytes(raw)
                a.save(root/p/"summary.json",dict(version=f.VERSION,plan=p,checked=len(selected),
                       logical=ids,execution=False,sha256=checksum))
            a.save(root/"complete.json",dict(snapshot=dict(plans=plans,ids=selected,key="frozen"),
                   version=f.VERSION,axes=list(grid.items()),checksums=dict.fromkeys(plans,checksum)))
            dest=a.saved_price(root,2,budget=200)
            curves=json.loads((dest/"cumulative.json").read_text())
            for year,curve in curves.items():
                census=json.loads((dest/f"census-{year}.json").read_text())
                self.assertEqual(census["eligible"],list(range(ids)))
                self.assertEqual(census["missed"],[])
                self.assertEqual(curve[-1]["coverage"],1)
                self.assertEqual(curve[-1]["cumulative_random_hits"],ids)
                self.assertEqual([v["seed"] for v in curve],[509,510])
                self.assertEqual(curve[0]["cumulative_hits"],200)
                self.assertEqual(curve[1]["cumulative_hits"],200+curve[1]["new_hits"])
                self.assertEqual(curve[1]["distinct_configs"],curve[1]["cumulative_hits"])
                self.assertLessEqual(curve[1]["cumulative_recall"],1)
            with patch.object(a.scout,"explore",side_effect=AssertionError):
                self.assertEqual(a.saved_price(root,2,budget=200),dest)
            (root/"201001"/"results.bin").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                a.saved_price(root,2,budget=200)

    def test_standalone_default(self):
        with patch("sys.argv",["search_audit","--price","saved"]),patch("builtins.input",return_value=""), \
                patch.object(a,"saved_price") as search:
            a.main()
            self.assertEqual(search.call_args.args[:2],(Path("saved"),36))
