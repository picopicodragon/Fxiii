"""NumPy and pandas available in the isolated Ubuntu research environment."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from dataclasses import asdict,astuple
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import gzip

import numpy as np
import pandas as pd

from fxiii import activity_study as study, activity_inputs as inp, activity_quotes as quotes
from fxiii import activity_replay as sim, episode_market as market
from fxiii import mt4_bars as mt


def scenario(rising, paired=False):
    frame = pd.read_csv(BytesIO(b"20240109 100000001,100.0,100.01,0\n20240109 100000002,100.1,100.11,0\n"),
                        header=None,usecols=[0,1,2],thousands=" ",dtype={0:"int64",1:"float64",2:"float64"})
    quotes_min = quotes.minutes(frame,"202401")
    assert quotes_min["n"][0]==2 and quotes_min["ac"][0]==100.11
    at = 1704844800
    dates = np.arange(at-7*604800,at+86400,60)
    tape = np.rec.fromarrays([dates,*[np.full(len(dates),p) for p in
                (100.,100.05,99.95,100.03,100.01,100.06,99.96,100.04)],np.full(len(dates),2)],
                names=quotes.FIELDS)
    if not rising:
        tape['bc'] = 100.
        tape['ac'] = 100.01
    server = np.array([mt.broker_time(int(t)) for t in dates])
    ctx = {s:inp.group(tape,server,mt.SECONDS[s]) for s in ("H1","H4","D1","W1")}
    assert inp.context(ctx,mt.broker_time(at),None) is not None
    bar = [at,100.,100.05,99.95,100.03 if rising else 100.,0]
    assert sim.align([bar],tape)[0][6]==100.01
    assert sim.align([[at+1,*bar[1:]]],tape)[0][6] is None
    phases = study.prior.PHASES
    cfg = dict(version=study.VERSION,macro_snapshot=None,initial=1000000.,fee=2.1,switch=.2,friction=.2,
               months={p:["202401"] for p in phases},symbols={p:["USDJPY"] for p in phases},
               rules=[asdict(r) for r in study.pol.designs(2)],parent="p",tape="q",embargo=1,**study.lab.SAFE)
    with TemporaryDirectory() as tmp:
        home = Path(tmp)
        if paired:
            from hashlib import sha256
            raw = study.d.encode([dict(at=at,until=at+3600,id="macro:synthetic",
                                      legs=dict(USD=["UP",.7],JPY=["DOWN",.6]))])
            cfg["macro_snapshot"] = sha256(raw).hexdigest()
            cache = home/"macro-snapshots"
            cache.mkdir()
            (cache/(cfg["macro_snapshot"]+".json")).write_bytes(raw)
        root = home/"episodes"/"p"/"result"
        files = {}
        view = market.View(100.03 if rising else 100.,1.,1,1,1,1,1.,False,.5,.1,0.,1.,3,7,[])
        control = dict(net=0.,entries=0,fees=0.,counts={},dd=0.,peak=0.,floor=0.,exits=[],censor="")
        for phase in phases:
            (root/phase).mkdir(parents=True)
            meta = dict(anchor=["USD",1],regime="continue",start=at,week=1,year="2024")
            steps = []
            for t in range(at,at+2700,900):
                bars = [[k,*bar[1:]] for k in range(t,t+900,60)]
                steps.append([t,t==at+1800,[["USDJPY",1,1.,.6,astuple(view)]],{"USDJPY":bars}])
            for name,row in (("paths",(meta,steps)),("books",({**meta,"excursion":1.},{"full":control}))):
                path = root/phase/("0."+name+".gz")
                with gzip.open(path,"wb") as f:
                    study.prior.write(f,row)
                files[path.relative_to(root).as_posix()] = study.d.digest_file(path)
        summary = root/"summary.json"
        summary.write_bytes(study.d.encode(dict(files=files,phases={p:dict(counts=dict(episodes=1)) for p in phases},model={})))
        cfg["summary"] = study.d.digest_file(summary)
        src = home/"activity-quotes"
        src.mkdir()
        path = src/"fake.npy"
        np.save(path,tape)
        (src/"q.json").write_bytes(study.d.encode(dict(files=[["USDJPY","202401","fake",study.d.digest_file(path)]])))
        with (patch.object(study,"plan",return_value=cfg),patch.object(study.parent,"SHARDS",1),
              patch.object(study,"ProcessPoolExecutor",ThreadPoolExecutor)):
            from fxiii import action_study as actions
            sample = tape.copy()
            boundary = mt.utc_time(mt.bucket(mt.broker_time(at),14400))
            sample["n"][(dates>=boundary-28800)&(dates<boundary-14400)] = 20
            past = actions.options.pulse(sample,at,{}, "USDJPY")
            assert past.pivot==1
            sample["bc"][dates>=at] = 199.
            sample["n"][dates>=at] = 17
            assert past==actions.options.pulse(sample,at,{}, "USDJPY")
            assert actions.options.pulse(sample[dates!=at-60],at,{}, "USDJPY").hour is None
            # Reuse the parent archive and actual quote/feature construction.
            fields = dict(claim="a",reason="b",counterexample="c",cost="d",metric="e",reject_if="f",
                          train="2023-01-01/2023-02-01",validation="2024-01-01/2024-02-01")
            note = study.book.append(home/"codex","hypothesis",fields)
            with (patch.object(actions,"ProcessPoolExecutor",ThreadPoolExecutor),
                  patch.object(study,"plan",return_value=dict(cfg,note=note))):
                archive = Path("synthetic") if paired else None
                scenario_name = "persistent" if not rising else None
                key = actions.run(home,"p","q",note,2,1,archive=archive,scenario=scenario_name)
                packet = actions.review(home,key)
                assert packet["policy"]=="cash" and not packet["promotable"]
                assert packet["source"]==("observed" if paired else "unavailable" if rising else "simulated")
                output = home/"action-study"/key/"result"
                result = study.book.read(output/"summary.json")["reports"]["validation"]
                now = result["shadow"]["arm/now"]
                assert now["observations"]==2 and not now.get("unresolved"),now
                if scenario_name:
                    # The fixed seed supplies an event. At this capital, the risk-scaled
                    # order is below one lot step even for the diagnostic "now" arm.
                    _,_,clocks,_,_ = next(study.op.records(output/"validation.gz"))
                    assert all(o["menu"][0]["risk"]==1. for o in clocks)
                    assert all(o["outcomes"][0]["reason"]=="budget" for o in clocks)
                    assert now["entries"]==0 and result["outcomes"]["budget"]>=2,result["outcomes"]
                    with patch.object(study,"plan",return_value=dict(cfg,note=note,initial=10000000.)):
                        large = actions.run(home,"p","q",note,2,1,scenario=scenario_name)
                        totals = study.book.read(home/"action-study"/large/"result"/"summary.json")
                        assert totals["reports"]["validation"]["shadow"]["arm/now"]["entries"]==2
                else:
                    assert now["entries"]==2,now
                assert result["counts"]["alternatives"]>2
                if paired:
                    assert not result["counts"]["missing_macro"]
                if rising and not paired:
                    assert result["counts"]["missing_macro"]==result["counts"]["alternatives"]
                (output/"choice.json").write_text("{}")
                try:
                    actions.review(home,key)
                except ValueError:
                    pass
                else:
                    raise AssertionError("changed tuning choice")
            key = study.run(home,"p","q","n",2,1)
            result = study.review(home,key)
            assert result["phases"]["validation"]["episodes"]==1
            full = result["phases"]["validation"]["books"]["full"]
            coverage = result["phases"]["validation"]["coverage"]
            assert coverage["observations"]>0
            assert coverage["mode"]==("paired_inputs" if paired else "quant_only"),coverage
            if rising and not paired:
                from fxiii import macro_lab as lab
                with patch.object(lab,"ProcessPoolExecutor",ThreadPoolExecutor):
                    for mode in ("stress","diagnostic","grid","screen","factorial"):
                        key=lab.run(home,"p","q","n",2,1,mode,0,1,1,"USDJPY")
                        folder=home/"macro-experiments"/mode/key
                        packet=lab.verify(folder)
                        assert packet["future_labels"]==(mode=="diagnostic")
                        assert not packet["promotable"]
                        report=study.book.read(home/"macro-experiments"/mode/key/"report.json")
                        assert not report["experiment"]["promotable"]
                        rows=report["phases"]["validation"]
                        assert len(rows)==len(report["experiment"]["names"])*len(report["experiment"]["policies"])
                        assert all(r["episodes"]==1 for r in rows)
                        if mode in ("screen","factorial"):
                            assert len(report["analysis"]["validation"]["effects"]["full"])==36
                        if mode=="grid":
                            (folder/"codex.json").write_text("{}")
                            try:
                                lab.verify(folder)
                            except ValueError:
                                pass
                            else:
                                raise AssertionError("tampering not rejected")
                        if mode=="stress":
                            assert all(r["delta"]==0 for r in rows if r["scenario"]=="stale")
                tape["bc"][dates==at+14340]+=1
                assert lab.future_direction(tape,at,at+14400)==1
                assert lab.future_direction(tape,at,at+14399) is None
                assert lab.future_direction(tape[dates!=at],at,at+14400) is None
            if not paired:
                assert full["stats"]==result["phases"]["validation"]["books"]["quant_only"]["stats"]
            if rising:
                assert full["stats"]["trades"]==1,full
                assert full["counts"]["entry"]==1 and full["counts"]["thesis_end"]==1,full
            else:
                assert full["stats"]["trades"]==0 and full["counts"]["skip_edge"]>0,full


def smoke():
    scenario(False)
    scenario(True)
    scenario(True,paired=True)


if __name__=="__main__":
    smoke()
