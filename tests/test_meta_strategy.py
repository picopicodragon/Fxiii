"""Synthetic contracts for the offline meta-strategy experiment."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import gzip
import json
import sqlite3
import time

from fxiii import dynamic_l2 as d, meta_engine as e, meta_models as m, meta_policy as p
from fxiii import codex_research as book, meta_review, research_link as link
from test_dynamic_l2 import FIRST, SECOND, GRID, frame, hour, replay


class Management(TestCase):
    def test_contract(self):
        for cfg in ({"rules":[{}]},{"grid":1501},{"offset":1500},{"latency":-1},
                    {"trees":1},{"switch_bp":float("nan")},{"depth":3},{"execution":True}):
            with self.assertRaises(ValueError):
                p.options(cfg,{FIRST})
        cfg=p.options(dict(grid=1500),{FIRST})
        grid=[params for k,params in p.policies(cfg).items() if k.startswith("grid_")]
        self.assertEqual(len(set(grid)),1500)
        self.assertEqual({r[4] for r in grid},set(p.SIZES))

    def test_states_and_recovery(self):
        s="research"
        for j,expected in enumerate(("waiting","trial","normal","alert","stopped")):
            s=p.transition(s,0,j,True,1 if j<3 else -1,False,1)
            self.assertEqual(s,expected)
        self.assertEqual(p.transition(s,0,3599,True,2,False,1),"stopped")
        self.assertEqual(p.transition(s,0,3600,True,2,False,1),"review")
        self.assertEqual(p.transition("review",0,7200,True,2,False,1),"trial")
        self.assertEqual(p.transition("normal",0,1,True,2,True,1),"stopped")

    def test_change_detectors_and_rules(self):
        change=m.changes([1]*18+[-1]*10)
        self.assertGreater(change["p_change"],.9)
        self.assertGreater(change["p_bad"],.8)
        self.assertLess(change["ewma"],0)
        self.assertGreater(change["cusum"],4)
        rows=[(j*86400,dict(regime=j%2,volume=1),1 if j%2 else -1) for j in range(24)]
        rules,n=m.discover({1:rows},5,2)
        self.assertGreater(n,2)
        self.assertEqual({m.t.sign(r["score"]) for r in rules[1]},{1,-1})
        self.assertTrue(any(len(r["when"])==2 for r in rules[1]))
        self.assertFalse(m.matches({"volume":1},{"volume":None}))

    def test_delayed_feedback(self):
        a=e.Online()
        f=dict(regime=1,session=1,strength=None)
        key,b,q=a.score(3,f)
        self.assertEqual(q,(0.,0.))
        a.learn(3,key,2.,True)
        _,b,q=a.score(3,f)
        self.assertGreater(b,0)
        self.assertGreater(q[0],0)

    def test_management_no_future_and_shadow(self):
        def run(up,missing=False):
            r=replay()
            r.meta=e.Study(p.options(dict(grid=2,minimum=5,depth=1),r.panel),r.panel,12,2.)
            log=[]
            r.record_meta=log.append
            for j in range(14):
                at,fs,rows=frame(hour("202201",24*j))
                r.step(at,fs,rows,"202201",j>=10)
            at,fs,rows=frame(hour("202201",24*14),up)
            r.step(at,fs,{} if missing else rows,"202201",True)
            return log,r.meta.report()
        a,report=run(True)
        b,_=run(False)
        c,_=run(False,True)
        self.assertEqual(a[-1]["management"],b[-1]["management"])
        self.assertEqual(a[-1]["inputs"],c[-1]["inputs"])
        self.assertEqual(c[-1]["shadows"][FIRST]["status"],"missing")
        self.assertEqual(a[-1]["shadows"][SECOND]["status"],"filled")
        self.assertEqual(a[-1]["management"][SECOND]["state"],"stopped")
        self.assertEqual(a[-1]["accounts"]["combined"]["chosen"],FIRST)
        self.assertGreater(report["accounts"]["combined"]["modeled_jpy"],0)
        self.assertFalse(report["execution"])
        self.assertGreater(report["rule_tests"],0)
        self.assertEqual(report["training"][FIRST],10)
        self.assertEqual(a[-1]["shadows"][FIRST]["legs"][0]["exit"],"target")
        self.assertLess(b[-1]["shadows"][FIRST]["net"],0)

    def test_no_fill_below_minimum(self):
        at,fs,_=frame(hour("202201"))
        legs=p.scaled(m.t.Portfolio(),at,[("USDJPY",fs["USDJPY"],1,"follow")],dict(mode="fixed"),.5,2)
        self.assertEqual(legs,[])

    def test_seal_nested_validation_and_codex(self):
        def plan(label):
            return dict(kind="mt4",source=dict(dataset="example",period=label),
                axes=json.loads(d.encode(list(GRID.items()))),limits=m.t.cap.LIMITS,cost=2.,execution=False)
        def frames(key,label,*unused):
            return [frame(d.mt.utc_time(hour(label,24*j))) for j in range(14)]
        with TemporaryDirectory() as tmp,patch.object(d.c,"load_plan",side_effect=plan), \
                patch.object(d.mt,"guard_window"),patch.object(d.mt,"month_frames",side_effect=frames):
            home=Path(tmp)
            fields=dict.fromkeys(book.FIELDS["hypothesis"],"fixture")
            fields.update(train="2022-01-01/2022-03-01",validation="2022-03-01/2022-04-01")
            h=book.append(home/"codex","hypothesis",fields)
            spec=dict(plans={k:k for k in ("202201","202202","202203")},validation="202203",
                      ids=[FIRST,SECOND],fixed=FIRST,seed=8,hypothesis=h)
            for bad in (dict(tune="202203"),dict(forward_after=3600),dict(grid=-1)):
                with self.assertRaises(ValueError):
                    d.seal_legacy(dict(spec,meta=bad),home)
            cfg=dict(minimum=5,tune="202202",rules=[dict(id=FIRST,when=dict(regime=1),action="use")])
            key=d.seal_legacy(dict(spec,meta=cfg),home)
            out=d.run(key,home)
            result=book.packet(home/"codex",dynamic=out)["dynamic"]
            self.assertFalse(result["meta_review"]["execution"])
            report=result["summary"]["meta"]
            self.assertEqual(report["primary"],report["tuning"]["selected"])
            self.assertEqual(report["training"][str(FIRST)],14)
            self.assertEqual(list(report["accounts"]["combined"]["months"]),["202203"])
            with gzip.open(out/"meta.jsonl.gz","rt") as f:
                data=[json.loads(line) for line in f]
            self.assertEqual({r["phase"] for r in data},{"training","tuning","validation"})
            self.assertFalse(report["independent"])
            mined=meta_review.archived_hypotheses(out,result["summary"])
            self.assertTrue(mined["used_period"])
            self.assertFalse(mined["independent"])
            self.assertEqual(mined["observed"][FIRST],14)
            shard=d.run(d.seal_legacy(dict(spec,meta=dict(cfg,offset=10)),home),home)
            merged=meta_review.combine([out,shard])
            self.assertEqual(merged["grid"],20)
            self.assertFalse(merged["complete"])
            with self.assertRaises(ValueError):
                meta_review.combine([out,out])
            (out/"meta.jsonl.gz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                book.packet(home/"codex",dynamic=out)

    def test_forward_is_only_a_matched_shadow(self):
        with TemporaryDirectory() as tmp,closing(sqlite3.connect(":memory:")) as db:
            db.executescript(link.SCHEMA)
            cfg=dict(zip(link.lab.GRID,link.lab.BASE),frames="control")
            key=link.register(db,link.lab.BASE,1,"probe")
            folder=Path(tmp)
            (folder/"summary.json").touch()
            at=(int(time.time())//3600+2)*3600
            settings=dict(meta=dict(forward_after=at,rules=[dict(id=1,when=dict(side=1),action="use")]),
                          candidates=[[1,cfg],[2,dict(cfg,frames="aligned")]])
            summary=dict(meta=dict(completed_at=at-1,rules={}))
            for h in (at-3600,at):
                db.execute("INSERT INTO windows VALUES(?,?,'recorded',1)",(h,h+2))
                legs=json.dumps([dict(symbol="USDJPY",direction=1)])
                db.execute("INSERT INTO paths VALUES(?,?,?,'filled',3,2,?)",(h,key,legs,h+3200))
            with patch.object(link,"features",return_value=frame(at)[1]):
                report=meta_review.prospective(folder,settings,summary,db,db,at+7200)
            self.assertEqual(report["incompatible"],[2])
            self.assertEqual(report["by_candidate"][1]["used"],1)
            self.assertEqual(report["individual"]["1/0"]["hits"],1)
            settings["meta"]["rules"]=[dict(id=1,when=dict(side=-1),action="stop")]
            with patch.object(link,"features",return_value=frame(at)[1]):
                shadow=meta_review.prospective(folder,settings,summary,db,db,at+7200)
            self.assertEqual(shadow["by_candidate"][1]["filtered"],3)
            settings["meta"]["rules"].append(dict(id=1,when=dict(volume=1),action="use"))
            with patch.object(link,"features",return_value=frame(at)[1]):
                subset=meta_review.prospective(folder,settings,summary,db,db,at+7200)
            self.assertFalse(subset["by_candidate"])
            self.assertEqual(subset["individual"]["1/0"]["n"],1)
            self.assertFalse(report["execution"])

    def test_maturity_gap_and_ageing(self):
        w=m.Windows(p.DAYS)
        for i,y in enumerate((1,None,-1,3)):
            w.append(dict(at=i*86400,net=y,mae=1,mfe=2,minutes=8))
        at=6*86400
        short=w.snapshot(at)[5]
        self.assertEqual((short["mean"],short["n"],short["days"],short["gaps"]),(1,2,2,1))
        self.assertEqual(w.snapshot(at)[90]["n"],3)
        self.assertEqual(w.snapshot(at+91*86400)[90]["n"],0)

    def test_confirmation_after_stop_needs_fresh_evidence(self):
        policy=p.Policy(("rolling",20,5,1,1.,0.))
        policy.states[1]=("stopped",1000)
        policy.stops[1]=1000
        data={1:dict(windows={20:dict(n=12,days=7,gaps=0,lower=2.)},facts=dict(cost_room=1),
                     last_valid=999,manual=None,crowded=False)}
        self.assertEqual(policy.choose(4600,data)[1][1]["state"],"review")
        self.assertIsNone(policy.choose(8200,data)[0])
        data[1]["last_valid"]=8200
        self.assertEqual(policy.choose(11800,data)[0],1)
        self.assertEqual(policy.choose(15400,data)[1][1]["state"],"normal")

    def test_excursions_exclude_post_exit_and_latency(self):
        at,fs,rows=frame(hour("202201"))
        config=replay().panel[FIRST]
        detail=e.paths(rows,fs,at,1)
        value,why,trace=detail(config,"USDJPY",1,"follow")
        self.assertIsNone(why)
        self.assertAlmostEqual(trace["mfe"],value)
        self.assertEqual(trace["minutes"],1)
        self.assertEqual(detail(dict(config,end=1),"USDJPY",1,"follow")[1],"late")

    def test_purged_observation_cannot_become_training_data(self):
        r=replay()
        r.meta=e.Study(p.options({},r.panel),r.panel,12,2.)
        records=[]
        r.record_meta=records.append
        r.meta.cutoff=hour("202201")
        r.step(*frame(hour("202201")),"202201",False)
        r.step(*frame(hour("202202")),"202202",True)
        self.assertEqual(records[0]["phase"],"purge")
        self.assertFalse(r.meta.seen)
        self.assertEqual(records[1]["inputs"][FIRST]["windows"][90]["n"],0)

