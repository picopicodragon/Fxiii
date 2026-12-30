"""Offline, synthetic decision discovery and full replay integration."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fxiii import dynamic_l2 as d, meta_design as md, policy_search as search
from fxiii import codex_research as book, meta_engine as engine, meta_policy as policies
from test_dynamic_l2 import FIRST, SECOND, GRID, frame, hour, replay


def signal(edge=1., **more):
    facts=dict(regime=1, side=1, strength=1, cost_room=1, room=5., volume=None)
    w=dict(n=15, days=6, gaps=0, lower=edge, ewma=edge)
    return dict(dict(facts=facts, windows={j:w.copy() for j in (5,20,60)},
                     pool=edge, manual=None, crowded=False, last_valid=3600), **more)


class Discovery(TestCase):
    def test_repeated_rules_do_not_vote_and_conflict_is_not_a_veto(self):
        positive=dict(when=dict(regime=1),score=.7)
        negative=dict(when=dict(strength=1),score=-.5)
        s=signal()
        rules=[positive,negative]
        a=md.view(1,s,10,rules)
        b=md.view(1,s,10,rules+[negative]*10)
        self.assertEqual(a,b)
        self.assertTrue(b.regimes[4])
        pick,dec=md.Selector(md.BASE,.2).choose(7200,[a],None)
        self.assertEqual(pick,1)
        self.assertEqual(dec[1]["scale"],.25)
        self.assertTrue(dec[1]["activity_missing"])

    def test_all_ranked_but_support_cost_and_stop_are_hard(self):
        rows=[md.view(1,signal(3.,manual="stop"),10,()),
              md.view(2,signal(),10,()),md.view(3,signal(2.),20,())]
        s=signal(4.,manual="use")
        s["facts"]["room"]=.1
        rows.append(md.view(4,s,10,()))
        selected,dec=md.Selector(md.BASE,.2).choose(7200,rows,2)
        self.assertEqual(selected,2)
        self.assertEqual(set(r["rank"] for r in dec.values()),{1,2,3,4})
        self.assertEqual([dec[i]["reason"] for i in (1,3,4)],["manual","support","switch_cost"])
        s=signal(3.)
        s["windows"][20].update(cusum=5,p_bad=.9)
        self.assertIsNone(md.Selector(md.BASE,.2).choose(7200,[md.view(1,s,10,())],None)[0])
        s["windows"][20].update(cusum=0,p_bad=.1,gaps=3)
        self.assertIsNone(md.Selector(md.BASE,.2).choose(7200,[md.view(1,s,10,())],None)[0])

    def test_restart_two_distinct_confirmations(self):
        controller=md.Selector(dict(md.BASE,pause=1),.2)
        def step(at,last,manual=None):
            return controller.choose(at,[md.view(1,signal(last_valid=last,manual=manual),10,())],None)
        self.assertIsNone(step(7200,3600,"stop")[0])
        self.assertEqual(step(10800,3600)[1][1]["reason"],"stale")
        self.assertIsNone(step(14400,10800)[0])
        self.assertIsNone(step(18000,10800)[0])
        self.assertEqual(step(21600,18000)[1][1]["state"],"trial")
        self.assertEqual(step(25200,21600)[1][1]["scale"],1.)

    def test_bounded_program_and_context_routing(self):
        for bad in [dict(md.BASE,yes=[float("nan")]*12),dict(md.BASE,pause=0),
                    dict(md.BASE,split="net"),dict(md.BASE,execution=True),
                    dict(md.BASE,no=[0]*12),dict(md.BASE,yes=[True]*12)]:
            with self.assertRaises(ValueError):
                md.validate(bad)
        s=signal()
        high=md.view(1,s,10,())
        s["facts"]["volume"]=1
        active=md.view(1,s,10,())
        program=md.validate(dict(md.BASE,split="activity",yes=[-v for v in md.BASE["yes"]]))
        self.assertGreater(md.score(program,high),0)
        self.assertLess(md.score(program,active),0)
        pick,dec=md.Selector(program,.2).choose(7200,[high],None)
        self.assertIsNone(pick)
        self.assertEqual(dec[1]["reason"],"volume_missing")

    def test_repair_uses_missed_comparisons_and_ignores_unknown_paths(self):
        a=md.view(1,signal(2.),5,())
        b=md.view(2,signal(.1),5,())
        rows=[(7200,[a,b],{1:(-2.,-3.,()),2:(3.,2.,())},{})]
        changed=search.repair(md.BASE,rows,.2)
        self.assertLess(changed["yes"][0],md.BASE["yes"][0])
        md.validate(changed)
        del rows[0][2][2]
        self.assertEqual(search.repair(md.BASE,rows,.2),md.BASE)

    def test_opposite_examples_share_context_and_retain_hard_veto(self):
        screen=search.Screen(2,.2,md.BASE)
        screen.evidence=search.Evidence()
        rows=[md.view(1,signal(manual="stop"),5,())]
        for j,outcome in enumerate(({1:(3.,2.,())},{1:(-1.,-2.,())},{},{1:(1.,-1.,())})):
            screen.step((7200+j*3600,rows,outcome,{}))
        evidence=screen.evidence.report()
        group=evidence["groups"]["manual/pass/trend/clear"]
        self.assertEqual(group["counts"],dict(missed=1,protected=1,mixed=1))
        self.assertEqual(group["cases"]["protected"]["at"],10800)
        self.assertTrue(evidence["questions"][0]["opposite"])
        self.assertEqual(evidence["questions"][0]["action"],"audit_only")
        self.assertEqual(evidence["unresolved"]["manual"],1)
        self.assertEqual(screen.counts["net"],0)

    def test_unknown_outcome_not_zero_or_hindsight_pick(self):
        screen=search.Screen(2,.2,md.BASE)
        rows=[md.view(1,signal(2.),10,()),md.view(2,signal(1.),10,())]
        screen.step((7200,rows,{2:(200,100,("USD","JPY"))},{}))
        self.assertEqual(screen.counts["unknown"],1)
        self.assertIsNone(screen.last)
        screen.step((10800,rows,{1:(-1,-3,("GBP","JPY")),2:(10,6,("USD","JPY"))},{}))
        self.assertEqual(screen.last,1)
        self.assertEqual(screen.counts["regret"],11)
        self.assertIn("missing",screen.report(100,1)["blockers"])
        screen.step((14400,rows[1:],{2:(10,6,("USD","JPY"))},{}))
        self.assertAlmostEqual(screen.counts["net"],8.8)
        self.assertAlmostEqual(screen.counts["stress"],2.4)

    def test_mutation_repeatable_and_rank_learned(self):
        rows=[(j*86400,[md.view(1,signal(2.),5,()),md.view(2,signal(.2),5,())],
               {1:(2.,1.,("USD","JPY")),2:(-1.,-2.,("EUR","JPY"))},{}) for j in range(24)]
        cfg=policies.options({"minimum":5},{1,2})
        a=search.evolve(rows,cfg,2.,12,[])
        self.assertEqual(a,search.evolve(rows,cfg,2.,12,[]))
        self.assertGreater(len(a[0]),2)
        self.assertTrue(any(p["parents"] for p in a[0].values()))
        self.assertGreater(search.weights(rows)[0],0)
        self.assertLessEqual(len(a[0]),a[2])

    def test_current_price_path_cannot_change_decision(self):
        def simulate(missing):
            run=replay()
            run.meta=engine.Study(policies.options(dict(grid=0,minimum=5),run.panel),run.panel,4,2)
            records=[]
            run.record_meta=records.append
            for j in range(15):
                at,fs,rows=frame(hour("202201",j*24))
                run.step(at,fs,{} if missing and j==14 else rows,"202201",j>=10)
            return records[-1],run.meta.report()
        good,a=simulate(False)
        bad,b=simulate(True)
        self.assertEqual(good["selection"],bad["selection"])
        self.assertEqual(good["inputs"],bad["inputs"])
        self.assertEqual(set(good["selection"]["adaptive"]),{FIRST,SECOND})
        self.assertGreater(b["attribution"][FIRST]["missing_empty"],0)
        z=a["attribution"][FIRST]
        self.assertAlmostEqual(z["actual"],z["base"]+z["slippage"]+z["latency"])
        self.assertEqual(a["accounts"]["adaptive"]["selection"]["multiple_proposals"],5)

    def test_archive_to_new_sealed_replay_and_blind_validation(self):
        def plan(label):
            return dict(kind="mt4",source=dict(dataset="example",period=label),
                axes=json.loads(d.encode(list(GRID.items()))),limits=d.c.t.cap.LIMITS,cost=2.,execution=False)
        def frames(key,label,*unused):
            return [frame(d.mt.utc_time(hour(label,24*j))) for j in range(14)]
        with TemporaryDirectory() as tmp,patch.object(d.c,"load_plan",side_effect=plan), \
                patch.object(d.mt,"guard_window"),patch.object(d.mt,"month_frames",side_effect=frames):
            home=Path(tmp)
            notes=home/"codex"
            fields=dict.fromkeys(book.FIELDS["hypothesis"],"fixture")
            fields.update(train="2022-01-01/2022-03-01",validation="2022-03-01/2022-04-01")
            h=book.append(notes,"hypothesis",fields)
            config=dict(tune="202202",minimum=5,grid=0)
            spec=dict(plans={k:k for k in ("202201","202202","202203")},validation="202203",
                      ids=[FIRST,SECOND],fixed=FIRST,seed=8,hypothesis=h,meta=config)
            folder=d.run(d.seal_legacy(spec,home),home)
            result=search.discover(folder,notes,[md.BASE])
            self.assertEqual(result["phases"]["validation"],14)
            delta=result["paired"]["combined"]
            self.assertEqual(delta["hours"]+delta["unpaired"],14)
            self.assertFalse(result["independent"] or result["execution"] or result["dispatch"])
            original=search.read_result
            def altered(*args):
                for phase,(at,rows,labels,ctrl) in original(*args):
                    if phase=="validation":
                        labels={i:(-300.,-301.,cs) for i,(_,_,cs) in labels.items()}
                    yield phase,(at,rows,labels,ctrl)
            with patch.object(search,"read_result",side_effect=altered):
                other=search.discover(folder,notes,[md.BASE])
            self.assertIn("counterexamples",result)
            self.assertEqual(result["population"],other["population"])
            self.assertEqual(result["frozen"],other["frozen"])
            self.assertEqual(result["selected"],other["selected"])
            self.assertNotEqual(result["validation"]["fixed"],other["validation"]["fixed"])
            key=search.publish(notes,result)
            child=dict(spec,meta=dict(config,discovery=key))
            with self.assertRaisesRegex(ValueError,"child_hypothesis"):
                d.seal_legacy(child,home)
            child["hypothesis"]=book.append(notes,"hypothesis",fields,h)
            with self.assertRaisesRegex(ValueError,"design_contract"):
                d.seal_legacy(dict(child,seed=777),home)
            output=d.run(d.seal_legacy(child,home),home)
            packet=book.dynamic_review(output)
            self.assertIn("discovered",packet["meta_review"]["selectors"])
            with gzip.open(output/"meta.jsonl.gz","rt") as f:
                rows=[json.loads(x) for x in f]
            self.assertIn("discovered",rows[-1]["selection"])
            (notes/("design-"+key+".json")).write_text("{}")
            with self.assertRaisesRegex(ValueError,"design_contract"):
                d.seal_legacy(child,home)
            (folder/"meta.jsonl.gz").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError,"changed_meta"):
                search.discover(folder,notes)
