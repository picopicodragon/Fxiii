"""No external services or real observations. Both hosted runners exercise the review ledger."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fxiii import cycle_design as design, cycle_portfolio as portfolio
from fxiii import research_cycle as cycle, research_followup as follow


def profile(level):
    return dict(model="fictional",effort=level)


def config(n):
    trigger = dict(frame="H1",kind="peak",threshold=None,lag=0)
    d = dict(source="H",pairs=["USDJPY"],frame="H1",inside="H4",signal=[trigger],given=[],
             train=[1],check=[2,3],match="hour",bands=[],outcome="rise",horizon=1)
    h = dict(id="secret_id",parent=None,claim="secret_claim",reason="secret_basis",
             reject_if="secret_reject",direction=1,min_effect=.25,min_obs=50,design=d)
    return dict(round=n,researcher=profile("xhigh"),approach="secret_method",hypotheses=[h])


def assessment(value,tags=None):
    return dict(verdict=value,explanation="secret_explanation",tags=tags or [])


def note(value="support",alias="secret_id",tags=None):
    return dict(finding="secret_finding",limitations="past",counterexample="secret_objection",
                next="question",assessments={alias:assessment(value,tags)},usage_percent=.6)


def proposal():
    return dict(researcher=profile("max"), proposals={"T1":dict(claim="new",reason="test",
                reject_if="unstable",direction=1,min_effect=.25,min_obs=50)})


class Followup(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root/"cycle"
        names = {"H_USDJPY_H1."+s+".npy":"fixture" for s in ("bars","events")}
        m = dict(version="joint-1",outputs=names,execution=False,dispatch=False,promotable=False)
        (self.root/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
        cycle.init(self.home,self.root)
        self.ref = "1/secret_id"

    def do(self,op,**args):
        return follow.execute(self.home,op,**args)

    def complete(self,n=1,verdict="support",tags=None):
        c = config(n)
        cycle.register(self.home,self.root,c)
        parts = [dict(period=i//12+1,quarter=i,events=30,controls=40,
                      treated_sum=901+i%3,expected_sum=420.) for i in range(36)]
        score = design.evaluate(c["hypotheses"][0],[parts],1)
        report = dict(results=[score],tests=1,advance=True,**design.SAFETY)
        with cycle.transaction(self.home) as db:
            cycle.change(db,n,"running")
            db.execute("UPDATE rounds SET report=? WHERE number=?",(design.encode(report),n))
            cycle.change(db,n,"review",design.digest(report))
        cycle.review(self.home,n,note(verdict,tags=tags))

    def test_blind_freeze_and_comparison(self):
        self.complete(tags=["unexplained"])
        before = cycle.status(self.home)
        key = self.do("task",data=dict(mode="blind",refs=[self.ref]))["id"]
        packet = self.do("packet",key=key)
        draft = json.dumps(packet)
        for s in ("secret","USDJPY:","direction","min_effect","screen","delta","generation",
                  "unexplained","priority","verdict","xhigh","manifest"):
            self.assertNotIn(s,draft)
        self.assertNotIn("data",packet["targets"]["T1"])
        with self.assertRaisesRegex(ValueError,"freeze_first"):
            self.do("finish",key=key,data=note("reject","T1"))
        self.do("freeze",key=key,data=proposal())
        with self.assertRaisesRegex(ValueError,"already_frozen"):
            self.do("freeze",key=key,data=proposal())
        evidence = self.do("packet",key=key)["targets"]["T1"]
        self.assertIn("periods",evidence["data"])
        self.assertNotIn("screen",str(evidence))
        self.assertNotIn("secret",str(evidence))
        self.do("finish",key=key,data=note("reject","T1"))
        with self.assertRaises(ValueError):
            self.do("finish",key=key,data=note("support","T1"))
        result = self.do("compare")[0]
        self.assertEqual(result["comparison"],"opposed")
        self.assertFalse(result["independent"] or result["promotable"])
        self.assertEqual(before,cycle.status(self.home))
        report = self.do("integration")
        self.assertEqual(report["max_completed"],1)
        self.assertEqual(report["disagreements"][0]["ref"],self.ref)
        self.assertIn("max_opposed",report["candidates"][0]["reasons"])
        self.assertEqual(len(self.do("history",effort="max")["followups"]),1)
        self.assertEqual(len(self.do("history",effort="xhigh")["first_pass"]),1)

    def test_reference_scope_and_issue_lifecycle(self):
        self.complete()
        key = self.do("issue",data=dict(kind="gap",refs=[self.ref],question="missing block"))["id"]
        self.assertEqual(self.do("candidates")["candidates"][0]["issues"],[key])
        self.do("resolve",key=key,data="reviewed")
        self.assertFalse(self.do("candidates")["open_issues"])
        self.do("reopen",key=key,data="new evidence")
        self.assertEqual(len(self.do("issues")["history"]),3)
        with self.assertRaisesRegex(ValueError,"references"):
            self.do("task",data=dict(mode="synthesis",refs=["2/fake",self.ref]))
        with self.assertRaises(ValueError):
            self.do("task",data=dict(mode="synthesis",refs=[self.ref,self.ref]))
        self.assertEqual(len(self.do("candidates")["uncovered"]),41)

    def test_conflicts_and_cross_study_evidence(self):
        self.complete()
        self.complete(2,"reject")
        board = self.do("candidates")["candidates"]
        self.assertTrue(all(x["priority"]=="S" and "contradiction" in x["reasons"] for x in board))
        second = "2/secret_id"
        key = self.do("task",data=dict(mode="synthesis",refs=[self.ref,second]))["id"]
        self.assertEqual(len(self.do("packet",key=key)["targets"]),2)
        self.do("cancel",key=key,data="new plan")
        with self.assertRaises(ValueError):
            self.do("freeze",key=key,data=proposal())
        task = self.do("task",data=dict(mode="refute",refs=[second]))["id"]
        self.assertIn("secret_finding",str(self.do("packet",key=task)))
        different = proposal()
        different["proposals"]["T1"]["direction"] = -1
        self.do("freeze",key=task,data=different)
        self.do("finish",key=task,data=note("support","T1"))
        self.assertEqual(self.do("compare",key=task)[0]["comparison"],"different_criteria")

    def test_audits_and_unknown_effort(self):
        c = config(1)
        c["researcher"] = profile("max")
        with self.assertRaises(ValueError):
            cycle.register(self.home,self.root,c)
        del c["researcher"]
        cycle.register(self.home,self.root,c)
        self.assertEqual(self.do("integration")["first_pass_counts"],{"unknown":1})
        with self.assertRaises(ValueError):
            self.do("task",data=dict(mode="blind",refs=[self.ref]))

    def test_legacy_unknown_not_xhigh(self):
        first = self.root/"legacy"
        first.mkdir()
        m = cycle.digest_file(self.root/"manifest.json")
        def save(name,content):
            (first/name).write_text(json.dumps(content),encoding="utf-8")
            return cycle.digest_file(first/name)
        files = {"plan.json":save("plan.json",dict(id="a",input=dict(manifest=m))),
                 "analysis.json":save("analysis.json",dict(plan="a",primary=[
                     dict(volume=v,metric=k,phases=[1.,-1.,2.],delta=1.,stable=False)
                     for v in (1,2) for k in ("high","low","abs","up")]))}
        save("result.json",dict(round=1,cap=96,stopped=True,files=files,
                                ledger=dict(hypothesis="a",result="b",refutation="c")))
        self.home = self.root/"continued"
        cycle.init(self.home,self.root,first)
        view = self.do("integration")
        self.assertEqual(len(view["items"]),8)
        self.assertTrue(all(item["researcher"]["effort"]=="unknown" for item in view["items"].values()))
        task = self.do("task",data=dict(mode="blind",refs=["1/baseline-1"]))["id"]
        self.do("freeze",key=task,data=proposal())
        self.do("finish",key=task,data=note("support","T1"))
        self.assertEqual(self.do("compare")[0]["comparison"],"unattributed")

    def test_tamper_detection(self):
        self.complete()
        self.do("task",data=dict(mode="refute",refs=[self.ref]))
        with cycle.transaction(self.home) as db:
            db.execute("UPDATE followup_log SET payload='{}'")
        with self.assertRaises((KeyError,ValueError)):
            self.do("integration")
        with cycle.transaction(self.home) as db:
            db.execute("UPDATE rounds SET review='{}'")
        with self.assertRaisesRegex(ValueError,"changed_review"):
            self.do("integration")

    def test_screening_boundaries(self):
        self.complete()
        item = self.do("integration")["items"][self.ref]
        score = item["result"]
        score.update(p_approx=score["budget"]*2,screen=False)
        self.assertIn("borderline",portfolio.flags(item))
        score.update(p_approx=None)
        self.assertIn("insufficient",portfolio.flags(item))
        score["periods"]["2"]["delta"] = -1.
        self.assertIn("period_specific",portfolio.flags(item))
