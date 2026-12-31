"""Synthetic only. No network, market terminal or operator files."""
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fxiii import public_macro as feeds, layer_one as l1, technical, selection
from fxiii.contracts import ModelSettings
from fxiii.forward import ResearchProvider
from fxiii.runtime import Runtime
from test_market_runtime import fixture, NOW, integrated
import test_selection as choices

RSS = """<rss><channel><item><title>Federal Reserve policy</title>
<pubDate>Thu, 24 Dec 2026 11:30:00 GMT</pubDate><description>&lt;b&gt;Synthetic&lt;/b&gt;</description>
</item><item><title>Fed policy tomorrow</title><pubDate>Fri, 25 Dec 2026 11:30:00 GMT</pubDate></item>
<item><title>Undated</title></item></channel></rss>"""
ATOM = """<feed xmlns="urn:test"><entry><title>BOJ decision</title>
<updated>2026-12-24T11:40:00Z</updated></entry></feed>"""


class LayerOneTests(unittest.TestCase):
    def test_partial_assessment_requires_valid_evidence(self):
        rows={c:dict(bias="UNKNOWN",confidence=0,reason="none",citations=[],scores=[]) for c in l1.CURRENCIES}
        rows["USD"]=dict(bias="UP",confidence=.6,reason="supported",citations=[0],scores=["policy:50"])
        rows["JPY"]=dict(rows["USD"])
        rows["EUR"]=dict(rows["USD"],scores=["invalid:3"])
        data=dict(headlines=[dict(currencies=["USD"])])
        raw=dict(currencies=rows,risks=[],counterargument="test",
                 scenarios=[dict(driver="d",impact="i",duration="t",refutation="r")]*2)
        clean,rejected=l1.isolate(raw,data)
        self.assertEqual(rejected,{"JPY":"unsupported_bias","EUR":"score_key"})
        self.assertEqual(clean["currencies"]["USD"],rows["USD"])
        self.assertEqual(clean["currencies"]["JPY"]["bias"],"UNKNOWN")
        self.assertEqual(rows["JPY"]["bias"],"UP")
        with self.assertRaises(ValueError):
            l1.isolate(dict(raw,scenarios=[]),data)
        with self.assertRaises(ValueError):
            l1.isolate(raw,dict(headlines=[dict(currencies=[])]))

    def test_settlement_before_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root/"bridge")
            rt=Runtime(root)
            events=[]
            from fxiii.runtime import collect
            def receipt(*args,**kwargs):
                events.append("collect")
                return collect(*args,**kwargs)
            with patch.object(rt,"settle",side_effect=lambda now: events.append("settle") or 0), \
                 patch("fxiii.runtime.collect",side_effect=receipt):
                result=rt.cycle(root/"bridge",2.5,clock=lambda:NOW)
            self.assertEqual(events,["settle","collect"])
            self.assertGreater(result["claimed"],0)
            self.assertFalse(result["execution"])

    def test_restricted_observations(self):
        rows = list(feeds.articles("Fed",RSS,NOW))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["summary"],"Synthetic")
        self.assertIn("USD",rows[0]["currencies"])
        with self.assertRaises(ValueError):
            list(feeds.articles("Fed","<!DOCTYPE rss>"+RSS,NOW))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertFalse(feeds.approved(root,"fetch_public_feeds"))
            archive = feeds.Archive(root)
            for name in ("Fed","news_yen"):
                archive.poll(name,lambda:NOW,lambda _:RSS)
            self.assertFalse(archive.snapshot(NOW-1)["news"])
            self.assertEqual(archive.snapshot(NOW)["news"],rows)
            self.assertFalse(archive.snapshot(NOW+72*3600)["news"])
            archive.poll("Fed",lambda:NOW+301,lambda _:"not xml")
            status = archive.snapshot(NOW+301)["status"]["Fed"]
            self.assertEqual((status["success"],status["errors"]),(NOW,1))

    def test_banxico_rdf_and_source_isolation(self):
        rdf = """<?xml version="1.0" encoding="ISO-8859-1"?>
        <rdf:RDF xmlns:rdf="urn:rdf" xmlns:dc="urn:dc"><item>
        <title>México</title><dc:date>2026-12-24T05:00:00-06:00</dc:date></item></rdf:RDF>"""
        row, = feeds.articles("Banxico",feeds.decode(rdf.encode("latin-1")),NOW)
        self.assertEqual(row["title"],"México")
        self.assertEqual(row["published"],NOW-3600)
        with tempfile.TemporaryDirectory() as d:
            archive = feeds.Archive(Path(d))
            def denied(_):
                raise feeds.FeedHTTPError(403)
            archive.poll("BLS",lambda:NOW,denied)
            archive.poll("BLS",lambda:NOW+1800,lambda _:RSS)
            archive.poll("Fed",lambda:NOW,lambda _:RSS)
            self.assertEqual(archive.health()["BLS"]["state"],"http_403")
            self.assertEqual(archive.health()["Fed"]["accepted"],1)
            self.assertEqual(len(archive.snapshot(NOW)["news"]),1)

    def test_calendar_release_and_future(self):
        text = "BEGIN:VCALENDAR\nBEGIN:VEVENT\nDTSTART;TZID=America/New_York:20261224T083000\nSUMMARY:CPI\nEND:VEVENT\nEND:VCALENDAR"
        self.assertEqual(list(feeds.calendar(text,NOW))[0]["scheduled"],NOW+5400)
        self.assertFalse(list(feeds.calendar(text.replace("SUMMARY","STATUS:CANCELLED\nSUMMARY"),NOW)))
        item = dict(currency="USD",indicator="CPI",release_utc="2026-12-24T11:30:00Z",
                    consensus=2,actual=3,previous=None,unit="%",source="synthetic",permission_confirmed=True)
        self.assertEqual(feeds.release(item,NOW)["surprise"],1)
        with self.assertRaises(ValueError):
            feeds.release(item,NOW-3600)
        with self.assertRaises(ValueError):
            feeds.release(dict(item,permission_confirmed=False),NOW)

    def test_closed_metrics(self):
        bars = [dict(c=i,h=i+1,l=i-1) for i in range(1,81)]
        self.assertIsNone(technical.metrics(bars[:64]))
        m = technical.metrics(bars)
        self.assertEqual([m[k] for k in ("ema20","ema50","rsi","atr","adx")],[70.5,55.5,100,2,100])
        self.assertEqual(technical.states(m,{},81)["rapid"],"HIGH")
        self.assertIsNone(technical.carry({}))
        self.assertIsNone(technical.carry(dict(swap_type=0,swap_long="nan",swap_short=0,contract_size=100)))

    def test_conflict_reaches_selection(self):
        with tempfile.TemporaryDirectory() as d:
            ledger,j,obs,out = choices.SelectionTests().setup(d)
            class Review(choices.Choice):
                def select_contextual(self,payload,settings):
                    self.payload = payload
                    return super().select_contextual(payload,settings)
            model = Review("hold")
            result = selection.run(obs,replace(out,direction="UNKNOWN"),ledger,model,ModelSettings("fake",60,True),
                                   j,lambda:choices.NOW,exploratory=True,
                                   research_context={"layer_one":{"relation":"disagree"}})
            self.assertEqual(model.payload["layer_one"]["relation"],"disagree")
            self.assertFalse(result["dispatch"])

    def test_forecast_then_pair(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,OPENAI_API_KEY="mock"):
            root = Path(d)
            fixture(root/"bridge")
            rt = Runtime(root)
            with rt.journal.connect() as db:
                db.execute("UPDATE control SET value='0' WHERE name='emergency'")
            (root/"budget.local.json").write_text('{"monthly_jpy":100}')
            (root/"communication-consent.local.json").write_text(json.dumps(dict(
                external_communication_approved=True,destination="https://api.openai.com/v1/responses",
                scope="Fxiii research L1 outlook and L2 contextual selection",
                data=["market observations","derived evidence","strategy options","validation metrics"])))
            config = dict(model="mock",interval_seconds=600,budget=dict(max_calls_per_day=10,
                          operation_monthly_jpy=45,input_jpy_per_million=50,output_jpy_per_million=150,
                          max_input_tokens=16000,max_output_tokens=1200))
            p = ResearchProvider(root,rt,config=dict(layers={"L1":config,"L2":config}))
            rt.macro.poll("Fed",lambda:NOW-650,lambda _:RSS)
            rt.macro.poll("BOJ",lambda:NOW-650,lambda _:ATOM)
            calls = []
            def mock(body,key):
                payload = json.loads(body["input"][1]["content"])
                calls.append(payload)
                if "headlines" in payload:
                    biases = {c:dict(bias="UNKNOWN",confidence=0,reason="missing",citations=[],scores=[]) for c in l1.CURRENCIES}
                    biases["USD"]=dict(bias="UP",confidence=.6,reason="Fed",citations=[0],scores=["policy:50","h4:75"])
                    reply = dict(currencies=biases,risks=[],counterargument="test",
                                 scenarios=[dict(driver="test",impact="test",duration="test",refutation="test")]*2)
                else:
                    reply = integrated(payload)
                return dict(status="completed",usage=dict(input_tokens=200,output_tokens=100),
                            output=[dict(type="message",content=[dict(type="output_text",text=json.dumps(reply))])])
            p.transport=p.selection.transport=mock
            p.clock=lambda:NOW-610
            self.assertFalse(l1.refresh(rt,p))
            (root/"layer1-consent.local.json").write_text('{"scope":"fxiii-public-macro-v1","openai_analysis":true}')
            self.assertTrue(l1.refresh(rt,p))
            self.assertFalse(p.ready(NOW-600))
            self.assertTrue(p.ready(NOW))
            self.assertIsNone(l1.latest(rt.macro,NOW-611))
            record = l1.latest(rt.macro,NOW)
            self.assertIsNotNone(record,rt.macro_health)
            self.assertIsNone(l1.latest(rt.macro,NOW+6590))
            with closing(rt.macro.connect()) as db:
                self.assertIsNone(l1.plan(db,NOW,[],[]))
            p.clock=p.selection.clock=lambda:NOW
            result=rt.cycle(root/"bridge",2.5,clock=p.clock,provider2=p.selection,settings2=p.selection.settings,exploratory=True)
            self.assertFalse(result["execution"])
            self.assertEqual(len(calls),2)
            detail=rt.journal.view()["latest_l2_review"]["payload"]
            self.assertEqual(detail["model_response"]["assessment"]["conflict"],"disagree")
            self.assertEqual(detail["layer_one"]["legs"]["USD"]["direction"],1)
            self.assertEqual(detail["layer_one"]["legs"]["USD"]["policy"],.5)
            self.assertNotIn("reason",calls[1]["layer_one"]["legs"]["USD"])
            self.assertNotIn("observation",calls[0])
            self.assertNotIn("outlook",calls[1])
            self.assertIn("H4",calls[1]["layer_three"]["facts"]["frames"])
            self.assertTrue(p.ready(NOW))
            self.assertFalse(p.selection.ready(NOW+1))
            with self.assertRaises(ValueError):
                l1.validate_request(dict(calls[0],price=1))
            with self.assertRaises(ValueError):
                p.call("L1","outlook",p.settings,calls[1],l1.MACRO)
            self.assertNotIn("Federal Reserve policy",json.dumps(calls[1]))
            from fxiii import macro_replay
            digest = macro_replay.freeze(root,rt.macro.path)
            history = macro_replay.load(root,digest)
            self.assertIsNone(history.at(NOW-611))
            self.assertEqual(history.at(NOW)["id"],record["id"])
            self.assertEqual(l1.fund.pair(history.at(NOW),"USDJPY",NOW),calls[1]["layer_one"])
            self.assertIsNone(history.at(NOW+6590))
            self.assertIsNone(macro_replay.contrast(history.at(NOW),"USDJPY",NOW))
            (root/"macro-snapshots"/(digest+".json")).write_text("[]")
            with self.assertRaises(ValueError):
                macro_replay.load(root,digest)
            record["assessment"]["currencies"]["USD"]["citations"]=[100]
            with self.assertRaises(ValueError):
                l1.validate_macro(record["assessment"],calls[0])
