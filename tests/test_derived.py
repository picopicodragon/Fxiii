import copy
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from fxiii.derived import evaluate as ev, pullback as pb, rules, registry, replay
from fxiii.mesh import core, validation
from fxiii.research import ResearchLedger
from fxiii.journal import canonical
from fxiii.migrate import run as migrate, digest

NOW=1800000000
BOOK='FP01/T01/exploratory/early/without'
PULL='recorded/pullback/'+BOOK
RISK='recorded/risk/'+BOOK+'/all'

def sample():
    def frame(name,cs):
        sec=pb.FRAMES[name]; close=NOW//sec*sec
        return {'origin':close,'bars':[{'t':close-(len(cs)-i)*sec,'o':c,'h':c+.005,'l':c-.005,'c':c,'v':100} for i,c in enumerate(cs)]}
    return {'symbol':'USDJPY','observation_id':'synthetic','observed_at':NOW,'quote':{'at':NOW-1,'bid':150.,'ask':150.001},
            'market':'open','spread_ok':True,'spread_cap_pips':2,'context':{},'evidence_class':'prospective_observation',
            'frames':{'M15':frame('M15',[149+i*.03 for i in range(22)]),'M5':frame('M5',[150-i*.03 for i in range(22)]),
                      'M1':frame('M1',[150.2-i*.01 for i in range(21)]+[150.12])}}

def rule():
    r={'source':'seed','strategy':'DISCOVERY','feature':'adx','op':'ge','threshold':20.,'side':'BUY','horizon':1,'created':NOW-1,'mesh_registration':None}
    r['id']=registry.ident_rule(r)[0]
    return r

def lineage():
    r=rule();m={'old':PULL,'mesh_direction':PULL}
    c={'cohort':'archive','config':dict(core.DEFAULT)}
    c['id']=hashlib.sha256((c['cohort']+canonical(c['config'])).encode()).hexdigest()[:16]
    return {'execution':False,'partitions':[{'partition':'partition-001','rules':[r],'modules':[m],'candidates':[c],'unregistered_event_sources':{}},
                                            {'partition':'partition-002','rules':[dict(r)],'modules':[],'candidates':[],'unregistered_event_sources':{}}]}

class DerivedTests(unittest.TestCase):
    def test_registry_dedup_and_tamper(self):
        raw=lineage();a=registry.build(raw)
        self.assertEqual(a['summary']['unique_rules'],1)
        self.assertEqual(a['summary']['rule_registrations'],2)
        self.assertEqual(a['summary']['module_states'],{'formula':1})
        bad=copy.deepcopy(raw);bad['partitions'][0]['rules'][0]['threshold']=21
        with self.assertRaises(ValueError):registry.build(bad)
        bad=copy.deepcopy(raw);bad['partitions'][0]['candidates'][0]['config']['exit']='TRAIL'
        with self.assertRaises(ValueError):registry.build(bad)
        self.assertEqual(registry.placement('source/exit_v2/G_FUND',{})['state'],'pending')

    def test_pullback_risk_and_future_block(self):
        e=sample();res=ev.evaluate(PULL,e,NOW)
        self.assertEqual(res.status,'enter',res)
        self.assertEqual(res.side,'BUY')
        e['context']={'fundamental':{'at':NOW-1,'risk_flags':['MARKET_CONTEXT_CONFLICT']}}
        self.assertEqual(ev.evaluate(PULL,e,NOW).status,'blocked')
        r=ev.evaluate(RISK,e,NOW)
        self.assertTrue(r.counterfactual);self.assertFalse(r.execution);self.assertEqual(r.status,'enter')
        e['context']['fundamental']['risk_flags']=['STALE_PRICE']
        self.assertNotEqual(ev.evaluate(RISK,e,NOW).status,'enter')
        e=sample();e['frames']['M1']['origin']=NOW+60
        self.assertEqual(ev.evaluate(PULL,e,NOW).status,'missing')
        e=sample();e['quote']['at']=NOW+1
        self.assertEqual(ev.evaluate(PULL,e,NOW).status,'missing')

    def test_gateway_and_archive_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=ResearchLedger(Path(d)/'mesh.sqlite3')
            p=registry.placement(PULL,{})
            config={**core.DEFAULT,'direction':'source/derived/'+p['research_key']}
            ledger.register_derived(PULL,config,NOW-100)
            with self.assertRaises(ValueError):ledger.register_derived(RISK,config,NOW-100)
            e=sample(); old={**e,'evidence_class':'archived_descriptive_not_forward'}
            with self.assertRaises(ValueError):ledger.capture_derived(old,[PULL],NOW,.1)
            result=ledger.capture_derived(e,[PULL,RISK],NOW,.1)
            self.assertEqual(result['mesh_paths'],1);self.assertFalse(result['execution'])
            with ledger.db() as db:
                sources=json.loads(db.execute('SELECT sources FROM mesh_events').fetchone()[0])
                self.assertEqual(set(sources),{config['direction']})
                self.assertEqual(db.execute('SELECT COUNT(*) FROM derived_evaluations').fetchone()[0],2)
            with self.assertRaises(ValueError):ledger.capture(dict(symbol='USDJPY',side='BUY',at=NOW,received_at=NOW,horizon=3600,atr=.1,sources={RISK:{'decision':'accepted'}},features={},selectors={},policy_evidence={}),NOW)

    def test_rule_feature_time_and_replay(self):
        r=rule();e=sample();e['rule_features']={'adx':{'at':NOW,'value':22},'h1_bp':{'at':NOW,'value':5}}
        self.assertEqual(ev.evaluate('source/unified/'+r['id'],e,NOW,{r['id']:r}).status,'enter')
        e['rule_features']['adx']['at']=NOW+1
        self.assertEqual(ev.evaluate('source/unified/'+r['id'],e,NOW,{r['id']:r}).status,'missing')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); old=p/'old';old.mkdir();raw=lineage();raw['partitions']=raw['partitions'][:1]
            with closing(sqlite3.connect(old/'fxii.sqlite3')) as db,db:
                db.executescript('CREATE TABLE strategy_cycles(account,server,at,data); CREATE TABLE ai_quality_quotes(account,server,symbol,at,bid,ask);')
            with closing(sqlite3.connect(old/'mesh-research.sqlite3')) as db,db:
                db.executescript('CREATE TABLE mesh_registry(account,server); CREATE TABLE mesh_events(account,server); CREATE TABLE mesh_modules(account,server,module);'+validation.SCHEMA)
                db.execute('INSERT INTO mesh_modules VALUES(?,?,?)',(1,'test',PULL))
            with closing(sqlite3.connect(old/'nextgen-research.sqlite3')) as db,db:
                db.executescript('CREATE TABLE rules(account,server,id,created,source,strategy,feature,op,threshold,side,horizon); CREATE TABLE samples(account,server,symbol,at,features,eligible); CREATE TABLE trials(account,server,rule,symbol,at);')
                db.execute('INSERT INTO rules VALUES(?,?,?,?,?,?,?,?,?,?,?)',(1,'test',*(r[k] for k in ('id','created','source','strategy','feature','op','threshold','side','horizon'))))
                db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?)',(1,'test','USDJPY',NOW,'{"adx":22,"h1_bp":5}','[]'))
                db.execute('INSERT INTO trials VALUES(?,?,?,?,?)',(1,'test',r['id'],'USDJPY',NOW))
            snap=p/'snap';migrate(old,snap);source=p/'lineage.json';source.write_text(json.dumps(raw))
            hashes={x.name:digest(x) for x in snap.iterdir()}
            result=replay.run(snap,source,p/'replay')
            self.assertEqual(result['rule_predicates'],{'match':1})
            self.assertEqual(result['recorded_trial_predicates'],{'match':1})
            self.assertEqual(hashes,{x.name:digest(x) for x in snap.iterdir()})
