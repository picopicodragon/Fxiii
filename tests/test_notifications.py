"""Offline notification contract tests. No real settings, SMTP, LINE or broker."""
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from fxiii import notify_transport as t, notifications as worker, research_cycle as cycle
from fxiii import notification_queue as q, notice_events as events


def fixture():
    return dict(zip(t.MAIL_KEYS+t.LINE_KEYS,("true","from@example.invalid","to@example.invalid",
                "a"*16,"smtp.gmail.com","465","fake-token","U"+"1"*32,
                "https://api.line.me/v2/bot/message/push","U"+"2"*32)))


class Notifications(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.now = 1728000000
        self.env = fixture()
        self.calls = []

    def deliver(self,cfg,subject,body,key):
        self.calls.append((cfg.channel,body))
        return "accepted"

    def dispatch(self,offset=0,channel="mail",send=None):
        return q.dispatch(self.root,channel,self.env,self.now+offset,send or self.deliver)

    def queue(self,kind="urgent",num=1):
        with q.transaction(self.root) as db:
            for i in range(num):
                q.enqueue(db,q.get(db,"policy"),"forward",kind,str(i),"example",self.now)

    def test_config_origin_and_identity(self):
        self.assertEqual(q.status(self.root),{"enabled":[]})
        for key in t.MAIL_KEYS+t.LINE_KEYS:
            env = dict(self.env)
            del env[key]
            self.assertIsNone(t.target(env,"mail" if key in t.MAIL_KEYS else "line"))
        self.assertIsNone(t.target(dict(self.env,LINE_URL="https://example.invalid"),"line"))
        self.assertIsNone(t.target(dict(self.env,GMAIL_TO="a@example.invalid\nBcc:b@example.invalid"),"mail"))
        with patch.object(t,"line_request",return_value={"userId":"wrong"}) as call:
            self.assertEqual(t.deliver(t.target(self.env,"line"),"test","test","key"),"wrong_bot")
            self.assertEqual(call.call_count,1)
        with patch.object(t,"line_request",side_effect=[{"userId":self.env[t.LINE_KEYS[-1]]},
                {"type":"limited","value":3},{"totalUsage":3}]) as call:
            self.assertEqual(t.deliver(t.target(self.env,"line"),"test","test","key"),"quota")
            self.assertEqual(call.call_count,3)

    def test_tls_and_preflight(self):
        with patch.object(t.smtplib,"SMTP_SSL") as smtp, patch.object(t,"line_request",side_effect=[
                {"userId":self.env[t.LINE_KEYS[-1]]},{"type":"limited","value":5},{"totalUsage":0}]):
            result = worker.check(self.env,q.SCOPES)
            self.assertEqual(result,dict(mail="ready",line="ready"))
            client = smtp.return_value.__enter__.return_value
            client.login.assert_called_once()
            client.send_message.assert_not_called()
            client.send_message.return_value = {}
            self.assertEqual(t.smtp(t.target(self.env,"mail"),"title","notice"),"accepted")
            self.assertEqual(smtp.call_args.args,("smtp.gmail.com",465))
            self.assertTrue(smtp.call_args.kwargs["context"].check_hostname)

    def test_unknown_not_resent_and_rotated_recipient_blocked(self):
        q.configure(self.root,["forward"],self.env,self.now)
        self.queue()
        def fail(*a):
            raise OSError("private")
        self.assertEqual(self.dispatch(send=fail),"unknown")
        self.queue(num=2)
        self.assertIsNone(self.dispatch(20))
        self.env["GMAIL_TO"] = "different@example.invalid"
        self.assertIsNone(self.dispatch(301))
        self.assertEqual(q.status(self.root)["events"],dict(unknown=1,blocked=1))
        self.assertEqual(self.calls,[])
        content = (self.root/q.DB).read_bytes()
        for secret in ("private","example.invalid","a"*16,"fake-token"):
            self.assertNotIn(secret.encode(),content)

    def test_digest_expiry_and_disable(self):
        q.configure(self.root,["forward"],self.env,self.now)
        self.queue("digest",12)
        self.assertIsNone(self.dispatch(7199))
        self.assertEqual(self.dispatch(7200),"accepted")
        self.assertEqual(self.calls[0][1].count("example"),10)
        self.assertIn("12件",self.calls[0][1])
        self.queue(num=13)
        self.assertIsNone(self.dispatch(86400))
        self.queue(num=14)
        q.configure(self.root,[],{},self.now+90000)
        self.assertIsNone(self.dispatch(90000))
        self.assertEqual(q.status(self.root)["enabled"],[])

    def test_only_verified_positions(self):
        q.configure(self.root,["positions","forward"],self.env,self.now)
        args = dict(demo=True,server="RakutenSecurities-Demo",account_ref="private",magic=7,
                    currency="JPY",complete=True,symbol="EURUSD")
        pos = dict(ticket=42,symbol="EURUSD",magic=7,lots=.25,sl=0,tp=0,side="BUY")
        def sample(i,rows,history=(),**extra):
            return events.verified_positions(self.root,observed=self.now+i,now=self.now+i,
                       positions=rows,closed=history,**{**args,**extra})
        self.assertFalse(sample(1,[pos]))
        self.assertFalse(sample(2,[]))
        self.assertFalse(sample(3,[dict(pos,lots=1)],demo=False))
        self.assertFalse(sample(4,[dict(pos,lots=1)],complete=False))
        self.assertFalse(sample(5,[dict(pos,magic=99)]))
        self.assertTrue(sample(6,[dict(pos,lots=1)]))
        self.assertFalse(sample(5,[pos]))
        self.assertTrue(sample(7,[],[dict(pos,confirmed=True)]))
        self.assertEqual(self.dispatch(7,"line"),"accepted")
        self.assertIn("決済1",self.calls[0][1])
        self.assertNotIn("private",self.calls[0][1])
        self.assertEqual(self.dispatch(7),"accepted")
        for i in range(8,13):
            self.assertTrue(sample(i,[dict(pos,lots=i)]))
            self.dispatch(i,"line")
        self.assertEqual(sum(k=="line" for k,b in self.calls),5)

    def test_active_forward_isolated(self):
        q.configure(self.root,["forward","positions"],self.env,self.now)
        path = self.root/"forward-status.local.json"
        path.write_text(json.dumps(dict(at=self.now,feed={"expected_session":"holiday"})))
        with closing(sqlite3.connect(self.root/"journal.sqlite3")) as db,db:
            db.execute("CREATE TABLE decisions(id INTEGER PRIMARY KEY,layer TEXT,at REAL,payload TEXT)")
            db.executemany("INSERT INTO decisions(layer,at,payload) VALUES(?,?,?)",[
                ("SAFETY",self.now-60,"{}"),
                ("L2",self.now,json.dumps(dict(symbol="USDJPY",decided_at=1,strategy_id="private"))),
                ("L1_MACRO",self.now,json.dumps(dict(id="private",reason="event")))])
        self.assertTrue(worker.observe(self.root,self.now,"one"))
        self.assertFalse(worker.observe(self.root,self.now+1,"two"))
        self.assertIsNone(self.dispatch(1,"line"))
        self.assertEqual(self.dispatch(1),"accepted")
        self.assertIn("重要イベント",self.calls[0][1])
        self.assertNotIn("private",self.calls[0][1])
        self.assertNotIn("安全停止",self.calls[0][1])
        self.assertEqual(self.dispatch(2),"accepted")
        self.assertIsNone(self.dispatch(3))
        worker.observe(self.root,self.now+650,"one")
        self.assertEqual(self.dispatch(650),"accepted")
        self.assertIn("状態更新停止",self.calls[-1][1])

    def test_decile_thresholds(self):
        for total in (1,3,10,29,96):
            with self.subTest(total=total), patch.object(cycle,"record") as record:
                for done in range(1,total+1):
                    cycle.progress(None,2,done,total)
                    self.assertEqual([int(c.args[-1]) for c in record.call_args_list],
                                     list(range(10,min(99,done*100//total)+1,10)))

    def test_research_progress_resume_and_privacy(self):
        q.configure(self.root,["research"],self.env,self.now,self.root)
        with closing(sqlite3.connect(self.root/"correlation-cycles.sqlite3")) as db:
            db.execute("CREATE TABLE journal(at TEXT,number INTEGER,action TEXT,detail TEXT)")
            def record(i,action,detail="private"):
                stamp = datetime.fromtimestamp(self.now+i,timezone.utc).isoformat()
                db.execute("INSERT INTO journal VALUES(?,?,?,?)",(stamp,1 if i<0 else 2,action,detail))

            def scan(i,owner="test",replace=False):
                db.commit()
                self.assertTrue(worker.observe(self.root,self.now+i,owner,replace=replace))
                for _ in range(16):
                    if not self.dispatch(i):
                        break
                self.assertIsNone(self.dispatch(i,"line"))

            record(-1,"done")
            record(1,"running")
            record(1,"progress","private")
            record(1,"progress","25")
            record(1,"progress","100")
            record(1,"progress","10")
            record(2,"progress","20")
            scan(1)
            self.assertEqual(len(self.calls),2)
            scan(2)
            self.assertEqual(len(self.calls),3)
            self.assertIn("10%",self.calls[1][1])
            self.assertIn("20%",self.calls[2][1])
            record(3,"paused")
            record(4,"running")
            record(4,"progress","20")
            scan(5,"new",True)
            self.assertFalse(worker.observe(self.root,self.now+5,"test"))
            self.assertIn("再開",self.calls[-1][1])
            for mark in range(30,100,10):
                record(6,"progress",str(mark))
            record(7,"review")
            record(8,"done")
            scan(9,"new")
            scan(10,"new")
        output = str(self.calls)
        percent = [body for channel,body in self.calls if "%" in body]
        self.assertEqual(len(percent),10)
        for i,body in enumerate(percent,1):
            self.assertIn(f" {i*10}%",body)
            self.assertEqual(body.count("%"),1)
        self.assertIn("計算完了",percent[-1])
        self.assertIn("考察完了",output)
        for value in ["private","secret","第1/96","25%","75%"]:
            self.assertNotIn(value,output)
