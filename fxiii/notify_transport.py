"""Fx_II e1fd145 notification transport boundaries. No credentials on disk."""
from contextlib import closing
from dataclasses import dataclass
from email.message import EmailMessage
from hashlib import sha256
from http.client import HTTPSConnection
import json
import re
import smtplib
import ssl

MAIL_KEYS = ("GMAIL_ENABLED","GMAIL_USER","GMAIL_TO","GMAIL_APP_PASSWORD",
             "GMAIL_SMTP_HOST","GMAIL_SMTP_PORT")
LINE_KEYS = ("LINE_ACCESS_TOKEN","LINE_USER_ID","LINE_URL","FXII_LINE_EXPECTED_BOT_ID")
PUSH = "/v2/bot/message/push"
HOST = "api.line.me"


def user_settings():
    """Only HKCU. Never fall back to machine, shell or child-process overrides."""
    import winreg
    values = {}
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
        for name in MAIL_KEYS + LINE_KEYS:
            try:
                value, kind = winreg.QueryValueEx(key,name)
                if kind in (winreg.REG_SZ,winreg.REG_EXPAND_SZ) and isinstance(value,str):
                    values[name] = value
            except FileNotFoundError:
                pass
    return values


def fingerprint(*fields):
    return sha256("\0".join(fields).encode()).hexdigest()


@dataclass(frozen=True, repr=False)
class Target:
    channel: str
    sender: str
    recipient: str
    secret: str

    @property
    def binding(self):
        return fingerprint(self.channel,self.sender,self.recipient)


def target(values, channel):
    if channel == "mail":
        on,user,to,pwd,host,port = (values.get(k,"") for k in MAIL_KEYS)
        pwd = pwd.replace(" ","")
        if (on.lower() == "true" and host == "smtp.gmail.com" and port == "465"
                and re.fullmatch("[a-zA-Z0-9]{16}",pwd)
                and all(re.fullmatch(r"[a-zA-Z0-9_.+%-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",s)
                        for s in (user,to))):
            return Target(channel,user,to,pwd)
    elif channel == "line":
        token,user,url,bot = (values.get(k,"") for k in LINE_KEYS)
        if (url == "https://"+HOST+PUSH and re.fullmatch("[!-~]+",token)
                and all(re.fullmatch("U[0-9a-fA-F]{32}",s) for s in (user,bot))):
            return Target(channel,bot,user,token)
    return None


def smtp(cfg, subject=None, body=None):
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com",465,timeout=10,context=ssl.create_default_context()) as client:
            client.login(cfg.sender,cfg.secret)
            if subject is None:
                return "ready"
            msg = EmailMessage()
            msg["From"],msg["To"],msg["Subject"] = cfg.sender,cfg.recipient,subject
            msg.set_content(body)
            return "failed" if client.send_message(msg) else "accepted"
    except smtplib.SMTPResponseException as exc:
        return "temporary" if 400 <= exc.smtp_code < 500 else "failed"
    except smtplib.SMTPRecipientsRefused:
        return "failed"
    except Exception:
        return "unknown"


def line_request(cfg, path, payload=None, retry_key=None):
    headers = {"Authorization":"Bearer "+cfg.secret}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        headers.update({"Content-Type":"application/json","X-Line-Retry-Key":retry_key})
    # One fixed TLS origin. Never follow a redirect with a bearer credential.
    with closing(HTTPSConnection(HOST,timeout=8,context=ssl.create_default_context())) as conn:
        conn.request("GET" if body is None else "POST","/v2/bot/"+path,body,headers)
        response = conn.getresponse()
        if body is not None:
            if response.status == 200 or (response.status == 409 and response.getheader("x-line-accepted-request-id")):
                return "accepted"
            return "unknown" if response.status >= 500 else "failed"
        if response.status != 200:
            raise ValueError("provider_unavailable")
        return json.loads(response.read(16384))


def line_ready(cfg):
    try:
        if line_request(cfg,"info")["userId"] != cfg.sender:
            return "wrong_bot"
        quota = line_request(cfg,"message/quota")
        used = line_request(cfg,"message/quota/consumption")["totalUsage"]
        if type(used) is not int or used < 0:
            return "blocked"
        if quota["type"] == "limited":
            cap = quota["value"]
            if type(cap) is not int or cap <= used:
                return "quota"
        elif quota["type"] != "none":
            return "blocked"
        return "ready"
    except Exception:
        return "blocked"


def deliver(cfg, subject, body, key):
    if cfg.channel == "mail":
        return smtp(cfg,subject,body)
    result = line_ready(cfg)
    if result != "ready":
        return result
    try:
        return line_request(cfg,"message/push",
                            {"to":cfg.recipient,"messages":[{"type":"text","text":body[:1800]}]},key)
    except Exception:
        return "unknown"
