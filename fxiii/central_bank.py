"""Official meeting dates. Standard announcement times are estimates, never releases."""
from datetime import datetime, timezone, timedelta
from html.parser import HTMLParser
import re

from .market_feed import us_dst_bounds

PAGES = {
    "FOMC": ("USD", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"),
    "ECB_meetings": ("EUR", "https://www.ecb.europa.eu/press/calendars/mgcgc/html/index.en.html"),
}
CURRENCY = {"BLS": "USD", **{k:v[0] for k,v in PAGES.items()}}
MONTHS = "January February March April May June July August September October November December".lower().split()


class Dates(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = []
        self.key = self.tag = None

    def handle_starttag(self, tag, attrs):
        classes = dict(attrs).get("class") or ""
        key = next((k for k in ("month", "date") if "fomc-meeting__"+k in classes.split()), None)
        if key or tag in ("dt","dd","h4"):
            self.key, self.tag, self.parts = key or tag, tag, []

    def handle_data(self, data):
        if self.key:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if self.tag == tag:
            self.fields.append((self.key," ".join("".join(self.parts).split())))
            self.key = self.tag = None


def announcement(day, bank):
    if bank == "FOMC":
        lo, hi = us_dst_bounds(day.year)
        return day.replace(hour=18 if lo <= day.timestamp() < hi else 19).timestamp()
    def sunday(month):
        last = datetime(day.year,month,31,tzinfo=timezone.utc)
        return last-timedelta(days=(last.weekday()+1)%7)
    return day.replace(hour=12 if sunday(3)<=day<sunday(10) else 13,minute=15).timestamp()


def events(bank, text, now):
    parser = Dates()
    parser.feed(text)
    parser.close()
    year = month = date = None
    dates = set()
    for key, value in parser.fields:
        if bank == "FOMC":
            if key == "h4":
                found = re.match(r"^(20\d\d) FOMC Meetings\b",value)
                year = int(found[1]) if found else None
                month = None
            elif key == "month":
                name = value.lower().split("/")[-1].strip(" .")
                month = next((i for i,m in enumerate(MONTHS,1)
                              if len(name)>=3 and m.startswith(name)),None)
            elif key == "date" and year and month:
                match = re.fullmatch(r"\d{1,2}\s*[-–]\s*(\d{1,2})\*?",value)
                if match:
                    dates.add(datetime(year,month,int(match[1]),tzinfo=timezone.utc))
                month = None
        elif bank == "ECB_meetings":
            if key == "dt":
                date = value if re.fullmatch(r"\d\d/\d\d/20\d\d",value) else None
            elif key == "dd" and date:
                if ": monetary policy meeting" in value.lower() and "(day 2)" in value.lower():
                    dates.add(datetime.strptime(date,"%d/%m/%Y").replace(tzinfo=timezone.utc))
                date = None
    if not dates:
        raise ValueError("unrecognized_schedule")
    for day in sorted(dates):
        at = announcement(day,bank)
        if now < at <= now+7*86400:
            yield dict(source=bank,scheduled=at,observed=now,
                       title=bank+" policy decision (estimated time)")
