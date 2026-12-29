"""Publish status without making dashboard readers a dependency of collection."""
import time


def publish_text(path,text):
    temp=path.with_suffix(".tmp")
    temp.write_text(text,encoding="utf-8")
    for delay in (.02,.05,.1,.2,None):
        try:
            temp.replace(path)
            return True
        except PermissionError:
            if delay is None:
                return False
            time.sleep(delay)
