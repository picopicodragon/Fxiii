"""旧ソース/論文根拠の固定コミット保全。checkoutも旧運用変更も行わない。"""
import argparse,json,hashlib,subprocess,zipfile
from pathlib import Path
from .migrate import digest

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();m=json.loads((Path(__file__).resolve().parent.parent/"docs/source-manifest.json").read_text(encoding="utf-8"))
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["git","-C",str(a.repo),"archive","--format=zip","--output="+str(a.output.resolve()),m["revision"]],check=True)
    expected={f["path"]:f["blob"] for f in m["files"]}
    with zipfile.ZipFile(a.output) as z:
        observed={}
        for member in z.infolist():
            if member.is_dir():continue
            data=z.read(member);observed[member.filename]=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    if expected!=observed:raise ValueError("reference blob mismatch; archive retained locally for diagnostics")
    print(json.dumps({"status":"REFERENCE_ARCHIVE_VERIFIED","revision":m["revision"],"files":len(observed),"sha256":digest(a.output)},indent=2))
if __name__=="__main__":main()
