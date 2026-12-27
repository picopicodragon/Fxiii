"""旧ソースのGit blob原本を保全。作業ツリーや変換フィルターを使わない。"""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from .migrate import digest


def blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def build(repo, output, manifest):
    if output.exists():
        raise FileExistsError(output)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])
    revision = manifest["revision"]
    if git("rev-parse", "--verify", revision + "^{commit}").decode().strip() != revision:
        raise ValueError("reference revision mismatch")
    expected = {}
    for f in manifest["files"]:
        name = f["path"]
        if (not name or name in expected or "\\" in name or
                PurePosixPath(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))):
            raise ValueError("invalid reference path")
        expected[name] = (f["blob"], f["bytes"])
    observed = {}
    for row in git("ls-tree", "-r", "-z", "--full-tree", revision).split(b"\0"):
        if not row:
            continue
        meta, path = row.split(b"\t", 1)
        mode, kind, sha = meta.decode("ascii").split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError("unsupported reference tree entry")
        observed[path.decode("utf-8")] = sha
    if observed != {name: value[0] for name, value in expected.items()}:
        raise ValueError("reference tree mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    # cat-file returns raw blob bytes, irrespective of autocrlf or export attributes.
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, (sha, size) in sorted(expected.items()):
            data = git("cat-file", "blob", sha)
            if len(data) != size or blob_id(data) != sha:
                raise ValueError("reference blob mismatch")
            z.writestr(name, data)
    with zipfile.ZipFile(output) as z:
        if len(z.namelist()) != len(expected) or set(z.namelist()) != set(expected):
            raise ValueError("reference member mismatch")
        for name, (sha, size) in expected.items():
            data = z.read(name)
            if len(data) != size or blob_id(data) != sha:
                raise ValueError("reference archive mismatch")
    return {"status": "REFERENCE_ARCHIVE_VERIFIED", "revision": revision,
            "files": len(expected), "sha256": digest(output)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads((Path(__file__).resolve().parent.parent / "docs/source-manifest.json").read_text(encoding="utf-8"))
    print(json.dumps(build(a.repo, a.output, manifest), indent=2))


if __name__ == "__main__":
    main()
