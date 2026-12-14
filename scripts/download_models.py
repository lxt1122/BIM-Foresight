"""Download the third-party IFC models (checked by sha256).

  python scripts/download_models.py tuwien-prepared [--from FILE]   # the prepared TU Wien IFC the TWP probe binds
  python scripts/download_models.py tuwien     # the original TU Wien IFC, then a local preparation (other sha256)
  python scripts/download_models.py audit      # every model of supplementary/real_model_audit/models.json

tuwien-prepared downloads tuwien_prepared.ifc from the latest GitHub Release
(https://github.com/lxt1122/BIM-Foresight/releases/latest/download/tuwien_prepared.ifc), or copies FILE, checks its
sha256 and places it at models/tuwien/prepared/tuwien_prepared.ifc, where the TWP code expects it.
tuwien downloads the original model and prepares it locally into models/tuwien/local/. The geometry is the same, but
the file differs from the Release copy in IfcOwnerHistory timestamps and in the GlobalIds of newly created relation
entities, so its sha256 is not the one the TWP bank binds and the TWP runners refuse it.

audit fetches every file listed in supplementary/real_model_audit/models.json (sources, licenses and sha256 there)
into models/ in that layout, and unpacks the DURAARK zip into models/dcr/.

The models are not part of this repository; README.md lists their sources, licenses and attribution. If a download
fails, fetch the file by hand from its source into the listed path; the sha256 is checked either way.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = ROOT / "models"
REPOSITORY = "https://github.com/lxt1122/BIM-Foresight"
RELEASE_DOWNLOAD = f"{REPOSITORY}/releases/latest/download"
TUWIEN_RAW = "RealWorldTestModel-EscapeRouteAnalysis-ZDB-v2.ifc"
PREPARED_SHA256 = "ac3ba702ced52f789c1aa4115e91a82c8a0dd27af774cdc68810c68c477bb1d4"
FILES = {
    "tuwien": [dict(path=f"tuwien/{TUWIEN_RAW}",
                    url=f"https://researchdata.tuwien.ac.at/records/wzp90-dmf60/files/{TUWIEN_RAW}?download=1",
                    sha256="759c5e5f516eb23eb4a9a5f113e626e35e995029ca153ee759ac94a59043652e", bytes=13512479)],
    "tuwien-prepared": [dict(path="tuwien/prepared/tuwien_prepared.ifc",
                             url=f"{RELEASE_DOWNLOAD}/tuwien_prepared.ifc", sha256=PREPARED_SHA256, bytes=11951507)],
}
AUDIT_MODELS = ROOT / "supplementary" / "real_model_audit" / "models.json"
# direct download URLs for the files whose models.json source is a repository page
DIRECT = {"rwth/FM_ARC_DigitalHub_with_SB_v1.ifc":
          "https://raw.githubusercontent.com/RWTH-E3D/DigitalHub/master/Version_1/FM_ARC_DigitalHub_with_SB_v1.ifc",
          "schependomlaan/IFC Schependomlaan.ifc": "https://raw.githubusercontent.com/jakob-beetz/DataSetSchependomlaan/"
                                                   "master/Design%20model%20IFC/IFC%20Schependomlaan.ifc",
          f"tuwien/{TUWIEN_RAW}": FILES["tuwien"][0]["url"]}


def audit_files():
    files = json.loads(AUDIT_MODELS.read_text(encoding="utf-8"))["files"]
    return [dict(path=k, url=DIRECT.get(k, e["source"]), sha256=e["sha256"], bytes=e["bytes"],
                 unzip_to=e.get("unzip_to")) for k, e in files.items()]


FILES["audit"] = audit_files()
LOCAL_PREPARED = MODELS / "tuwien" / "local" / "tuwien_prepared.ifc"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(entry, src=None):
    """the file at models/<path> with its sha256: kept if already there, else copied from src or downloaded"""
    p = MODELS / entry["path"]
    if not (p.exists() and sha_file(p) == entry["sha256"]):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        if src is not None:
            print(f"copying {src}")
            shutil.copyfile(src, tmp)
        else:
            print(f"downloading {entry['url']}")
            try:
                urllib.request.urlretrieve(entry["url"], tmp)
            except OSError as ex:
                raise SystemExit(f"download failed ({ex}); save the file by hand and pass it with --from FILE, or "
                                 f"save it as {p}")
        got = sha_file(tmp)
        if got != entry["sha256"]:
            tmp.unlink()
            raise SystemExit(f"{src or entry['url']}: sha256 {got} != {entry['sha256']}")
        tmp.replace(p)
    print(f"ok {p} ({entry['bytes']:,} bytes, sha256 {entry['sha256'][:12]})")
    return p


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("which", nargs="?", default="tuwien-prepared", choices=sorted(FILES))
    ap.add_argument("--from", dest="src", help="tuwien-prepared: a local copy of tuwien_prepared.ifc")
    a = ap.parse_args(argv)
    if a.src and a.which != "tuwien-prepared":
        raise SystemExit("--from is for tuwien-prepared")
    for e in FILES[a.which]:
        p = fetch(e, Path(a.src) if a.src else None)
        if e.get("unzip_to"):
            with zipfile.ZipFile(p) as z:
                z.extractall(MODELS / e["unzip_to"])
            print(f"unpacked {p.name} -> {MODELS / e['unzip_to']}")
    if a.which == "tuwien":
        from bimforesight.benchmark.twp import prepare as PP
        PP.prepare(src=MODELS / FILES["tuwien"][0]["path"], dst=LOCAL_PREPARED,
                   record=LOCAL_PREPARED.with_name("preparation_record.json"))
        got = sha_file(LOCAL_PREPARED)
        print(f"prepared locally: {LOCAL_PREPARED} (sha256 {got[:12]}; the TWP bank binds {PREPARED_SHA256[:12]}, the "
              f"Release copy: python scripts/download_models.py tuwien-prepared)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
