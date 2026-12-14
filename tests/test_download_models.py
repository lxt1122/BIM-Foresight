"""scripts/download_models.py offline: the Release URLs, and the --from path with its sha256 check. No download runs
(any attempt fails the test); files go to a temporary models folder."""
import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import download_models as D  # noqa: E402

RELEASE = "https://github.com/lxt1122/BIM-Foresight/releases/latest/download"


def no_network(*a, **k):
    raise AssertionError("download_models tried to download")


class DownloadModels(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.patches = [mock.patch.object(D, "MODELS", self.tmp / "models"),
                        mock.patch.object(D.urllib.request, "urlretrieve", no_network)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_release_urls(self):
        (e,) = D.FILES["tuwien-prepared"]
        self.assertEqual(e["url"], f"{RELEASE}/tuwien_prepared.ifc")
        self.assertEqual(e["sha256"], "ac3ba702ced52f789c1aa4115e91a82c8a0dd27af774cdc68810c68c477bb1d4")
        self.assertEqual(e["path"], "tuwien/prepared/tuwien_prepared.ifc")

    def test_from_file_with_a_wrong_sha256_is_refused(self):
        bad = self.tmp / "not_the_model.ifc"
        bad.write_bytes(b"ISO-10303-21;\n")
        with self.assertRaises(SystemExit) as cm:
            D.main(["tuwien-prepared", "--from", str(bad)])
        self.assertIn("sha256", str(cm.exception))
        self.assertFalse((self.tmp / "models" / "tuwien" / "prepared" / "tuwien_prepared.ifc").exists())
        self.assertEqual(list((self.tmp / "models" / "tuwien" / "prepared").glob("*")), [])

    def test_from_file_with_the_pinned_sha256_is_placed(self):
        good = self.tmp / "copy.ifc"
        good.write_bytes(b"ISO-10303-21;\nEND-ISO-10303-21;\n")
        entry = dict(D.FILES["tuwien-prepared"][0], sha256=hashlib.sha256(good.read_bytes()).hexdigest())
        with mock.patch.dict(D.FILES, {"tuwien-prepared": [entry]}):
            self.assertEqual(D.main(["tuwien-prepared", "--from", str(good)]), 0)
            self.assertEqual(D.main(["tuwien-prepared"]), 0)          # already there with its sha256: no download
        placed = self.tmp / "models" / "tuwien" / "prepared" / "tuwien_prepared.ifc"
        self.assertEqual(placed.read_bytes(), good.read_bytes())

    def test_from_is_only_for_the_prepared_model(self):
        with self.assertRaises(SystemExit):
            D.main(["audit", "--from", str(self.tmp / "x")])


if __name__ == "__main__":
    unittest.main()
