"""paper/make_all.py: what it reads and what it removes in its output folder. Every run here uses a temporary output
folder (--out); the repository's paper/out/ is never touched.

1. Stale TWP summaries are planted in the output folder (a Table A3 count changed to 10/28; the shipped one is 9/28),
   next to files the build does not write. make_all runs as without the prepared TU Wien IFC and without traces: the
   TWP stages are skipped, so Table A3 comes from the shipped summaries, --check compares only what this run
   regenerated, and the unrelated files are left in place. CPU only, about 2 min.
2. An output folder that is a junction or symbolic link is refused before anything is removed; the files of its
   target survive (skipped only when this machine can create neither).
3. An output folder that is, or resolves into, a shipped input folder (results/summary, the repository root, the
   traces folder, or a folder reached through a junction outside the repository) is refused, and the shipped files are
   byte-unchanged; an output folder whose output name is a link is refused with nothing written."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))

import make_all as M  # noqa: E402

SHIPPED = ROOT / "results" / "summary"
REAL_OUT = ROOT / "paper" / "out"


def snapshot(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).glob("*")) if p.is_file()} \
        if Path(d).is_dir() else None


def make_link(link, target):
    """a junction (Windows) or a symbolic link at `link` -> True, False when neither can be made"""
    if os.name == "nt":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if r.returncode == 0:
            return True
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        return False


class OutputFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.real = snapshot(REAL_OUT)
        self.shipped = snapshot(SHIPPED)
        self.saved = (M.OUT, M.prepared_ifc_ok, M.is_link)
        self.links = []

    def tearDown(self):
        M.OUT, M.prepared_ifc_ok, M.is_link = self.saved
        for p in reversed(self.links + list(self.tmp.glob("*"))):    # links are removed as links, targets are kept
            if M.is_link(p):
                os.rmdir(p) if os.name == "nt" else p.unlink()
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.assertEqual(snapshot(REAL_OUT), self.real, "the repository's paper/out/ changed")
        self.assertEqual(snapshot(SHIPPED), self.shipped, "results/summary/ changed")

    def refused(self, argv, why):
        with self.assertRaises(SystemExit) as cm:
            M.main(argv)
        self.assertIn(why, str(cm.exception))

    def test_valid_output_folders_are_allowed(self):
        """no wrong refusal: paper/out as given and resolved (mapped or substituted drives resolve elsewhere), a
        relative path, a folder that does not exist yet, a folder outside the repository; nothing is created"""
        given = Path(os.path.abspath(M.__file__)).parents[1]          # the repository root as the path names it
        cwd, traces = os.getcwd(), Path(tempfile.mkdtemp())             # a traces folder apart from them all
        try:
            os.chdir(given)
            cases = [given / "paper" / "out", M.ROOT / "paper" / "out", Path("paper/out"),
                     self.tmp / "not" / "yet", self.tmp]
            for out in cases:
                with self.subTest(out=str(out)):
                    self.assertIsNone(M.out_problem(out, traces))
        finally:
            os.chdir(cwd)
            shutil.rmtree(traces, ignore_errors=True)
        self.assertFalse((self.tmp / "not").exists())

    def test_input_folders_are_refused(self):
        traces = self.tmp / "traces"
        traces.mkdir()
        for argv in (["--out", str(SHIPPED)], ["--out", str(ROOT / "results")], ["--out", str(ROOT / "data" / "x")],
                     ["--out", str(ROOT)], ["--out", str(ROOT.parent)],
                     ["--out", str(traces), "--traces", str(traces)], ["--out", str(self.tmp), "--traces", str(traces)]):
            with self.subTest(argv=argv):
                self.refused(argv, "refused")
        r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "paper" / "make_all.py"), "--out",
                            "results/summary", "--check"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("input folder", r.stdout + r.stderr)

    def test_junction_outside_the_repository_into_results(self):
        link = self.tmp / "outside_link"
        if not make_link(link, ROOT / "results"):
            self.skipTest("neither a junction nor a symbolic link can be created here")
        self.links.append(link)
        self.refused(["--out", str(link / "summary"), "--check"], "input folder")

    def test_linked_output_name_is_refused(self):
        out, target = self.tmp / "out", self.tmp / "elsewhere"
        out.mkdir()
        target.mkdir()
        (target / "kept.txt").write_text("keep me", encoding="utf-8")
        link = out / "compare_qwen.json"
        if make_link(link, target):
            self.links.append(link)
        else:                                               # the OS cannot make one: the link check is stubbed
            (out / "compare_qwen.json").write_text("{}", encoding="utf-8")
            real = M.is_link
            M.is_link = lambda p: Path(p).name == "compare_qwen.json" or real(p)
        before = snapshot(out), snapshot(target)
        self.refused(["--out", str(out), "--check"], "links or junctions")
        self.assertEqual((snapshot(out), snapshot(target)), before)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["compare_qwen.json"])

    def test_stale_summaries_are_not_read(self):
        out = self.tmp / "out"
        out.mkdir()
        stale = json.loads((SHIPPED / "compare_twp_qwen.json").read_text(encoding="utf-8"))
        a0 = stale["arms"]["A0"]["miss_damaging_all"]
        self.assertEqual((a0["misses"], a0["n_episodes"]), (9, 28))
        a0.update(misses=10, rate=10 / 28)
        (out / "compare_twp_qwen.json").write_text(json.dumps(stale), encoding="utf-8")
        (out / "twp_i2_accuracy.json").write_text("{}", encoding="utf-8")
        (out / "notes.txt").write_text("kept", encoding="utf-8")
        (out / "my_summary.json").write_text("{}", encoding="utf-8")
        M.prepared_ifc_ok = lambda: False                   # as in a clone without the prepared TU Wien IFC
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = M.main(["--check", "--out", str(out)])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertFalse((out / "compare_twp_qwen.json").exists())
        self.assertFalse((out / "twp_i2_accuracy.json").exists())
        self.assertEqual((out / "notes.txt").read_text(encoding="utf-8"), "kept")
        self.assertEqual((out / "my_summary.json").read_text(encoding="utf-8"), "{}")
        tab = (out / "tableA3_twp.tex").read_text(encoding="utf-8")
        self.assertIn(r"\textbf{9/28 (0.321)}", tab)
        self.assertNotIn("10/28", tab)
        bad, names, shipped = M.check_summaries()
        self.assertEqual(bad, [])
        self.assertNotIn("compare_twp_qwen.json", names)
        self.assertIn("compare_twp_qwen.json", shipped)
        self.assertIn("twp_i2_accuracy.json", shipped)
        self.assertEqual(sorted(set(p.name for p in out.glob("*")) - set(M.ARTIFACTS)), ["my_summary.json", "notes.txt"])

    def test_linked_output_folder_is_refused(self):
        target = self.tmp / "target"
        target.mkdir()
        for n in ("compare_qwen.json", "unrelated.txt"):
            (target / n).write_text("keep me", encoding="utf-8")
        link = self.tmp / "linked_out"
        if not make_link(link, target):
            self.skipTest("neither a junction nor a symbolic link can be created here")
        self.assertTrue(M.is_link(link))
        for argv in (["--out", str(link)], ["--out", str(link), "--check"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as cm:
                    M.main(argv)
                self.assertIn("symbolic link or junction", str(cm.exception))
        r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "paper" / "make_all.py"), "--out", str(link)],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("symbolic link or junction", r.stdout + r.stderr)
        self.assertEqual({p.name: p.read_text(encoding="utf-8") for p in target.glob("*")},
                         {"compare_qwen.json": "keep me", "unrelated.txt": "keep me"})


if __name__ == "__main__":
    unittest.main()
