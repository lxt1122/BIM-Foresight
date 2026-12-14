"""scripts/slurm/run_shard.sh with an inert serving environment: its `python3` and `vllm` only leave marker files.

The script must refuse a missing, relative or non-executable ANALYSIS_PY before anything runs, call every analysis
step (check-weights, serve-args) with ANALYSIS_PY and never with the serving environment's python, and hand the
serving environment's PATH to vLLM only. Needs bash (skipped without it); no GPU, no server, no model."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "slurm" / "run_shard.sh"
CFG = ROOT / "scripts" / "slurm" / "vllm_config.json"


def find_bash():
    b = os.environ.get("BIMFORESIGHT_BASH") or shutil.which("bash")
    if not b or "system32" in b.lower():                       # the Windows WSL launcher is not a bash for this test
        git = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
        b = str(git) if git.is_file() else None
    return b


BASH = find_bash()
FAKE = """#!/bin/bash
echo "$0 $*" >> "{marker}"
echo "PATH=$PATH" >> "{marker}"
exit 0
"""


@unittest.skipIf(BASH is None, "no bash")
class RunShard(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        venv = self.tmp / "serving_env" / "bin"
        venv.mkdir(parents=True)
        self.markers = {name: self.tmp / f"{name}.called" for name in ("python3", "python", "vllm")}
        for name, m in self.markers.items():
            (venv / name).write_text(FAKE.format(marker=m.as_posix()), encoding="utf-8", newline="\n")
            (venv / name).chmod(0o755)
        (self.tmp / "shards").mkdir()
        (self.tmp / "shards" / "shard_000.json").write_text("{}", encoding="utf-8")
        self.weights = self.tmp / "weights" / "Qwen3.8-27B-FP8"
        cfg = json.loads(CFG.read_text(encoding="utf-8"))
        cfg["models"]["Qwen3.8-27B-FP8"]["path"] = self.weights.as_posix()
        self.cfg = self.tmp / "config.json"
        self.cfg.write_text(json.dumps(cfg), encoding="utf-8")
        self.env = dict(os.environ, CODE=ROOT.as_posix(), VLLM_VENV=(self.tmp / "serving_env").as_posix(),
                        SLURM_ARRAY_TASK_ID="0", SLURM_JOB_ID="4242", LOG_DIR=self.tmp.as_posix(),
                        ANALYSIS_PY=Path(sys.executable).as_posix(), PYTHONIOENCODING="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, **env):
        e = {k: v for k, v in dict(self.env, **env).items() if v is not None}
        r = subprocess.run([BASH, SCRIPT.as_posix(), (self.tmp / "shards").as_posix(), "Qwen3.8-27B-FP8",
                            self.cfg.as_posix()], env=e, capture_output=True, text=True, encoding="utf-8",
                           timeout=300)
        return r.returncode, r.stdout + r.stderr

    def called(self, name):
        m = self.markers[name]
        return m.read_text(encoding="utf-8") if m.exists() else ""

    def test_analysis_py_required(self):
        for value, why in ((None, "set ANALYSIS_PY"), ("python3", "set ANALYSIS_PY"),
                           ((self.tmp / "no_such_python").as_posix(), "not an executable file")):
            with self.subTest(ANALYSIS_PY=value):
                rc, out = self.run_script(ANALYSIS_PY=value)
                self.assertEqual(rc, 2, out)
                self.assertIn(why, out)
                self.assertEqual([self.called(n) for n in self.markers], ["", "", ""])

    def test_weights_check_uses_analysis_py(self):
        rc, out = self.run_script()                              # no weights: check-weights refuses before vLLM
        self.assertEqual(rc, 2, out)
        self.assertIn("weights for Qwen3.8-27B-FP8 missing", out)
        self.assertEqual([self.called(n) for n in self.markers], ["", "", ""])

    def test_only_vllm_sees_the_serving_env(self):
        self.weights.mkdir(parents=True)
        for f in ("config.json", "model.safetensors"):
            (self.weights / f).write_text("{}", encoding="utf-8")
        rev = json.loads(CFG.read_text(encoding="utf-8"))["models"]["Qwen3.8-27B-FP8"]["revision"]
        (self.weights / "REVISION").write_text(rev + "\n", encoding="utf-8")
        rc, out = self.run_script()                              # the fake vLLM exits at once: startup fails
        self.assertEqual(rc, 4, out)
        self.assertIn("STARTUP FAILED", out)
        self.assertEqual(self.called("python3") + self.called("python"), "")
        v = self.called("vllm")
        self.assertIn(" serve " + self.weights.as_posix(), v)       # arguments from serve-args (ANALYSIS_PY)
        self.assertIn("--served-model-name Qwen3.8-27B-FP8", v)
        self.assertIn("serving_env/bin", v.split("PATH=", 1)[1])


if __name__ == "__main__":
    unittest.main()
