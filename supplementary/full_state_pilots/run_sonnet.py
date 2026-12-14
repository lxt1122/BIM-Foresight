"""Send the full-state pilot prompts to claude-sonnet-5-5 (model calls; not needed to reproduce the summaries).

  python supplementary/full_state_pilots/run_sonnet.py PILOT --out DIR [--only CALL_ID ...] [--execute]

PILOT is three_room, scale, decoy or multilayer. Every planned call (data/<PILOT>_calls.json, in plan order) is sent
with the pilot's system prompt through pilotkit.runner (the `claude` client in print mode, effort high, no tools);
one record per call is written to DIR/<call_id>.json and a call that already has a record is skipped. Without
--execute the planned calls are listed and nothing is sent. The multilayer pilot ran only its 24 GEO calls (pass
their ids with --only), and the three-room pilot's 4 step1_calibration calls ran at the client's default effort.
To score new records, put their `response` and `attempts` into a copy of data/<PILOT>_calls.json.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilotkit import DATA  # noqa: E402
from pilotkit import runner as R  # noqa: E402
from pilotkit import scoring as S  # noqa: E402

PILOTS = ("three_room", "scale", "decoy", "multilayer")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pilot", choices=PILOTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    d = S.load(DATA / f"{a.pilot}_calls.json")
    calls = sorted(d["calls"], key=lambda c: c["seq"])
    if a.only:
        calls = [c for c in calls if c["call_id"] in set(a.only)]
    bad = [c["call_id"] for c in calls if hashlib.sha256(c["prompt"].encode("utf-8")).hexdigest() != c["prompt_sha256"]]
    if bad:
        raise SystemExit(f"prompt sha256 mismatch: {bad}")
    if not a.execute:
        for c in calls:
            print(c["seq"], c["call_id"], c["cond"], f"{len(c['prompt'])} chars")
        print(f"{len(calls)} calls; command:", " ".join(R.build_cmd("claude", "<SYSTEM_PROMPT>")))
        return 0
    return R.run_batch(calls, d["system_prompt"], Path(a.out))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
