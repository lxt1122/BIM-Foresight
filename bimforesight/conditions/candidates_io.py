"""Candidate lists of the I1 / I2 arms: loading, per-item lookup and the candidate columns of scores.csv.

A list file holds, per item episode id, the candidate check ids, the rendered prompt suffix and the sha256 of the
prompt and pre-edit model it was built from. The files in data/candidate_lists/ are the exact suffixes the agents
received; scripts/build_benchmark.py lists regenerates them from the rule maps and the bank.
"""
from __future__ import annotations

from pathlib import Path

from bimforesight import common as T
from bimforesight.agent import prompts as PQ
from bimforesight.scoring import score as S
from bimforesight.scoring.attribution import acquisition_sets

LIST_DIR = T.DATA / "candidate_lists"
_FILES = {}


def list_path(name):
    """a list file name (as an arm or trace binds it, any folder) -> its path in data/candidate_lists/"""
    return LIST_DIR / Path(name).name


def load_list(name):
    p = list_path(name)
    if p not in _FILES:
        _FILES[p] = T.load(p)
    return _FILES[p]


def entry(name, item_episode_id):
    d = load_list(name)["items"].get(item_episode_id)
    if d is None:
        raise KeyError(f"{Path(name).name} has no entry for {item_episode_id}")
    return d


def valid_predictions(rec, tr, families=None):
    """the valid predictions of the scored final answer, as the scorer counts them"""
    text = PQ.scoring_view(tr, families)[0].get("final_text")
    return S.scored_entries(rec, text, families)[0]


def candidate_columns(rec, tr, row, families=None):
    """I1 / I2 (traces with item_suffix): the candidate list the episode was given against the truth:
    n_truth_in_candidates, n_missed_in_candidates (offered and still missed; under ITT an unscoreable attempt misses
    every offered truth flip), listed answers outside the list (0 when unscoreable), and n_candidates_fetched
    (candidates whose subject a delivered get_elements returned). {} for every other arm."""
    if not tr.get("item_suffix"):
        return {}
    d = entry(tr["item_suffix"]["file"], tr["item_episode_id"])
    if T.sha(d["suffix"]) != tr["item_suffix"]["suffix_sha256"]:
        raise SystemExit(f"{tr['episode_id']}: its candidate list differs from the one the episode was given")
    cand, truth = set(d["candidates"]), set(rec["status_changes_alias"])
    missed = set((row.get("missed_ids") or "").split()) if row.get("scoreable") else truth
    pred = valid_predictions(rec, tr, families) if row.get("scoreable") else set()
    fetched = acquisition_sets(tr)[0]
    return dict(n_candidates=len(cand), n_truth_in_candidates=len(truth & cand),
                n_missed_in_candidates=len(missed & cand), n_pred_outside_candidates=len(pred - cand),
                n_candidates_fetched=sum(c.split(":", 1)[1] in fetched for c in cand))
