"""Reading and preparation of the REPID votes.

The raw export contains one row per judgment with the image shown on the left and on
the right, the answer (LEFT, RIGHT or BOTH, the tie), the judge identifier and the
assignment identifier. Several files overlap (some are exact copies or concatenations
of others), so votes are de-duplicated by (assignment, left image, right image).
File paths in batch 4 are full URLs with trailing spaces and are normalised.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

_PATH = re.compile(r"([^/]+)/([^/]+)$")     # ".../<version>/<scene file>" (after stripping)
_COLUMNS = {"INPUT:image_left": "left", "INPUT:image_right": "right", "OUTPUT:result": "answer",
            "ASSIGNMENT:assignment_id": "assignment", "ASSIGNMENT:worker_id": "judge"}
ANSWER_CODE = {"LEFT": 0, "RIGHT": 1, "BOTH": 2}   # 2 = tie
FEATURE_COLUMNS = ["lightness", "std", "saturation", "chroma_u", "chroma_v"]


def _vote_files():
    """Raw result files (those that contain an answer column)."""
    files = sorted(C.MARKUP_DIR.glob("*.tsv")) + sorted((C.MARKUP_DIR / "low_accuracy").glob("*.tsv"))
    for f in files:
        with open(f, encoding="utf-8") as fh:
            if "OUTPUT:result" in fh.readline():
                yield f


def read_votes(use_cache: bool = True) -> pd.DataFrame:
    """All de-duplicated votes with version, scene and group.

    Returns a DataFrame with columns: left_version, right_version, scene, answer,
    judge, group. Control pairs (same image on both sides) are kept here.
    """
    C.CACHE_DIR.mkdir(exist_ok=True)
    cache = C.CACHE_DIR / "votes.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)
    parts = []
    for f in _vote_files():
        rel = f.relative_to(C.MARKUP_DIR).as_posix()
        d = pd.read_csv(f, sep="\t", usecols=lambda c: c in _COLUMNS, dtype=str).rename(columns=_COLUMNS)
        d = d.dropna(subset=["left", "right", "answer"])
        L = d["left"].str.strip().str.extract(_PATH)
        R = d["right"].str.strip().str.extract(_PATH)
        if (L[1].values != R[1].values).any():
            raise ValueError(f"pair across different scenes in {rel}")
        parts.append(pd.DataFrame({
            "left_version": L[0].values, "right_version": R[0].values, "scene": L[1].values,
            "answer": d["answer"].str.strip().values, "assignment": d["assignment"].str.strip().values,
            "judge": d["judge"].str.strip().values,
            "group": C.GROUP_LOW_ACCURACY if rel.startswith(C.LOW_ACCURACY_PREFIXES) else C.GROUP_MAIN,
        }))
        del d, L, R
    v = pd.concat(parts, ignore_index=True)
    v = v.drop_duplicates(["assignment", "left_version", "right_version", "scene"]).drop(columns="assignment")
    v = v[v["answer"].isin(ANSWER_CODE)]
    for c in v.columns:
        v[c] = v[c].astype("category")
    v.to_pickle(cache)
    return v


def read_features() -> pd.DataFrame:
    """Image features per (scene, version); constant per image in the source file."""
    p = pd.read_csv(C.FEATURES_FILE, usecols=["name", "left", "right"]
                    + [f"{c}_left" for c in FEATURE_COLUMNS] + [f"{c}_right" for c in FEATURE_COLUMNS])
    out = []
    for side in ("left", "right"):
        s = p[["name", side] + [f"{c}_{side}" for c in FEATURE_COLUMNS]].copy()
        s.columns = ["scene", "version"] + FEATURE_COLUMNS
        out.append(s)
    return pd.concat(out).drop_duplicates(["scene", "version"]).reset_index(drop=True)


def build(group: str, n_scenes: int | None = None, seed: int = C.SEED, min_votes: int = 0) -> dict:
    """Arrays for one group of judges.

    Parameters
    ----------
    group : "main" or "low_accuracy".
    n_scenes : None for all complete scenes, or the size of a random subsample of scenes.
    min_votes : keep only judges with at least this many votes on real pairs of the
        selected scenes. For quick test runs on scene subsamples, where most judges
        would otherwise have very few votes; not used in the final analysis.

    Returns
    -------
    dict with
        items      DataFrame (scene, version, features), one row per item; item index
                   = 6 * scene position + version position;
        judge, left, right, y   one entry per judgment on a real pair (y: 0 left,
                   1 right, 2 tie); judge is re-indexed from 0;
        pairs, pair_of_vote     observed (left, right) pairs and the pair of each vote;
        controls   counts of left, right and tie answers on control pairs.
    """
    v = read_votes()
    v = v[v["group"] == group]
    feat = read_features()
    complete = feat.groupby("scene")["version"].apply(lambda s: set(s) == set(C.VERSIONS))
    complete = set(complete[complete].index)
    # pandas (hash-based) operations: numpy set operations on object arrays are slow
    lv, rv, sc = (v[c].astype(str) for c in ("left_version", "right_version", "scene"))
    keep = sc.isin(complete) & lv.isin(C.VERSIONS) & rv.isin(C.VERSIONS)
    scenes = sorted(set(sc[keep]))
    if n_scenes is not None:
        rng = np.random.default_rng(seed)
        scenes = sorted(rng.choice(scenes, size=min(n_scenes, len(scenes)), replace=False))
        keep &= sc.isin(set(scenes))
    lv, rv, sc = lv[keep], rv[keep], sc[keep]
    answer = v["answer"].astype(str)[keep]
    judge = v["judge"].astype(str)[keep].values

    scene_pos = pd.Series(np.arange(len(scenes)), index=scenes)
    version_pos = pd.Series(np.arange(len(C.VERSIONS)), index=C.VERSIONS)
    items = pd.DataFrame([(s, x) for s in scenes for x in C.VERSIONS], columns=["scene", "version"])
    items = items.merge(feat, on=["scene", "version"], how="left")
    base = 6 * sc.map(scene_pos).values.astype(np.int64)
    left = base + lv.map(version_pos).values.astype(np.int64)
    right = base + rv.map(version_pos).values.astype(np.int64)
    y = answer.map(ANSWER_CODE).values.astype(np.int8)

    control = left == right
    ctrl = np.bincount(y[control], minlength=3)
    real = ~control
    if min_votes > 0:
        counts = pd.Series(judge[real]).value_counts()
        real &= pd.Series(judge).map(counts).fillna(0).values >= min_votes
    judge_idx, judges = pd.factorize(judge[real], sort=True)
    left, right, y = left[real], right[real], y[real]
    pairs, pair_of_vote = np.unique(np.stack([left, right], 1), axis=0, return_inverse=True)
    return {
        "group": group, "items": items, "n_items": len(items), "scenes": scenes,
        "judge": judge_idx.astype(np.int64), "judge_ids": judges, "n_judges": len(judges),
        "left": left, "right": right, "y": y,
        "pairs": pairs, "pair_of_vote": pair_of_vote.ravel().astype(np.int64),
        "controls": {"left": int(ctrl[0]), "right": int(ctrl[1]), "tie": int(ctrl[2])},
    }


def log_gamma(dataset: dict, mode: str = C.GAMMA_MODE):
    """Fixed log order effect, or None when gamma is estimated with the model.

    "controls": log(P(left)/P(right)) on control pairs, where strengths are equal.
    "one": no order effect.
    """
    if mode == "one":
        return 0.0
    if mode == "controls":
        c = dataset["controls"]
        return float(np.log(c["left"] / c["right"]))
    if mode == "estimate":
        return None
    raise ValueError(mode)
