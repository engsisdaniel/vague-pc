"""Descriptive summary of the REPID votes, by group of judges.

Reports the counts used to describe the data in the paper: votes, judges, scenes,
answers on control pairs (identical images) and on real pairs, orientation of pairs,
votes per pair and per judge, and the concentration of activity. Writes
results/data_summary.json.

Usage
-----
    python scripts/inspect_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import config as C, data  # noqa: E402


def describe(v: pd.DataFrame) -> dict:
    lv, rv = v["left_version"].astype(str), v["right_version"].astype(str)
    control = (lv == rv).values
    real = v[~control]
    lo = np.minimum(lv[~control].values, rv[~control].values)
    hi = np.maximum(lv[~control].values, rv[~control].values)
    pair = real["scene"].astype(str).values + "|" + lo + "|" + hi
    left_first = (lv[~control].values == lo)
    orient = pd.DataFrame({"pair": pair, "left_first": left_first}).groupby("pair")["left_first"]
    both_orientations = int(((orient.mean() > 0) & (orient.mean() < 1)).sum())
    per_pair = orient.size()
    per_judge = v.groupby("judge", observed=True).size().sort_values(ascending=False)
    top = per_judge.head(int(0.2 * len(per_judge))).sum() / per_judge.sum()
    versions = sorted(set(lv) | set(rv))
    return {
        "votes": int(len(v)), "judges": int(v["judge"].nunique()), "scenes": int(v["scene"].nunique()),
        "versions": versions,
        "control_votes": int(control.sum()),
        "control_answers": v[control]["answer"].astype(str).value_counts().to_dict(),
        "real_votes": int(len(real)),
        "real_answer_shares": real["answer"].astype(str).value_counts(normalize=True).round(4).to_dict(),
        "unordered_pairs": int(len(per_pair)), "pairs_seen_in_both_orientations": both_orientations,
        "votes_per_pair_quantiles": per_pair.quantile([0, .1, .5, .9, 1]).to_dict(),
        "votes_per_judge_quantiles": per_judge.quantile([.1, .25, .5, .75, .9, .99, 1]).to_dict(),
        "share_of_votes_from_top_20pct_judges": float(top),
    }


def main():
    v = data.read_votes()
    out = {g: describe(v[v["group"] == g]) for g in (C.GROUP_MAIN, C.GROUP_LOW_ACCURACY)}
    feat = data.read_features()
    complete = feat.groupby("scene")["version"].apply(lambda s: set(s) == set(C.VERSIONS))
    out["scenes_with_features_for_all_six_versions"] = int(complete.sum())
    C.RESULTS_DIR.mkdir(exist_ok=True)
    with open(C.RESULTS_DIR / "data_summary.json", "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
