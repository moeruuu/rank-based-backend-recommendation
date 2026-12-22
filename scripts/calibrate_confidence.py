"""Historical reliability of the recommender's confidence levels.

Each circuit is ranked among the four real backends by a forest trained WITHOUT its fold
(all 28 devices, the other circuit folds). Tree vote, agreement with Model A (gates + readout)
and margin give
the same level as ``Recommender.level`` (no out-of-range warnings can trigger inside the
benchmark). Writes ``data/benchmark/recommender_confidence.csv``: top-1 hit rate per level.
Thresholds are set in advance, not fitted to this table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_model_c import circuit_metrics, load
from src.benchmark.features import FEATURE_COLUMNS
from src.models.model_c import RandomForestRanker, from_target
from src.recommender.core import Recommender


def main(root="data/benchmark", seeds=3):
    root = Path(root)
    table, ground_truth, fold_of, real_devices = load(root)
    features = list(FEATURE_COLUMNS)
    folds = table.circuit_id.map(fold_of).to_numpy()
    is_real = table.backend_name.isin(real_devices).to_numpy()
    rows = []
    for seed in range(seeds):
        for fold in np.unique(folds):
            train = table[folds != fold]
            test = table[(folds == fold) & is_real].reset_index(drop=True)
            model = RandomForestRanker(seed).fit(train[features].to_numpy(float),
                                                 train.circuit_id.to_numpy(), train.mean_fidelity.to_numpy(float))
            for cid, g in test.groupby("circuit_id"):
                matrix = g[features].to_numpy(float)
                y = model.predict_y(matrix)
                votes = model.tree_predictions(matrix)
                best = int(np.argmin(y))
                vote = float((votes.argmin(axis=1) == best).mean())
                fid = np.sort(from_target(y))[::-1]
                agree = bool(np.argmax(g.log_success_with_readout.to_numpy()) == best)
                level = Recommender.level(vote, agree, float(fid[0] - fid[1]), [])
                m = circuit_metrics(ground_truth, g, -y).iloc[0]
                rows.append({"seed": seed, "circuit_id": cid, "level": level, "vote": vote,
                             "agree": agree, "top1_tie_tolerant": float(m.top1_accuracy_tie_tolerant)})
    df = pd.DataFrame(rows)
    out = (df.groupby("level").agg(n=("circuit_id", "size"), top1_tie_tolerant=("top1_tie_tolerant", "mean"),
                                   mean_vote=("vote", "mean")).reset_index())
    out["n"] = (out["n"] / seeds).round().astype(int)   # circuits per level, averaged over seeds
    out.to_csv(root / "recommender_confidence.csv", index=False)
    df.to_csv(root / "recommender_confidence_oof.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
