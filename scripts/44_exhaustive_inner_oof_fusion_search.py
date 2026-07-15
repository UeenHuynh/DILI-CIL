"""Search every multi-view mean/rank fusion using fixed-train inner-OOF scores.

This script does not retrain base models.  It enumerates all subsets of the
base predictions saved by script 42 (12 views by default: 8,166 mean/rank rules
for subsets of size >=2).  To avoid choosing by the fixed test set, it splits
the fixed 80% training rows into a fusion-selection half and a meta-validation
half.  All rules are ranked on selection rows; only the top candidates are
compared on meta-validation rows; one resulting rule is scored on the 20% test.

The fixed test was already used in prior exploratory work, so the final test
number remains exploratory and must not be treated as an independent benchmark.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", default="manuscript/experiments/fixed80_dae_molformer_fusion")
    parser.add_argument("--output-dir", default="manuscript/experiments/exhaustive_inner_oof_fusion_search")
    parser.add_argument("--selection-fraction", type=float, default=0.5)
    parser.add_argument("--top-candidates", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260714)
    return parser.parse_args()


def score_rule(matrix: np.ndarray, indexes: tuple[int, ...], method: str) -> np.ndarray:
    subset = matrix[:, indexes]
    if method == "mean":
        return subset.mean(axis=1)
    if method == "rank_mean":
        return subset.mean(axis=1)  # supplied matrix is column-wise rank transformed
    raise ValueError(f"Unknown fusion method: {method}")


def rule_name(base_names: list[str], indexes: tuple[int, ...], method: str) -> str:
    return f"{method}:" + "+".join(base_names[index] for index in indexes)


def main() -> None:
    args = parse_args()
    if not 0 < args.selection_fraction < 1 or args.top_candidates < 1:
        raise ValueError("--selection-fraction must be in (0, 1); --top-candidates must be positive")
    experiment_dir = project_path(args.experiment_dir)
    summary = json.loads((experiment_dir / "summary.json").read_text(encoding="utf-8"))
    base_names: list[str] = summary["base_models"]
    oof = pd.read_csv(experiment_dir / "inner_oof_predictions.csv")
    test = pd.read_csv(experiment_dir / "test_predictions.csv")
    required_oof = [f"oof_{name}" for name in base_names]
    required_test = [f"test_{name}" for name in base_names]
    missing = [name for name in required_oof if name not in oof] + [name for name in required_test if name not in test]
    if missing:
        raise ValueError(f"Missing base prediction columns: {missing}")
    labels = oof["label"].to_numpy(dtype=int)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.selection_fraction, random_state=args.seed)
    meta_relative, selection_relative = next(splitter.split(np.zeros(len(labels)), labels))
    # `selection_relative` selects rules; `meta_relative` remains unseen until rule selection is complete.
    raw_oof = oof[required_oof].to_numpy(dtype=float)
    raw_test = test[required_test].to_numpy(dtype=float)
    rank_oof = np.column_stack([rankdata(raw_oof[:, column], method="average") for column in range(raw_oof.shape[1])])
    rank_test = np.column_stack([rankdata(raw_test[:, column], method="average") for column in range(raw_test.shape[1])])
    candidates: list[dict[str, object]] = []
    for size in range(2, len(base_names) + 1):
        for indexes in itertools.combinations(range(len(base_names)), size):
            for method, matrix in (("mean", raw_oof), ("rank_mean", rank_oof)):
                candidates.append({
                    "method": method, "indexes": indexes, "n_views": size,
                    "models": "+".join(base_names[item] for item in indexes),
                    "selection_auc": float(roc_auc_score(labels[selection_relative], score_rule(matrix[selection_relative], indexes, method))),
                })
    candidates.sort(key=lambda item: float(item["selection_auc"]), reverse=True)
    top = candidates[:min(args.top_candidates, len(candidates))]
    for item in top:
        matrix = raw_oof if item["method"] == "mean" else rank_oof
        item["meta_validation_auc"] = float(roc_auc_score(labels[meta_relative], score_rule(matrix[meta_relative], item["indexes"], str(item["method"]))))
    selected = max(top, key=lambda item: (float(item["meta_validation_auc"]), float(item["selection_auc"])))
    test_matrix = raw_test if selected["method"] == "mean" else rank_test
    test_auc = float(roc_auc_score(test["label"].to_numpy(dtype=int), score_rule(test_matrix, selected["indexes"], str(selected["method"]))))
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates).drop(columns="indexes").to_csv(output_dir / "all_candidates_selection.csv", index=False)
    pd.DataFrame(top).drop(columns="indexes").to_csv(output_dir / "top_candidates_meta_validation.csv", index=False)
    report = {
        "n_base_models": len(base_names), "n_candidates": len(candidates), "base_models": base_names,
        "selection_rows": int(len(selection_relative)), "meta_validation_rows": int(len(meta_relative)),
        "selection_fraction": args.selection_fraction, "top_candidates_evaluated_on_meta_validation": len(top),
        "selected_rule": {key: value for key, value in selected.items() if key != "indexes"},
        "fixed_test_auc": test_auc, "parameters": vars(args),
        "protocol": "All fusion rules ranked on a stratified selection half of fixed train. Only top candidates evaluated on the disjoint meta-validation half; one selected rule scored on fixed test.",
        "warning": "Fixed test was used in earlier exploratory experiments and is not an independent final benchmark.",
    }
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
