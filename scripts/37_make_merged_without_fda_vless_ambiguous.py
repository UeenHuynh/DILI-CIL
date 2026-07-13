"""Create a broad merged-DILI variant excluding FDA vLess and Ambiguous matches.

This retains every compound with vMost/vNo FDA status *and* every compound
without an exact DILIRank match. It removes only exact canonical-SMILES matches
whose FDA DILIRank status is vLess-DILI-concern or Ambiguous-DILI-concern.
The original 2,080-compound file remains unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {"vLess-DILI-concern", "Ambiguous-DILI-concern"}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--fda-matches", default="reports/fda_crosscheck_matched.csv")
    parser.add_argument("--output", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--manifest", default="data/manifests/merged_without_fda_vless_ambiguous_v1_manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    base = pd.read_csv(project_path(args.data))
    matches = pd.read_csv(project_path(args.fda_matches), usecols=["canon", "dili_concern_norm"])
    if base["canon"].duplicated().any() or matches["canon"].duplicated().any():
        raise ValueError("Canonical SMILES must be unique in both inputs")
    excluded = matches[matches["dili_concern_norm"].isin(EXCLUDE)].copy()
    excluded_canons = set(excluded["canon"])
    result = base.loc[~base["canon"].isin(excluded_canons)].copy().sort_values("mol_id").reset_index(drop=True)
    if result["label"].value_counts().min() < args.folds:
        raise ValueError("Too few samples in a class for requested folds")
    output_path, split_path, manifest_path = map(project_path, [args.output, args.splits, args.manifest])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    fold_values = pd.Series(index=result.index, dtype=int)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (_, test_index) in enumerate(splitter.split(result, result["label"]), start=1):
        fold_values.iloc[test_index] = fold
    pd.DataFrame({"row_index": result.index, "mol_id": result["mol_id"], "label": result["label"], "fold": fold_values.astype(int)}).to_csv(
        split_path, index=False
    )
    source_status_counts = matches["dili_concern_norm"].value_counts().to_dict()
    manifest = {
        "name": "Broad merged DILI excluding exact FDA vLess/Ambiguous matches",
        "endpoint_definition": "Original merged binary label retained. Only compounds exactly matched to FDA DILIRank vLess-DILI-concern or Ambiguous-DILI-concern are removed; vMost, vNo, and unmatched compounds are retained.",
        "input": str(project_path(args.data).relative_to(PROJECT_ROOT)),
        "fda_match_input": str(project_path(args.fda_matches).relative_to(PROJECT_ROOT)),
        "output": str(output_path.relative_to(PROJECT_ROOT)),
        "splits": str(split_path.relative_to(PROJECT_ROOT)),
        "sha256": sha256(output_path),
        "n_input": int(len(base)), "n_retained": int(len(result)), "n_excluded": int(len(base) - len(result)),
        "excluded_status_counts": {str(key): int(value) for key, value in excluded["dili_concern_norm"].value_counts().items()},
        "fda_matched_status_counts_before_filter": {str(key): int(value) for key, value in source_status_counts.items()},
        "label_counts": {str(key): int(value) for key, value in result["label"].value_counts().sort_index().items()},
        "folds": args.folds, "seed": args.seed,
        "warning": "This is a label-filtered variant of the merged endpoint, not the original 2,080-compound benchmark. Report it separately.",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
