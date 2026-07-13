"""Build a separate FDA high-confidence vMost-vs-vNo DILI benchmark.

This intentionally does *not* modify the 2,080-compound merged benchmark.
Only exact canonical-SMILES matches to FDA DILIRank with vMost-DILI-concern
(label 1) or vNo-DILI-concern (label 0) are retained. vLess, Ambiguous, and
unmatched compounds are excluded because their label meaning is outside this
narrow endpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEEP = {"vMost-DILI-concern": 1, "vNo-DILI-concern": 0}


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
    parser.add_argument("--output", default="features/fda_vmost_vs_vno_padel_16092.csv")
    parser.add_argument("--splits", default="data/splits/fda_vmost_vno_random_cv5_seed42.csv")
    parser.add_argument("--manifest", default="data/manifests/fda_vmost_vno_v1_manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    base = pd.read_csv(project_path(args.data))
    fda = pd.read_csv(project_path(args.fda_matches), usecols=["canon", "dili_concern_norm", "fda_binary"])
    if base["canon"].duplicated().any() or fda["canon"].duplicated().any():
        raise ValueError("Canonical SMILES must be unique in both inputs")
    fda["fda_label"] = fda["dili_concern_norm"].map(KEEP)
    retained = fda[fda["fda_label"].notna()].copy()
    result = base.merge(
        retained[["canon", "dili_concern_norm", "fda_label"]], on="canon", how="inner", validate="one_to_one"
    )
    result = result.rename(columns={"label": "merged_label_before_fda_endpoint", "fda_label": "label", "dili_concern_norm": "fda_dili_concern"})
    result["label"] = result["label"].astype(int)
    result = result.sort_values("mol_id").reset_index(drop=True)
    label_counts = result["label"].value_counts().sort_index()
    if len(label_counts) != 2 or label_counts.min() < args.folds:
        raise ValueError("Not enough samples in each class for requested CV folds")
    output_path, split_path, manifest_path = map(project_path, [args.output, args.splits, args.manifest])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    folds = pd.Series(index=result.index, dtype=int)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (_, test_index) in enumerate(splitter.split(result, result["label"]), start=1):
        folds.iloc[test_index] = fold
    split_table = pd.DataFrame({"row_index": result.index, "mol_id": result["mol_id"], "label": result["label"], "fold": folds.astype(int)})
    split_table.to_csv(split_path, index=False)
    source_counts = fda["dili_concern_norm"].value_counts(dropna=False).to_dict()
    manifest = {
        "name": "FDA DILIRank vMost-vs-vNo high-confidence DILI endpoint",
        "endpoint_definition": "Positive=vMost-DILI-concern; negative=vNo-DILI-concern; vLess, Ambiguous and no exact FDA match excluded.",
        "data_input": str(project_path(args.data).relative_to(PROJECT_ROOT)),
        "fda_match_input": str(project_path(args.fda_matches).relative_to(PROJECT_ROOT)),
        "output": str(output_path.relative_to(PROJECT_ROOT)),
        "splits": str(split_path.relative_to(PROJECT_ROOT)),
        "data_sha256": sha256(output_path),
        "n_retained": int(len(result)),
        "label_counts": {str(key): int(value) for key, value in label_counts.items()},
        "fda_matched_source_counts_before_filter": {str(key): int(value) for key, value in source_counts.items()},
        "excluded_from_merged_benchmark": int(len(base) - len(result)),
        "folds": args.folds,
        "seed": args.seed,
        "warning": "This is a new, smaller endpoint and must not be compared as if it were the broad 2,080-compound merged DILI task.",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
