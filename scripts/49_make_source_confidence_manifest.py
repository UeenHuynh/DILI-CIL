"""Build reproducible source-membership and label-confidence metadata.

This script does *not* create predictive features.  It joins the already
audited FDA DILIRank and DILIst cross-check tables to the filtered 1,953-row
benchmark, producing metadata used only for train-time loss weighting and for
post-hoc, tier-stratified evaluation.  FDA/DILIst verdicts must never be passed
to a classifier as input when predicting the same DILI endpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEPGPT = "DeepGPT-DILI_1527"
WANG = "Wang_DMFPGA_1888"


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--fda", default="reports/fda_crosscheck_matched.csv")
    parser.add_argument("--dilist", default="reports/dilist_crosscheck_matched.csv")
    parser.add_argument("--output", default="data/manifests/merged_without_fda_vless_ambiguous_source_confidence.csv")
    parser.add_argument("--summary", default="data/manifests/merged_without_fda_vless_ambiguous_source_confidence.summary.json")
    return parser.parse_args()


def unique_evidence(path: Path, verdict: str, name: str) -> pd.DataFrame:
    table = pd.read_csv(path, usecols=["canon", verdict])
    if table["canon"].duplicated().any():
        duplicates = table.loc[table["canon"].duplicated(keep=False), "canon"].nunique()
        raise ValueError(f"{name} evidence has {duplicates} duplicate canonical SMILES")
    return table.rename(columns={verdict: f"{name}_binary"})


def main() -> None:
    args = parse_args()
    base = pd.read_csv(project_path(args.data), usecols=["mol_id", "canon", "label", "sources"])
    if base["mol_id"].duplicated().any() or base["canon"].duplicated().any():
        raise ValueError("Benchmark requires unique mol_id and canon")
    fda = unique_evidence(project_path(args.fda), "fda_binary", "fda")
    dilist = unique_evidence(project_path(args.dilist), "dilist_binary", "dilist")
    result = base.merge(fda, on="canon", how="left", validate="one_to_one").merge(dilist, on="canon", how="left", validate="one_to_one")
    result["source_deepgpt"] = result["sources"].str.contains(DEEPGPT, regex=False).astype(int)
    result["source_wang"] = result["sources"].str.contains(WANG, regex=False).astype(int)
    if not ((result["source_deepgpt"] | result["source_wang"]) == 1).all():
        raise ValueError("Every compound must belong to at least one known source")
    result["source_group"] = np.select(
        [(result.source_deepgpt == 1) & (result.source_wang == 1), result.source_deepgpt == 1],
        ["both", "deepgpt_only"], default="wang_only",
    )
    result["has_fda_evidence"] = result["fda_binary"].notna().astype(int)
    result["has_dilist_evidence"] = result["dilist_binary"].notna().astype(int)
    result["fda_agrees_final_label"] = (result["has_fda_evidence"].astype(bool) & (result["fda_binary"] == result["label"])).astype(int)
    result["dilist_agrees_final_label"] = (result["has_dilist_evidence"].astype(bool) & (result["dilist_binary"] == result["label"])).astype(int)
    both_agree = (result.fda_agrees_final_label == 1) & (result.dilist_agrees_final_label == 1)
    either_agrees = (result.fda_agrees_final_label == 1) | (result.dilist_agrees_final_label == 1)
    has_external = (result.has_fda_evidence == 1) | (result.has_dilist_evidence == 1)
    result["confidence_tier"] = np.select(
        [both_agree, either_agrees, has_external],
        ["both_external_agree", "one_external_agrees", "external_disagrees"],
        default="no_external_evidence",
    )
    # Conservative, pre-specified train-only weights.  They are not labels or
    # predictors; script 50 also runs an unweighted ablation.
    weight_map = {"both_external_agree": 1.00, "one_external_agrees": 0.85, "no_external_evidence": 0.65, "external_disagrees": 0.40}
    result["confidence_weight"] = result["confidence_tier"].map(weight_map).astype(float)
    columns = ["mol_id", "canon", "label", "sources", "source_group", "source_deepgpt", "source_wang", "has_fda_evidence", "has_dilist_evidence", "fda_agrees_final_label", "dilist_agrees_final_label", "confidence_tier", "confidence_weight"]
    result = result[columns].sort_values("mol_id").reset_index(drop=True)
    output, summary_path = project_path(args.output), project_path(args.summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    summary = {
        "name": "Source membership and external-agreement confidence metadata",
        "n_compounds": int(len(result)),
        "confidence_policy": weight_map,
        "source_group_counts": {str(key): int(value) for key, value in result.source_group.value_counts().items()},
        "tier_counts": {str(key): int(value) for key, value in result.confidence_tier.value_counts().items()},
        "tier_label_counts": {str(tier): {str(label): int(count) for label, count in row.items()} for tier, row in result.groupby("confidence_tier").label.value_counts().unstack(fill_value=0).iterrows()},
        "warning": "FDA/DILIst fields are provenance for weighting/audit only, never predictive inputs for DILI classification.",
        "inputs": {"benchmark": str(project_path(args.data).relative_to(PROJECT_ROOT)), "fda": str(project_path(args.fda).relative_to(PROJECT_ROOT)), "dilist": str(project_path(args.dilist).relative_to(PROJECT_ROOT))},
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {output.relative_to(PROJECT_ROOT)}")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
