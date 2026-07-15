"""Nested-CV structural mixture-of-experts (MoE) for the filtered DILI task.

The gate is a train-fold-only KMeans partition of Morgan/MACCS fingerprints.
Each chemical-domain cluster gets an XGBoost expert, and its prediction is
blended with a global XGBoost model.  The number of domains and blend strength
are selected only from inner OOF predictions inside each outer training fold;
the outer test fold is predicted once after that selection.

This is a structural MoE, not a claim that the unsupervised clusters correspond
to biological DILI mechanisms.  It tests the narrower hypothesis that local
structure--activity relationships improve over one global classifier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--splits", default="data/splits/merged_without_fda_vless_ambiguous_cv5_seed42.csv")
    parser.add_argument("--output-dir", default="manuscript/experiments/nested_morgan_domain_moe_cv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--domains", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--blend", nargs="+", type=float, default=[0.25, 0.50, 0.75], help="Expert probability weight; the remainder is the global model.")
    parser.add_argument("--fixed-domains", type=int, default=None, help="Force one pre-specified domain count in every outer fold; skips per-fold candidate selection.")
    parser.add_argument("--fixed-blend", type=float, default=None, help="Force one pre-specified expert blend in every outer fold; requires --fixed-domains.")
    parser.add_argument("--min-expert-per-class", type=int, default=12)
    parser.add_argument("--n-estimators", type=int, default=1000)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--bootstrap-repeats", type=int, default=20000, help="Paired bootstrap repeats for the MoE-minus-global OOF AUC difference; use 0 to skip.")
    return parser.parse_args()


def validate(dataframe: pd.DataFrame, splits: pd.DataFrame) -> np.ndarray:
    expected = {"row_index", "mol_id", "label", "fold"}
    if set(splits.columns) != expected:
        raise ValueError("Split file must contain row_index,mol_id,label,fold")
    check = dataframe[["row_index", "mol_id", "label"]].merge(splits, on="row_index", how="outer", suffixes=("_data", "_split"), indicator=True)
    if len(check) != len(dataframe) or not (check["_merge"] == "both").all():
        raise ValueError("Frozen split rows do not match benchmark")
    if not (check.mol_id_data == check.mol_id_split).all() or not (check.label_data == check.label_split).all():
        raise ValueError("Frozen split identity or labels do not match benchmark")
    return splits.sort_values("row_index").fold.to_numpy(dtype=int)


def make_morgan_maccs(smiles: list[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.warning")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    output = np.zeros((len(smiles), 1190), dtype=np.float32)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row}: {text!r}")
        morgan, maccs = np.zeros(1024, dtype=np.int8), np.zeros(166, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), morgan)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(molecule), maccs)
        output[row] = np.concatenate((morgan, maccs[1:]))
    return output


def xgb(seed: int, args: argparse.Namespace) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", n_estimators=args.n_estimators,
        max_depth=args.max_depth, learning_rate=args.learning_rate, subsample=args.subsample,
        colsample_bytree=args.colsample_bytree, random_state=seed, n_jobs=args.n_jobs,
        tree_method="hist", verbosity=0,
    )


def fit_domain_predictions(train_x: np.ndarray, train_y: np.ndarray, target_x: np.ndarray, domains: int, args: argparse.Namespace, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return global and cluster-local probabilities without looking at target labels."""
    global_probability = xgb(seed, args).fit(train_x, train_y).predict_proba(target_x)[:, 1]
    gate = MiniBatchKMeans(n_clusters=domains, batch_size=min(256, len(train_x)), n_init=10, random_state=seed)
    train_cluster, target_cluster = gate.fit_predict(train_x), gate.predict(target_x)
    local_probability = global_probability.copy()
    fallback, expert_counts = 0, {}
    for cluster in range(domains):
        subset = np.flatnonzero(train_cluster == cluster)
        target_subset = np.flatnonzero(target_cluster == cluster)
        expert_counts[str(cluster)] = int(len(subset))
        if not len(target_subset):
            continue
        counts = np.bincount(train_y[subset], minlength=2)
        if counts.min() < args.min_expert_per_class:
            fallback += len(target_subset)
            continue
        expert = xgb(seed + 100 + cluster, args).fit(train_x[subset], train_y[subset])
        local_probability[target_subset] = expert.predict_proba(target_x[target_subset])[:, 1]
    return global_probability, local_probability, {"fallback_targets": int(fallback), **{f"cluster_{key}_train": value for key, value in expert_counts.items()}}


def candidate_name(domains: int, blend: float) -> str:
    return f"moe_k{domains}_blend{blend:.2f}"


def paired_bootstrap_auc_difference(labels: np.ndarray, global_probability: np.ndarray, moe_probability: np.ndarray, repeats: int, seed: int) -> dict[str, float | int | list[float]]:
    """Paired bootstrap CI for a fixed pair of OOF prediction vectors."""
    observed = float(roc_auc_score(labels, moe_probability) - roc_auc_score(labels, global_probability))
    if repeats == 0:
        return {"repeats": 0, "observed_delta": observed}
    generator = np.random.default_rng(seed)
    differences = np.empty(repeats, dtype=float)
    for iteration in range(repeats):
        index = generator.integers(0, len(labels), len(labels))
        differences[iteration] = roc_auc_score(labels[index], moe_probability[index]) - roc_auc_score(labels[index], global_probability[index])
    return {"repeats": int(repeats), "observed_delta": observed, "bootstrap_mean_delta": float(differences.mean()), "ci95": [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))], "fraction_delta_le_zero": float((differences <= 0).mean())}


def main() -> None:
    args = parse_args()
    if args.inner_folds < 2 or any(item < 2 for item in args.domains) or any(not 0 <= item <= 1 for item in args.blend) or args.bootstrap_repeats < 0:
        raise ValueError("Invalid inner folds, domain counts, or blend weights")
    if (args.fixed_domains is None) != (args.fixed_blend is None):
        raise ValueError("Provide both --fixed-domains and --fixed-blend, or neither")
    if args.fixed_domains is not None and (args.fixed_domains < 2 or not 0 <= args.fixed_blend <= 1):
        raise ValueError("Fixed domains must be >=2 and fixed blend must be in [0,1]")
    dataframe = pd.read_csv(project_path(args.data), usecols=["mol_id", "canon", "label"]).reset_index(names="row_index")
    folds = validate(dataframe, pd.read_csv(project_path(args.splits)))
    labels = dataframe.label.to_numpy(dtype=int)
    print("Building Morgan1024+MACCS166...", flush=True)
    features = make_morgan_maccs(dataframe.canon.astype(str).tolist())
    if args.fixed_domains is None:
        candidate_specs = [(k, alpha) for k in args.domains for alpha in args.blend]
        selection_mode = "nested inner-OOF selection per outer fold"
    else:
        candidate_specs = [(args.fixed_domains, args.fixed_blend)]
        selection_mode = "fixed pre-specified MoE configuration in every outer fold"
    candidates = [candidate_name(k, alpha) for k, alpha in candidate_specs]
    outer_global = np.full(len(labels), np.nan)
    outer_selected = np.full(len(labels), np.nan)
    outer_rows: list[dict[str, float | int | str]] = []
    inner_rows: list[dict[str, float | int | str]] = []
    print(f"Nested Morgan domain-MoE | n={len(labels)} bits={features.shape[1]} candidates={candidates}", flush=True)
    for outer_fold in sorted(np.unique(folds)):
        outer_train, outer_test = np.flatnonzero(folds != outer_fold), np.flatnonzero(folds == outer_fold)
        inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed + int(outer_fold))
        inner_oof = {"global": np.full(len(outer_train), np.nan)}
        inner_oof.update({name: np.full(len(outer_train), np.nan) for name in candidates})
        for inner_fold, (fit_relative, validation_relative) in enumerate(inner.split(outer_train, labels[outer_train]), start=1):
            fit, validation = outer_train[fit_relative], outer_train[validation_relative]
            global_prediction_by_k: dict[int, np.ndarray] = {}
            for domains in sorted({item[0] for item in candidate_specs}):
                global_prediction, local_prediction, diagnostics = fit_domain_predictions(features[fit], labels[fit], features[validation], domains, args, args.seed + int(outer_fold) * 10000 + inner_fold * 100 + domains)
                global_prediction_by_k[domains] = global_prediction
                for _, alpha in [item for item in candidate_specs if item[0] == domains]:
                    name = candidate_name(domains, alpha)
                    inner_oof[name][validation_relative] = (1 - alpha) * global_prediction + alpha * local_prediction
                    inner_rows.append({"outer_fold": int(outer_fold), "inner_fold": inner_fold, "candidate": name, "validation_auc": float(roc_auc_score(labels[validation], inner_oof[name][validation_relative])), **diagnostics})
            # A global model is identical in role to the one inside each k; use
            # the smallest k's prediction only to avoid redundant fitting.
            inner_oof["global"][validation_relative] = global_prediction_by_k[candidate_specs[0][0]]
        if any(np.isnan(values).any() for values in inner_oof.values()):
            raise RuntimeError("Incomplete inner OOF predictions")
        inner_auc = {name: float(roc_auc_score(labels[outer_train], values)) for name, values in inner_oof.items()}
        selected = candidates[0] if args.fixed_domains is not None else max(inner_auc, key=inner_auc.get)
        selected_domains = int(selected.split("_")[1][1:]) if selected != "global" else candidate_specs[0][0]
        global_test, local_test, diagnostics = fit_domain_predictions(features[outer_train], labels[outer_train], features[outer_test], selected_domains, args, args.seed + int(outer_fold) * 100000)
        if selected == "global":
            selected_test = global_test
        else:
            alpha = float(selected.split("blend")[1])
            selected_test = (1 - alpha) * global_test + alpha * local_test
        outer_global[outer_test], outer_selected[outer_test] = global_test, selected_test
        outer_rows.append({"outer_fold": int(outer_fold), "selected_candidate": selected, "inner_oof_auc_selected": inner_auc[selected], "inner_oof_auc_global": inner_auc["global"], "test_auc_global": float(roc_auc_score(labels[outer_test], global_test)), "test_auc_selected": float(roc_auc_score(labels[outer_test], selected_test)), **diagnostics})
        print(f"outer_fold={outer_fold} selected={selected} inner_auc={inner_auc[selected]:.4f} test_global_auc={roc_auc_score(labels[outer_test], global_test):.4f} test_selected_auc={roc_auc_score(labels[outer_test], selected_test):.4f}", flush=True)
    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inner_rows).to_csv(output / "inner_candidate_results.csv", index=False)
    pd.DataFrame(outer_rows).to_csv(output / "outer_fold_results.csv", index=False)
    pd.DataFrame({"mol_id": dataframe.mol_id, "label": labels, "fold": folds, "oof_global_xgb": outer_global, "oof_nested_selected_moe": outer_selected}).to_csv(output / "oof_predictions.csv", index=False)
    bootstrap = paired_bootstrap_auc_difference(labels, outer_global, outer_selected, args.bootstrap_repeats, args.seed + 999)
    summary = {"model": "Morgan/MACCS chemical-domain mixture of XGBoost experts", "data": str(project_path(args.data).relative_to(PROJECT_ROOT)), "split_file": str(project_path(args.splits).relative_to(PROJECT_ROOT)), "n_compounds": len(labels), "n_features": int(features.shape[1]), "candidates": candidates, "selection_mode": selection_mode, "global_oof_auc": float(roc_auc_score(labels, outer_global)), "selected_moe_oof_auc": float(roc_auc_score(labels, outer_selected)), "paired_bootstrap_moe_minus_global": bootstrap, "global_fold_auc_mean": float(pd.DataFrame(outer_rows).test_auc_global.mean()), "selected_moe_fold_auc_mean": float(pd.DataFrame(outer_rows).test_auc_selected.mean()), "outer_selected_candidates": pd.DataFrame(outer_rows).selected_candidate.value_counts().to_dict(), "parameters": vars(args), "protocol": "Frozen outer CV. KMeans gate and expert models are fit only from each outer training fold. With fixed settings, no outer-fold model choice occurs; otherwise selection of domain count/blend uses only inner OOF predictions.", "warning": "A fixed configuration chosen after reviewing an earlier CV is a confirmation analysis, not an independent final benchmark. Confirm any apparent gain on a newly frozen or external evaluation set."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
