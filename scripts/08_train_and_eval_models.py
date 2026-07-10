import argparse
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
from joblib import dump


MODEL_CONFIGS = {
    "logistic": LogisticRegression(
        solver="saga",
        penalty="l2",
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    ),
    "xgboost": XGBClassifier(
        use_label_encoder=False,
        eval_metric="logloss",
        n_jobs=4,
        random_state=42,
        verbosity=0,
    ),
}


def load_data(path: Path):
    df = pd.read_parquet(path)
    return df


def build_features(df: pd.DataFrame, label_col: str = "label"):
    exclude = {
        "canon",
        "sources",
        "fda_verified",
        "label_before_fda_fix",
        "fda_corrected",
        "smiles_corrected",
        "mol_id",
        label_col,
    }
    feature_cols = [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        raise ValueError("No numeric feature columns found.")
    X = df[feature_cols].astype(float)
    y = df[label_col].astype(int)
    return X, y, feature_cols


def evaluate_model(name: str, model, X, y):
    y_pred = model.predict(X)
    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba = model.decision_function(X)

    metrics = {
        "dataset": None,
        "model": name,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_proba) if y_proba is not None else float("nan"),
    }
    cm = confusion_matrix(y, y_pred).ravel()
    if len(cm) == 4:
        tn, fp, fn, tp = cm
    else:
        tn = fp = fn = tp = 0
    metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return metrics, y_pred, y_proba


def main(args):
    train_df = load_data(args.train_parquet)
    test_df = load_data(args.test_parquet)

    X_train, y_train, feature_cols = build_features(train_df)
    X_test, y_test, _ = build_features(test_df)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for name in args.models:
        if name not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model '{name}'. Supported: {', '.join(MODEL_CONFIGS)}")

        model = MODEL_CONFIGS[name]
        print(f"Training {name}...")
        model.fit(X_train, y_train)

        train_metrics, _, _ = evaluate_model(name, model, X_train, y_train)
        train_metrics["dataset"] = "train"
        test_metrics, y_pred, y_proba = evaluate_model(name, model, X_test, y_test)
        test_metrics["dataset"] = "test"

        all_results.extend([train_metrics, test_metrics])

        model_path = output_dir / f"{name}_model.joblib"
        dump(model, model_path)
        print(f"Saved model: {model_path}")

        preds_path = output_dir / f"{name}_predictions.csv"
        df_out = pd.DataFrame({
            "mol_id": test_df["mol_id"],
            "label": y_test,
            "pred": y_pred,
            "proba": y_proba if y_proba is not None else None,
        })
        df_out.to_csv(preds_path, index=False)
        print(f"Saved predictions: {preds_path}")

    results_df = pd.DataFrame(all_results)
    results_path = output_dir / "model_evaluation_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"Saved evaluation results: {results_path}")
    print(results_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate basic models on DILI dataset.")
    parser.add_argument(
        "--train-parquet",
        default="features/merged_dili_padel_train.parquet",
        help="Path to the training parquet file.",
    )
    parser.add_argument(
        "--test-parquet",
        default="features/merged_dili_padel_test.parquet",
        help="Path to the test parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        default="features/model_results",
        help="Directory to save model artifacts and evaluation output.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic", "random_forest", "xgboost"],
        help="Models to train: logistic, random_forest, xgboost.",
    )
    args = parser.parse_args()
    main(args)
