"""Collect a cached, provenance-preserving CYP feature table from ChEMBL.

This is the full follow-up to script 19.  It queries only unique InChIKey rows
in batches, caches each batch response, and preserves all 2,080 benchmark rows.
Rows without a safe ChEMBL match remain missing; they are never converted to
CYP-negative (zero) observations.

The resulting table is an exploratory mechanism feature table. It contains
assay presence, activity counts and pChEMBL summaries, but does not claim that
all assay types mean CYP inhibition or substrate status. Any predictive model
must use its missingness indicators and fit imputation inside each CV train fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_ROOT = "https://www.ebi.ac.uk/chembl/api/data"
TARGETS = {
    "cyp1a2": "CHEMBL3356",
    "cyp2c9": "CHEMBL3397",
    "cyp2d6": "CHEMBL289",
    "cyp3a4": "CHEMBL340",
}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", default="data/external/compound_mapping.csv")
    parser.add_argument("--cache-dir", default="data/external/chembl_cyp_raw_batches")
    parser.add_argument("--output", default="features/external_chembl_cyp_features.csv")
    parser.add_argument("--raw-activities", default="data/external/chembl_cyp_activities.csv")
    parser.add_argument("--report", default="reports/chembl_cyp_collection_qc.json")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--max-batches", type=int, default=None, help="For a smoke run; omit for all batches.")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--min-interval", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=4)
    return parser.parse_args()


def batches(values: list[str], size: int):
    for start in range(0, len(values), size):
        yield start // size + 1, values[start:start + size]


def request_json(session: requests.Session, endpoint: str, params: dict, args: argparse.Namespace) -> dict:
    last_error = None
    for attempt in range(args.retries):
        try:
            response = session.get(f"{API_ROOT}/{endpoint}.json", params=params, timeout=args.timeout)
            if response.status_code == 200:
                time.sleep(args.min_interval)
                return response.json()
            if response.status_code in {429, 500, 502, 503, 504}:
                last_error = f"HTTP {response.status_code}"
                time.sleep(min(30.0, 2.0 ** attempt))
                continue
            raise RuntimeError(f"{endpoint}: HTTP {response.status_code}: {response.text[:300]}")
        except requests.RequestException as error:
            last_error = str(error)
            time.sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"{endpoint}: request failed after {args.retries} attempts: {last_error}")


def get_all_activity_pages(session: requests.Session, molecule_ids: list[str], args: argparse.Namespace) -> list[dict]:
    if not molecule_ids:
        return []
    params = {
        "molecule_chembl_id__in": ",".join(molecule_ids),
        "target_chembl_id__in": ",".join(TARGETS.values()),
        "limit": 1000,
        "offset": 0,
    }
    activities: list[dict] = []
    while True:
        payload = request_json(session, "activity", params, args)
        page = payload.get("activities", [])
        activities.extend(page)
        total = payload.get("page_meta", {}).get("total_count", len(activities))
        if len(activities) >= total or not page:
            return activities
        params["offset"] += params["limit"]


def cache_name(batch_number: int, inchikeys: list[str]) -> str:
    digest = hashlib.sha256(",".join(inchikeys).encode("utf-8")).hexdigest()[:12]
    return f"batch_{batch_number:04d}_{digest}.json"


def fetch_batch(
    batch_number: int,
    inchikeys: list[str],
    cache_dir: Path,
    session: requests.Session,
    args: argparse.Namespace,
) -> dict:
    path = cache_dir / cache_name(batch_number, inchikeys)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    molecule_payload = request_json(
        session,
        "molecule",
        {"molecule_structures__standard_inchi_key__in": ",".join(inchikeys), "limit": 1000},
        args,
    )
    molecules = molecule_payload.get("molecules", [])
    ids = sorted({item.get("molecule_chembl_id") for item in molecules if item.get("molecule_chembl_id")})
    activities = get_all_activity_pages(session, ids, args)
    payload = {
        "batch_number": batch_number,
        "inchikeys": inchikeys,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "molecules": molecules,
        "activities": activities,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def pchembl_summary(activities: list[dict]) -> tuple[float, float, float]:
    values = pd.to_numeric(pd.Series([item.get("pchembl_value") for item in activities]), errors="coerce").dropna()
    if values.empty:
        return np.nan, np.nan, np.nan
    return float(values.min()), float(values.median()), float(values.max())


def build_feature_table(mapping: pd.DataFrame, batch_payloads: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    chembl_by_key: dict[str, list[str]] = {}
    activity_by_id: dict[str, list[dict]] = {}
    for payload in batch_payloads:
        for molecule in payload["molecules"]:
            identifier = molecule.get("molecule_chembl_id")
            structure = molecule.get("molecule_structures") or {}
            inchikey = structure.get("standard_inchi_key")
            if identifier and inchikey:
                chembl_by_key.setdefault(inchikey, []).append(identifier)
        for activity in payload["activities"]:
            identifier = activity.get("molecule_chembl_id")
            if identifier:
                activity_by_id.setdefault(identifier, []).append(activity)

    feature_rows: list[dict] = []
    raw_rows: list[dict] = []
    target_id_to_name = {value: key for key, value in TARGETS.items()}
    for record in mapping.to_dict("records"):
        row = {
            "mol_id": record["mol_id"],
            "inchikey": record.get("inchikey"),
            "external_match_status": record["external_match_status"],
            "chembl_cyp_match_status": "not_queried",
            "chembl_cyp_molecule_count": 0,
        }
        chembl_ids: list[str] = []
        if record["external_match_status"] == "unique_inchikey":
            chembl_ids = sorted(set(chembl_by_key.get(record.get("inchikey"), [])))
            row["chembl_cyp_molecule_count"] = len(chembl_ids)
            row["chembl_cyp_match_status"] = "matched" if chembl_ids else "no_chembl_molecule"
        else:
            row["chembl_cyp_match_status"] = record["external_match_status"]

        all_activity = [item for identifier in chembl_ids for item in activity_by_id.get(identifier, [])]
        for name, target_id in TARGETS.items():
            current = [item for item in all_activity if item.get("target_chembl_id") == target_id]
            minimum, median, maximum = pchembl_summary(current)
            row[f"{name}_activity_count"] = len(current)
            row[f"{name}_has_activity"] = int(bool(current))
            row[f"{name}_pchembl_min"] = minimum
            row[f"{name}_pchembl_median"] = median
            row[f"{name}_pchembl_max"] = maximum
            row[f"{name}_has_ic50"] = int(any(item.get("standard_type") == "IC50" for item in current))
            row[f"{name}_has_ki"] = int(any(item.get("standard_type") == "Ki" for item in current))
            row[f"{name}_missing"] = int(not current)
            for item in current:
                raw_rows.append({
                    "mol_id": record["mol_id"],
                    "inchikey": record.get("inchikey"),
                    "cyp_target": name,
                    "chembl_molecule_id": item.get("molecule_chembl_id"),
                    "activity_id": item.get("activity_id"),
                    "assay_chembl_id": item.get("assay_chembl_id"),
                    "standard_type": item.get("standard_type"),
                    "standard_relation": item.get("standard_relation"),
                    "standard_value": item.get("standard_value"),
                    "standard_units": item.get("standard_units"),
                    "pchembl_value": item.get("pchembl_value"),
                    "assay_type": item.get("assay_type"),
                })
        row["chembl_cyp_any_activity"] = int(any(row[f"{name}_has_activity"] for name in TARGETS))
        row["chembl_cyp_any_missing"] = int(not row["chembl_cyp_any_activity"])
        feature_rows.append(row)
    return pd.DataFrame(feature_rows), pd.DataFrame(raw_rows)


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    mapping_path = project_path(args.mapping)
    cache_dir = project_path(args.cache_dir)
    output_path = project_path(args.output)
    raw_path = project_path(args.raw_activities)
    report_path = project_path(args.report)
    mapping = pd.read_csv(mapping_path)
    required = {"mol_id", "inchikey", "external_match_status"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Mapping is missing columns: {sorted(required - set(mapping.columns))}")
    if mapping["mol_id"].duplicated().any():
        raise ValueError("mol_id must be unique")

    unique = mapping.loc[mapping["external_match_status"] == "unique_inchikey", "inchikey"].tolist()
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    payloads: list[dict] = []
    planned = list(batches(unique, args.batch_size))
    if args.max_batches is not None:
        planned = planned[:args.max_batches]
    for position, (batch_number, inchikeys) in enumerate(planned, start=1):
        payload = fetch_batch(batch_number, inchikeys, cache_dir, session, args)
        payloads.append(payload)
        print(
            f"batch={batch_number} ({position}/{len(planned)}) "
            f"molecules={len(payload['molecules'])} activities={len(payload['activities'])}",
            flush=True,
        )

    if len(planned) != len(list(batches(unique, args.batch_size))):
        print("Partial run completed; use the same command without --max-batches to collect all batches.")
        return

    features, raw_activities = build_feature_table(mapping, payloads)
    features.to_csv(output_path, index=False)
    raw_activities.to_csv(raw_path, index=False)
    report = {
        "source": "ChEMBL REST API",
        "api_root": API_ROOT,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_ids": TARGETS,
        "mapping": str(mapping_path.relative_to(PROJECT_ROOT)),
        "rows": int(len(features)),
        "unique_inchikey_queried": int(len(unique)),
        "batch_size": args.batch_size,
        "batch_count": len(planned),
        "match_status_counts": {str(key): int(value) for key, value in features["chembl_cyp_match_status"].value_counts().items()},
        "any_cyp_activity_count": int(features["chembl_cyp_any_activity"].sum()),
        "any_cyp_activity_rate": float(features["chembl_cyp_any_activity"].mean()),
        "target_activity_rates": {name: float(features[f"{name}_has_activity"].mean()) for name in TARGETS},
        "raw_activity_rows": int(len(raw_activities)),
        "feature_note": "Assay presence/count and pChEMBL summary are exploratory; heterogeneous assay types are retained in raw activities and must not be interpreted uniformly as inhibition.",
        "missingness_policy": "No-ChEMBL and no-activity values remain missing in quantitative columns. Use *_missing indicators and train-fold imputation in any model.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote features: {output_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote raw activities: {raw_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote QC report: {report_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
