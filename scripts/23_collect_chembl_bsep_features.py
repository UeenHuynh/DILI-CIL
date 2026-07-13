"""Collect cached human-BSEP (ABCB11) activity summaries from ChEMBL.

This is the full collector after the BSEP coverage probe.  It keeps all merged
benchmark rows; no ChEMBL match and no BSEP activity are represented as missing
quantitative evidence plus explicit status/missingness columns, never as a
negative BSEP assay result.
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
BSEP_TARGET_ID = "CHEMBL6020"


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", default="data/external/compound_mapping.csv")
    parser.add_argument("--cache-dir", default="data/external/chembl_bsep_raw_batches")
    parser.add_argument("--output", default="features/external_chembl_bsep_features.csv")
    parser.add_argument("--raw-activities", default="data/external/chembl_bsep_activities.csv")
    parser.add_argument("--report", default="reports/chembl_bsep_collection_qc.json")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--min-interval", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=4)
    return parser.parse_args()


def split_batches(values: list[str], size: int):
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
            last_error = f"HTTP {response.status_code}"
            if response.status_code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(f"{endpoint}: {last_error}: {response.text[:250]}")
        except requests.RequestException as error:
            last_error = str(error)
        time.sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"{endpoint}: request failed after {args.retries} attempts: {last_error}")


def activity_pages(session: requests.Session, molecule_ids: list[str], args: argparse.Namespace) -> list[dict]:
    if not molecule_ids:
        return []
    params = {"molecule_chembl_id__in": ",".join(molecule_ids), "target_chembl_id": BSEP_TARGET_ID, "limit": 1000, "offset": 0}
    rows: list[dict] = []
    while True:
        payload = request_json(session, "activity", params, args)
        page = payload.get("activities", [])
        rows.extend(page)
        total = payload.get("page_meta", {}).get("total_count", len(rows))
        if len(rows) >= total or not page:
            return rows
        params["offset"] += params["limit"]


def cache_path(cache_dir: Path, number: int, inchikeys: list[str]) -> Path:
    digest = hashlib.sha256(",".join(inchikeys).encode()).hexdigest()[:12]
    return cache_dir / f"batch_{number:04d}_{digest}.json"


def fetch_batch(number: int, inchikeys: list[str], cache_dir: Path, session: requests.Session, args: argparse.Namespace) -> dict:
    path = cache_path(cache_dir, number, inchikeys)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    molecules = request_json(
        session, "molecule", {"molecule_structures__standard_inchi_key__in": ",".join(inchikeys), "limit": 1000}, args
    ).get("molecules", [])
    identifiers = sorted({item.get("molecule_chembl_id") for item in molecules if item.get("molecule_chembl_id")})
    payload = {
        "batch_number": number,
        "inchikeys": inchikeys,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "molecules": molecules,
        "activities": activity_pages(session, identifiers, args),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def summaries(activities: list[dict]) -> tuple[float, float, float]:
    values = pd.to_numeric(pd.Series([item.get("pchembl_value") for item in activities]), errors="coerce").dropna()
    return (np.nan, np.nan, np.nan) if values.empty else (float(values.min()), float(values.median()), float(values.max()))


def make_tables(mapping: pd.DataFrame, payloads: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids_by_key: dict[str, list[str]] = {}
    activities_by_id: dict[str, list[dict]] = {}
    for payload in payloads:
        for molecule in payload["molecules"]:
            identifier = molecule.get("molecule_chembl_id")
            key = (molecule.get("molecule_structures") or {}).get("standard_inchi_key")
            if key and identifier:
                ids_by_key.setdefault(key, []).append(identifier)
        for activity in payload["activities"]:
            if identifier := activity.get("molecule_chembl_id"):
                activities_by_id.setdefault(identifier, []).append(activity)

    features, raw = [], []
    for record in mapping.to_dict("records"):
        ids = []
        status = record["external_match_status"]
        if status == "unique_inchikey":
            ids = sorted(set(ids_by_key.get(record.get("inchikey"), [])))
            status = "matched" if ids else "no_chembl_molecule"
        activities = [item for identifier in ids for item in activities_by_id.get(identifier, [])]
        minimum, median, maximum = summaries(activities)
        row = {
            "mol_id": record["mol_id"], "inchikey": record.get("inchikey"),
            "external_match_status": record["external_match_status"], "chembl_bsep_match_status": status,
            "chembl_bsep_molecule_count": len(ids), "bsep_activity_count": len(activities),
            "bsep_has_activity": int(bool(activities)), "bsep_pchembl_min": minimum,
            "bsep_pchembl_median": median, "bsep_pchembl_max": maximum,
            "bsep_has_ic50": int(any(item.get("standard_type") == "IC50" for item in activities)),
            "bsep_has_ac50": int(any(item.get("standard_type") == "AC50" for item in activities)),
            "bsep_missing": int(not activities),
        }
        features.append(row)
        for item in activities:
            raw.append({
                "mol_id": record["mol_id"], "inchikey": record.get("inchikey"),
                "chembl_molecule_id": item.get("molecule_chembl_id"), "activity_id": item.get("activity_id"),
                "assay_chembl_id": item.get("assay_chembl_id"), "standard_type": item.get("standard_type"),
                "standard_relation": item.get("standard_relation"), "standard_value": item.get("standard_value"),
                "standard_units": item.get("standard_units"), "pchembl_value": item.get("pchembl_value"),
                "assay_type": item.get("assay_type"),
            })
    return pd.DataFrame(features), pd.DataFrame(raw)


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    mapping = pd.read_csv(project_path(args.mapping))
    required = {"mol_id", "inchikey", "external_match_status"}
    if not required.issubset(mapping.columns) or mapping["mol_id"].duplicated().any():
        raise ValueError("Mapping must have unique mol_id plus inchikey and external_match_status")
    unique = mapping.loc[mapping["external_match_status"] == "unique_inchikey", "inchikey"].tolist()
    cache_dir, output_path, raw_path, report_path = map(project_path, [args.cache_dir, args.output, args.raw_activities, args.report])
    cache_dir.mkdir(parents=True, exist_ok=True)
    for path in [output_path, raw_path, report_path]:
        path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    planned = list(split_batches(unique, args.batch_size))
    if args.max_batches is not None:
        planned = planned[:args.max_batches]
    payloads = []
    for current, (number, keys) in enumerate(planned, start=1):
        payload = fetch_batch(number, keys, cache_dir, session, args)
        payloads.append(payload)
        print(f"batch={number} ({current}/{len(planned)}) molecules={len(payload['molecules'])} activities={len(payload['activities'])}", flush=True)
    if len(planned) != len(list(split_batches(unique, args.batch_size))):
        print("Partial run complete; rerun without --max-batches for full collection.")
        return

    features, raw = make_tables(mapping, payloads)
    features.to_csv(output_path, index=False)
    raw.to_csv(raw_path, index=False)
    report = {
        "source": "ChEMBL REST API", "api_root": API_ROOT, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": {"chembl_id": BSEP_TARGET_ID, "name": "Human BSEP / ABCB11"},
        "rows": int(len(features)), "unique_inchikey_queried": int(len(unique)), "batch_count": len(planned),
        "match_status_counts": {str(k): int(v) for k, v in features["chembl_bsep_match_status"].value_counts().items()},
        "bsep_activity_count": int(features["bsep_has_activity"].sum()), "bsep_activity_rate": float(features["bsep_has_activity"].mean()),
        "raw_activity_rows": int(len(raw)),
        "missingness_policy": "No match/no activity remains missing in pChEMBL columns; bsep_missing is retained for train-fold imputation.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote features: {output_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote raw activities: {raw_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote QC report: {report_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
