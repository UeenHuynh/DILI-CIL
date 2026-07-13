"""Probe ChEMBL coverage for one external feature group: CYP bioactivity.

This is intentionally a small, cached coverage probe, not a full feature
collector.  It queries only compounds whose InChIKey is unique in the merged
benchmark, and records whether ChEMBL has activity measurements for CYP1A2,
CYP2C9, CYP2D6, or CYP3A4.  Run a full collection only if this report shows
enough coverage to justify the mapping work.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_ROOT = "https://www.ebi.ac.uk/chembl/api/data"
# IDs verified against ChEMBL's target endpoint on 2026-07-13.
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
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", default="data/external/chembl_cyp_probe_cache.jsonl")
    parser.add_argument("--output", default="data/external/chembl_cyp_coverage_probe.csv")
    parser.add_argument("--report", default="reports/chembl_cyp_coverage_probe.json")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--min-interval", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    cached: dict[str, dict] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                cached[item["inchikey"]] = item
    return cached


def get_json(session: requests.Session, endpoint: str, params: dict, args: argparse.Namespace) -> dict:
    url = f"{API_ROOT}/{endpoint}.json"
    last_error = None
    for attempt in range(args.retries):
        try:
            response = session.get(url, params=params, timeout=args.timeout)
            if response.status_code == 200:
                time.sleep(args.min_interval)
                return response.json()
            if response.status_code in {429, 500, 502, 503, 504}:
                time.sleep(min(30.0, 2.0 ** attempt))
                last_error = f"HTTP {response.status_code}"
                continue
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
        except requests.RequestException as error:
            last_error = str(error)
            time.sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"ChEMBL request failed after {args.retries} attempts: {last_error}")


def probe_one(inchikey: str, session: requests.Session, args: argparse.Namespace) -> dict:
    molecules = get_json(
        session,
        "molecule",
        {"molecule_structures__standard_inchi_key": inchikey, "limit": 20},
        args,
    ).get("molecules", [])
    molecule_ids = sorted({item.get("molecule_chembl_id") for item in molecules if item.get("molecule_chembl_id")})
    result = {
        "inchikey": inchikey,
        "query_status": "matched" if molecule_ids else "no_chembl_molecule",
        "chembl_molecule_ids": ";".join(molecule_ids),
        "chembl_molecule_count": len(molecule_ids),
    }
    for name in TARGETS:
        result[f"{name}_n_activities"] = 0
        result[f"{name}_standard_types"] = ""
    if not molecule_ids:
        return result

    target_ids = ",".join(TARGETS.values())
    by_target: dict[str, list[dict]] = {target: [] for target in TARGETS.values()}
    for molecule_id in molecule_ids:
        activities = get_json(
            session,
            "activity",
            {"molecule_chembl_id": molecule_id, "target_chembl_id__in": target_ids, "limit": 1000},
            args,
        ).get("activities", [])
        for activity in activities:
            target_id = activity.get("target_chembl_id")
            if target_id in by_target:
                by_target[target_id].append(activity)

    for name, target_id in TARGETS.items():
        activities = by_target[target_id]
        result[f"{name}_n_activities"] = len(activities)
        result[f"{name}_standard_types"] = ";".join(
            sorted({str(activity["standard_type"]) for activity in activities if activity.get("standard_type")})
        )
    return result


def main() -> None:
    args = parse_args()
    if args.sample_size <= 0:
        raise ValueError("--sample-size must be positive")
    mapping_path = project_path(args.mapping)
    cache_path = project_path(args.cache)
    output_path = project_path(args.output)
    report_path = project_path(args.report)
    mapping = pd.read_csv(mapping_path)
    required = {"mol_id", "label", "inchikey", "external_match_status"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Mapping is missing columns: {sorted(required - set(mapping.columns))}")
    eligible = mapping[mapping["external_match_status"] == "unique_inchikey"].copy()
    sample = eligible.sample(n=min(args.sample_size, len(eligible)), random_state=args.seed).sort_values("mol_id")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cached = load_cache(cache_path)
    session = requests.Session()
    rows: list[dict] = []

    with cache_path.open("a", encoding="utf-8") as cache_stream:
        for number, record in enumerate(sample.to_dict("records"), start=1):
            inchikey = record["inchikey"]
            if inchikey in cached:
                probed = cached[inchikey]
                source = "cache"
            else:
                try:
                    probed = probe_one(inchikey, session, args)
                except RuntimeError as error:
                    probed = {
                        "inchikey": inchikey,
                        "query_status": "request_error",
                        "chembl_molecule_ids": "",
                        "chembl_molecule_count": 0,
                        "error": str(error),
                        **{f"{name}_n_activities": 0 for name in TARGETS},
                        **{f"{name}_standard_types": "" for name in TARGETS},
                    }
                cache_stream.write(json.dumps(probed, ensure_ascii=False) + "\n")
                cache_stream.flush()
                cached[inchikey] = probed
                source = "api"
            rows.append({"mol_id": record["mol_id"], "label": int(record["label"]), "cache_source": source, **probed})
            print(f"{number}/{len(sample)} {record['mol_id']} {probed['query_status']}", flush=True)

    result = pd.DataFrame(rows)
    activity_columns = [f"{name}_n_activities" for name in TARGETS]
    result["any_cyp_activity"] = result[activity_columns].sum(axis=1) > 0
    result.to_csv(output_path, index=False)
    report = {
        "source": "ChEMBL REST API",
        "api_root": API_ROOT,
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
        "mapping": str(mapping_path.relative_to(PROJECT_ROOT)),
        "eligible_unique_inchikey": int(len(eligible)),
        "sample_size": int(len(result)),
        "cache_hits": int((result["cache_source"] == "cache").sum()),
        "query_status_counts": {str(key): int(value) for key, value in result["query_status"].value_counts().items()},
        "any_cyp_activity_count": int(result["any_cyp_activity"].sum()),
        "any_cyp_activity_rate": float(result["any_cyp_activity"].mean()),
        "target_ids": TARGETS,
        "target_coverage_counts": {name: int((result[f"{name}_n_activities"] > 0).sum()) for name in TARGETS},
        "target_coverage_rates": {name: float((result[f"{name}_n_activities"] > 0).mean()) for name in TARGETS},
        "decision_rule": "Proceed to a full CYP collector only if coverage and query quality are adequate; this probe creates no model feature table.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote probe rows: {output_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote probe report: {report_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
