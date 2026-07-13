"""Probe ChEMBL coverage for human BSEP (ABCB11), the second feature group.

This probe runs only after the completed CYP ablation. It uses the same safe
unique-InChIKey policy and a resumable cache, but does not create any model
feature table until BSEP coverage is known.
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
BSEP_TARGET_ID = "CHEMBL6020"  # Human ABCB11 / bile salt export pump.


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", default="data/external/compound_mapping.csv")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", default="data/external/chembl_bsep_probe_cache.jsonl")
    parser.add_argument("--output", default="data/external/chembl_bsep_coverage_probe.csv")
    parser.add_argument("--report", default="reports/chembl_bsep_coverage_probe.json")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--min-interval", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    items: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            item = json.loads(line)
            items[item["inchikey"]] = item
    return items


def get_json(session: requests.Session, endpoint: str, params: dict, args: argparse.Namespace) -> dict:
    last_error = None
    for attempt in range(args.retries):
        try:
            response = session.get(f"{API_ROOT}/{endpoint}.json", params=params, timeout=args.timeout)
            if response.status_code == 200:
                time.sleep(args.min_interval)
                return response.json()
            last_error = f"HTTP {response.status_code}"
            if response.status_code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(f"{endpoint}: {last_error}: {response.text[:200]}")
        except requests.RequestException as error:
            last_error = str(error)
        time.sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"{endpoint}: request failed after {args.retries} attempts: {last_error}")


def probe_one(inchikey: str, session: requests.Session, args: argparse.Namespace) -> dict:
    molecules = get_json(
        session,
        "molecule",
        {"molecule_structures__standard_inchi_key": inchikey, "limit": 20},
        args,
    ).get("molecules", [])
    identifiers = sorted({item.get("molecule_chembl_id") for item in molecules if item.get("molecule_chembl_id")})
    result = {
        "inchikey": inchikey,
        "query_status": "matched" if identifiers else "no_chembl_molecule",
        "chembl_molecule_ids": ";".join(identifiers),
        "chembl_molecule_count": len(identifiers),
        "bsep_n_activities": 0,
        "bsep_standard_types": "",
    }
    if not identifiers:
        return result
    activities = []
    for identifier in identifiers:
        activities.extend(get_json(
            session,
            "activity",
            {"molecule_chembl_id": identifier, "target_chembl_id": BSEP_TARGET_ID, "limit": 1000},
            args,
        ).get("activities", []))
    result["bsep_n_activities"] = len(activities)
    result["bsep_standard_types"] = ";".join(sorted({str(item["standard_type"]) for item in activities if item.get("standard_type")}))
    return result


def main() -> None:
    args = parse_args()
    if args.sample_size < 1:
        raise ValueError("--sample-size must be positive")
    mapping = pd.read_csv(project_path(args.mapping))
    eligible = mapping[mapping["external_match_status"] == "unique_inchikey"].copy()
    sample = eligible.sample(n=min(args.sample_size, len(eligible)), random_state=args.seed).sort_values("mol_id")
    cache_path, output_path, report_path = map(project_path, [args.cache, args.output, args.report])
    for path in [cache_path, output_path, report_path]:
        path.parent.mkdir(parents=True, exist_ok=True)
    cached = load_cache(cache_path)
    session = requests.Session()
    rows = []
    with cache_path.open("a", encoding="utf-8") as stream:
        for number, record in enumerate(sample.to_dict("records"), start=1):
            inchikey = record["inchikey"]
            if inchikey in cached:
                item, source = cached[inchikey], "cache"
            else:
                try:
                    item = probe_one(inchikey, session, args)
                except RuntimeError as error:
                    item = {"inchikey": inchikey, "query_status": "request_error", "chembl_molecule_ids": "", "chembl_molecule_count": 0, "bsep_n_activities": 0, "bsep_standard_types": "", "error": str(error)}
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                stream.flush()
                cached[inchikey], source = item, "api"
            rows.append({"mol_id": record["mol_id"], "label": int(record["label"]), "cache_source": source, **item})
            print(f"{number}/{len(sample)} {record['mol_id']} {item['query_status']}", flush=True)

    result = pd.DataFrame(rows)
    result["has_bsep_activity"] = result["bsep_n_activities"] > 0
    result.to_csv(output_path, index=False)
    report = {
        "source": "ChEMBL REST API",
        "api_root": API_ROOT,
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": {"chembl_id": BSEP_TARGET_ID, "name": "Human bile salt export pump (ABCB11)"},
        "eligible_unique_inchikey": int(len(eligible)),
        "sample_size": int(len(result)),
        "cache_hits": int((result["cache_source"] == "cache").sum()),
        "query_status_counts": {str(key): int(value) for key, value in result["query_status"].value_counts().items()},
        "bsep_activity_count": int(result["has_bsep_activity"].sum()),
        "bsep_activity_rate": float(result["has_bsep_activity"].mean()),
        "decision_rule": "Only build a full BSEP collector if coverage is adequate and request errors are low.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote probe rows: {output_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote probe report: {report_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
