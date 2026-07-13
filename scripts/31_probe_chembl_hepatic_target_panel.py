"""Probe ChEMBL coverage for a fixed hepatic target/off-target panel.

The fixed panel contains five human hepatic regulatory nuclear receptors: PXR,
CAR, FXR, AHR and PPAR-alpha. Their reviewed UniProt accessions and ChEMBL
single-protein target IDs are declared here (rather than resolved through the
currently unreliable ChEMBL target-filter endpoint). The script uses exact
standard InChIKey lookup and reports only data availability. It is a scope gate
before a full activity collector is permitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_ROOT = "https://www.ebi.ac.uk/chembl/api/data"
TARGETS = {
    "pxr_nr1i2": {"uniprot_accession": "O75469", "chembl_target_id": "CHEMBL3401", "pref_name": "Pregnane X receptor"},
    "car_nr1i3": {"uniprot_accession": "Q14994", "chembl_target_id": "CHEMBL5503", "pref_name": "Constitutive androstane receptor"},
    "fxr_nr1h4": {"uniprot_accession": "Q96RI1", "chembl_target_id": "CHEMBL2047", "pref_name": "Farnesoid X receptor"},
    "ahr": {"uniprot_accession": "P35869", "chembl_target_id": "CHEMBL3201", "pref_name": "Aryl hydrocarbon receptor"},
    "ppara": {"uniprot_accession": "Q07869", "chembl_target_id": "CHEMBL239", "pref_name": "Peroxisome proliferator-activated receptor alpha"},
}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", default="data/external/compound_mapping.csv")
    parser.add_argument(
        "--molecule-cache-dir",
        default="data/external/chembl_cyp_raw_batches",
        help="Completed ChEMBL CYP/BSEP batch cache used to reuse exact molecule mappings.",
    )
    parser.add_argument("--cache-dir", default="data/external/chembl_hepatic_target_probe_cache")
    parser.add_argument("--output", default="reports/chembl_hepatic_target_panel_probe.json")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--min-interval", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=4)
    return parser.parse_args()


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


def chunks(values: list[str], size: int):
    for index in range(0, len(values), size):
        yield values[index:index + size]


def cache_file(cache_dir: Path, kind: str, values: list[str]) -> Path:
    digest = hashlib.sha256(",".join(values).encode()).hexdigest()[:16]
    return cache_dir / f"{kind}_{digest}.json"


def cached_molecule_by_key(session: requests.Session, key: str, cache_dir: Path, args: argparse.Namespace) -> list[dict]:
    """Look up one exact InChIKey.

    ChEMBL's ``__in`` structure filter intermittently responds with HTTP 500,
    even for short lists.  A hundred individual lookups is entirely adequate
    for this *coverage probe*, and has already proved reliable for the CYP and
    BSEP probes.  Caching each response makes retries/resumes deterministic.
    """
    path = cache_file(cache_dir, "molecule", [key])
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    payload = request_json(
        session,
        "molecule",
        {"molecule_structures__standard_inchi_key": key, "limit": 20},
        args,
    )
    rows = payload.get("molecules", [])
    path.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


def cached_molecules(session: requests.Session, keys: list[str], cache_dir: Path, args: argparse.Namespace) -> list[dict]:
    """Return molecule records for a small batch without using ChEMBL ``__in``."""
    return [
        molecule
        for key in keys
        for molecule in cached_molecule_by_key(session, key, cache_dir, args)
    ]


def molecules_from_completed_cache(cache_dir: Path) -> dict[str, set[str]]:
    """Reuse the successful full CYP/BSEP molecule lookups, if available.

    The CYP collector queried every unique benchmark InChIKey and stored the
    returned molecule list before collecting any CYP activity.  This gives this
    later modality exactly the same identity mapping without re-querying the
    currently unstable ChEMBL molecule-filter endpoint.
    """
    index: dict[str, set[str]] = {}
    if not cache_dir.exists():
        return index
    for path in sorted(cache_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for molecule in payload.get("molecules", []):
            key = (molecule.get("molecule_structures") or {}).get("standard_inchi_key")
            identifier = molecule.get("molecule_chembl_id")
            if key and identifier:
                index.setdefault(key, set()).add(identifier)
    return index


def all_activity_pages(session: requests.Session, molecule_ids: list[str], target_ids: list[str], args: argparse.Namespace) -> list[dict]:
    params = {"molecule_chembl_id__in": ",".join(molecule_ids), "target_chembl_id__in": ",".join(target_ids), "limit": 1000, "offset": 0}
    rows: list[dict] = []
    while True:
        payload = request_json(session, "activity", params, args)
        page = payload.get("activities", [])
        rows.extend(page)
        total = payload.get("page_meta", {}).get("total_count", len(rows))
        if len(rows) >= total or not page:
            return rows
        params["offset"] += params["limit"]


def cached_activities(session: requests.Session, molecule_ids: list[str], target_ids: list[str], cache_dir: Path, args: argparse.Namespace) -> list[dict]:
    path = cache_file(cache_dir, "activities", molecule_ids + target_ids)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = all_activity_pages(session, molecule_ids, target_ids, args)
    path.write_text(json.dumps(rows) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    args = parse_args()
    if args.sample_size < 1 or args.batch_size < 1:
        raise ValueError("--sample-size and --batch-size must be positive")
    mapping = pd.read_csv(project_path(args.mapping))
    eligible = mapping.loc[mapping["external_match_status"] == "unique_inchikey"].copy()
    if args.sample_size > len(eligible):
        raise ValueError(f"Requested sample size exceeds {len(eligible)} uniquely mappable compounds")
    sampled = eligible.sample(n=args.sample_size, random_state=args.seed).sort_values("mol_id")
    cache_dir, molecule_cache_dir, output_path = map(
        project_path, [args.cache_dir, args.molecule_cache_dir, args.output]
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    panel = {name: {**target, "target_type": "SINGLE PROTEIN", "organism": "Homo sapiens"} for name, target in TARGETS.items()}
    target_ids = [row["chembl_target_id"] for row in panel.values()]
    ids_by_key = molecules_from_completed_cache(molecule_cache_dir)
    used_completed_molecule_cache = bool(ids_by_key)
    print(
        f"Loaded {len(ids_by_key)} exact InChIKey mappings from "
        f"{molecule_cache_dir.relative_to(PROJECT_ROOT)} "
        f"(reuse={used_completed_molecule_cache})",
        flush=True,
    )
    activities: list[dict] = []
    keys = sampled["inchikey"].tolist()
    for batch_number, batch in enumerate(chunks(keys, args.batch_size), start=1):
        missing_keys = [key for key in batch if key not in ids_by_key]
        if missing_keys and not used_completed_molecule_cache:
            molecules = cached_molecules(session, missing_keys, cache_dir, args)
            for molecule in molecules:
                key = (molecule.get("molecule_structures") or {}).get("standard_inchi_key")
                identifier = molecule.get("molecule_chembl_id")
                if key and identifier:
                    ids_by_key.setdefault(key, set()).add(identifier)
        identifiers = sorted({identifier for key in batch for identifier in ids_by_key.get(key, set())})
        if identifiers:
            activities.extend(cached_activities(session, identifiers, target_ids, cache_dir, args))
        print(
            f"batch={batch_number} queried_keys={len(batch)} "
            f"chembl_molecules={len(identifiers)} activity_rows_so_far={len(activities)}",
            flush=True,
        )
    target_by_id = {row["chembl_target_id"]: name for name, row in panel.items()}
    activity_targets_by_molecule: dict[str, set[str]] = {}
    for activity in activities:
        molecule_id, target_id = activity.get("molecule_chembl_id"), activity.get("target_chembl_id")
        if molecule_id and target_id in target_by_id:
            activity_targets_by_molecule.setdefault(molecule_id, set()).add(target_by_id[target_id])
    per_target = {name: 0 for name in panel}
    matched_molecules, any_target = 0, 0
    for key in keys:
        identifiers = ids_by_key.get(key, set())
        if identifiers:
            matched_molecules += 1
        seen = set().union(*(activity_targets_by_molecule.get(identifier, set()) for identifier in identifiers))
        any_target += int(bool(seen))
        for target in seen:
            per_target[target] += 1
    report = {
        "source": "ChEMBL REST API", "api_root": API_ROOT, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_policy": "Fixed human hepatic target/off-target panel chosen before DILI labels; exact standard InChIKey molecule mapping.",
        "panel": panel, "sample_size": args.sample_size, "seed": args.seed,
        "molecule_mapping": {
            "completed_cache_dir": str(molecule_cache_dir.relative_to(PROJECT_ROOT)),
            "used_completed_cache": used_completed_molecule_cache,
            "unique_inchikeys_in_completed_cache": len(ids_by_key),
        },
        "coverage": {"chembl_molecule_matched": matched_molecules, "any_panel_activity": any_target, "per_target_compounds": per_target, "raw_activity_rows": len(activities)},
        "next_gate": "Proceed to full collector only if panel coverage is materially higher than sparse ToxCast assay coverage and target resolution is unique.",
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Wrote probe report: {output_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
