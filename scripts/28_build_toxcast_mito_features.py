"""Build leakage-audited mitochondrial ToxCast features for the frozen DILI benchmark.

The script streams the EPA invitrodb v4.3 ``mc5-6`` CSV inside its summary
archive.  Benchmark compounds are mapped only by an *exact full InChIKey* to
the public DSSTox DTXSID table.  Ambiguous/no-structure matches are retained as
missing evidence, never treated as an inactive assay result.

Run after scripts/27_toxcast_mito_preflight.py and after placing the public
DSSTox CCD CSV archive beside the ToxCast summary archive.  This collector does
not read a DILI label when selecting endpoints or mapping identities.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MISSING_VALUES = {"", "na", "nan", "none", "null"}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def normalize_column(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def clean(value: object) -> str | None:
    if value is None:
        return None
    result = str(value).strip()
    return None if result.lower() in MISSING_VALUES else result


def number(value: object) -> float:
    item = clean(value)
    if item is None:
        return float("nan")
    try:
        return float(item)
    except ValueError:
        return float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", default="data/external/compound_mapping.csv")
    parser.add_argument("--catalog", default="data/external/toxcast_v43_mito_endpoint_catalog.csv")
    parser.add_argument(
        "--toxcast-archive",
        default="data/external/toxcast_v43/INVITRODB_SUMMARY.zip",
        help="Official invitrodb v4.3 summary ZIP containing mc5-6 CSV.",
    )
    parser.add_argument(
        "--dsstox-archive",
        default="data/external/toxcast_v43/DSSTox_CCD_dump_12092025_CSVs.zip",
        help="Official public DSSTox CCD CSV ZIP with InChIKey and DTXSID fields.",
    )
    parser.add_argument("--toxcast-member", default=None, help="Override mc5-6 CSV member name in --toxcast-archive.")
    parser.add_argument("--dsstox-member", default=None, help="Override identifier CSV member name in --dsstox-archive.")
    parser.add_argument("--output", default="features/external_toxcast_mito_features.csv")
    parser.add_argument("--raw-output", default="data/external/toxcast_mito_mc5_rows.csv")
    parser.add_argument("--identity-output", default="data/external/toxcast_mito_identity_mapping.csv")
    parser.add_argument("--report", default="reports/toxcast_mito_collection_qc.json")
    parser.add_argument("--progress-every", type=int, default=1_000_000)
    return parser.parse_args()


def zip_csv_members(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        return [item.filename for item in archive.infolist() if not item.is_dir() and item.filename.lower().endswith(".csv")]


def choose_toxcast_member(path: Path, override: str | None) -> str:
    members = zip_csv_members(path)
    if override:
        if override not in members:
            raise ValueError(f"--toxcast-member {override!r} is not a CSV member in {path.name}")
        return override
    matches = [member for member in members if "mc5" in member.lower() and "winning_model" in member.lower()]
    if len(matches) != 1:
        raise ValueError(f"Could not uniquely find mc5-6 winning-model CSV in {path.name}: {matches}")
    return matches[0]


def header(path: Path, member: str) -> list[str]:
    with zipfile.ZipFile(path) as archive, archive.open(member) as binary:
        reader = csv.reader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
        return next(reader)


def choose_dsstox_members(path: Path, override: str | None) -> list[str]:
    members = zip_csv_members(path)
    if override:
        if override not in members:
            raise ValueError(f"--dsstox-member {override!r} is not a CSV member in {path.name}")
        return [override]
    candidates = []
    for member in members:
        columns = {normalize_column(value) for value in header(path, member)}
        has_dtxsid = "dtxsid" in columns or "dsstoxsubstanceid" in columns
        has_inchikey = "inchikey" in columns or "standardinchikey" in columns
        if has_dtxsid and has_inchikey:
            candidates.append(member)
    if not candidates:
        raise ValueError(
            "Could not find a DSSTox identifier CSV containing DTXSID and InChIKey. "
            "Use --dsstox-member after inspecting the archive."
        )
    # The public CCD dump is sharded (DSSToxCCDdump.csv, DSSToxCCDdump1.csv,
    # ...).  All shards must be scanned because a benchmark InChIKey can occur
    # in any one of them.
    def shard_number(item: str) -> int:
        match = re.search(r"dsstoxccddump(\d*)\.csv$", item, flags=re.IGNORECASE)
        return int(match.group(1) or 0) if match else 10**9

    return sorted(candidates, key=shard_number)


def field(row: dict[str, str], *expected: str) -> str | None:
    normalized = {normalize_column(key): value for key, value in row.items()}
    for name in expected:
        if name in normalized:
            return clean(normalized[name])
    return None


def map_dsstox_inchikeys(path: Path, members: list[str], wanted: set[str], progress_every: int) -> dict[str, set[str]]:
    matches: dict[str, set[str]] = defaultdict(set)
    total_rows = 0
    with zipfile.ZipFile(path) as archive:
        for member_index, member in enumerate(members, start=1):
            with archive.open(member) as binary:
                reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
                for index, row in enumerate(reader, start=1):
                    inchikey = field(row, "inchikey", "standardinchikey")
                    dtxsid = field(row, "dtxsid", "dsstoxsubstanceid")
                    if inchikey in wanted and dtxsid:
                        matches[inchikey].add(dtxsid)
                    if progress_every and index % progress_every == 0:
                        print(
                            f"DSSTox shard={member_index}/{len(members)} rows={index:,}; "
                            f"matched InChIKeys={len(matches):,}", flush=True,
                        )
                total_rows += index if "index" in locals() else 0
            print(f"Finished DSSTox shard={member_index}/{len(members)}; cumulative rows={total_rows:,}", flush=True)
    return matches


def stream_toxcast(
    path: Path,
    member: str,
    selected_dtxsids: set[str],
    selected_aeids: set[str],
    progress_every: int,
) -> tuple[list[dict[str, str]], int]:
    retained: list[dict[str, str]] = []
    scanned = 0
    with zipfile.ZipFile(path) as archive, archive.open(member) as binary:
        reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
        required = {"dsstoxsubstanceid", "aeid", "hitc", "ac50", "concunit"}
        available = {normalize_column(name) for name in (reader.fieldnames or [])}
        if not required.issubset(available):
            raise ValueError(f"ToxCast member misses columns: {sorted(required - available)}")
        for scanned, row in enumerate(reader, start=1):
            dtxsid = field(row, "dsstoxsubstanceid")
            aeid = field(row, "aeid")
            if dtxsid in selected_dtxsids and aeid in selected_aeids:
                retained.append({
                    "dtxsid": dtxsid,
                    "aeid": aeid,
                    "aenm": field(row, "aenm") or "",
                    "hitc": field(row, "hitc") or "",
                    "fitc": field(row, "fitc") or "",
                    "ac50": field(row, "ac50") or "",
                    "conc_unit": field(row, "concunit") or "",
                    "resp_unit": field(row, "respunit") or "",
                })
            if progress_every and scanned % progress_every == 0:
                print(f"ToxCast rows scanned={scanned:,}; retained mitochondrial rows={len(retained):,}", flush=True)
    return retained, scanned


def build_identity_table(mapping: pd.DataFrame, matches: dict[str, set[str]]) -> pd.DataFrame:
    records = []
    for row in mapping.to_dict("records"):
        inchikey = clean(row.get("inchikey"))
        candidates = sorted(matches.get(inchikey, set())) if inchikey else []
        if row.get("external_match_status") != "unique_inchikey":
            status = "benchmark_identity_not_unique"
        elif not candidates:
            status = "no_dsstox_match"
        elif len(candidates) > 1:
            status = "ambiguous_dsstox_match"
        else:
            status = "matched"
        records.append({
            "mol_id": row["mol_id"], "inchikey": inchikey, "toxcast_identity_status": status,
            "dtxsid": candidates[0] if status == "matched" else None,
            "dtxsid_candidate_count": len(candidates), "dtxsid_candidates": ";".join(candidates),
        })
    return pd.DataFrame(records)


def finite(values: list[float]) -> list[float]:
    return [value for value in values if np.isfinite(value)]


def build_features(identity: pd.DataFrame, catalog: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    rows_by_dtxsid: dict[str, list[dict]] = defaultdict(list)
    for row in raw.to_dict("records"):
        rows_by_dtxsid[row["dtxsid"]].append(row)
    endpoint_names = {
        str(row.aeid): re.sub(r"[^a-z0-9]+", "_", str(row.assay_component_endpoint_name).lower()).strip("_")
        for row in catalog.itertuples(index=False)
    }
    feature_rows = []
    for identity_row in identity.to_dict("records"):
        records = rows_by_dtxsid.get(identity_row.get("dtxsid"), []) if identity_row["toxcast_identity_status"] == "matched" else []
        output = {
            "mol_id": identity_row["mol_id"], "dtxsid": identity_row.get("dtxsid"),
            "toxcast_identity_status": identity_row["toxcast_identity_status"],
            "toxcast_mito_identity_matched": int(identity_row["toxcast_identity_status"] == "matched"),
        }
        tested_count, hit_count, all_ac50, all_pac50 = 0, 0, [], []
        for aeid, name in endpoint_names.items():
            endpoint = [record for record in records if str(record["aeid"]) == aeid]
            tested = int(bool(endpoint))
            hits = finite([number(record["hitc"]) for record in endpoint])
            ac50 = [
                number(record["ac50"]) for record in endpoint
                if clean(record["conc_unit"]) and clean(record["conc_unit"]).lower() == "um"
            ]
            ac50 = [value for value in ac50 if value > 0 and np.isfinite(value)]
            pac50 = [-math.log10(value * 1e-6) for value in ac50]
            output[f"toxcast_{name}_tested"] = tested
            output[f"toxcast_{name}_hit"] = max(hits) if hits else np.nan
            output[f"toxcast_{name}_ac50_um"] = min(ac50) if ac50 else np.nan
            output[f"toxcast_{name}_pac50"] = max(pac50) if pac50 else np.nan
            tested_count += tested
            hit_count += int(max(hits) > 0) if hits else 0
            all_ac50.extend(ac50)
            all_pac50.extend(pac50)
        output.update({
            "toxcast_mito_endpoint_tested_count": tested_count,
            "toxcast_mito_endpoint_hit_count": hit_count,
            "toxcast_mito_any_hit": int(hit_count > 0) if tested_count else np.nan,
            "toxcast_mito_min_ac50_um": min(all_ac50) if all_ac50 else np.nan,
            "toxcast_mito_max_pac50": max(all_pac50) if all_pac50 else np.nan,
            "toxcast_mito_missing": int(tested_count == 0),
        })
        feature_rows.append(output)
    return pd.DataFrame(feature_rows)


def main() -> None:
    args = parse_args()
    if args.progress_every < 0:
        raise ValueError("--progress-every must be non-negative")
    mapping_path, catalog_path, toxcast_path, dsstox_path = map(
        project_path, [args.mapping, args.catalog, args.toxcast_archive, args.dsstox_archive]
    )
    for path in [mapping_path, catalog_path, toxcast_path, dsstox_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Required input is missing: {path}")
    output_path, raw_path, identity_path, report_path = map(
        project_path, [args.output, args.raw_output, args.identity_output, args.report]
    )
    for path in [output_path, raw_path, identity_path, report_path]:
        path.parent.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(mapping_path)
    catalog = pd.read_csv(catalog_path)
    required_mapping = {"mol_id", "inchikey", "external_match_status"}
    required_catalog = {"aeid", "assay_component_endpoint_name"}
    if not required_mapping.issubset(mapping) or mapping["mol_id"].duplicated().any():
        raise ValueError("Mapping must contain unique mol_id, inchikey, and external_match_status")
    if not required_catalog.issubset(catalog) or catalog["aeid"].duplicated().any():
        raise ValueError("Catalog must contain unique aeid and assay_component_endpoint_name")
    selected_aeids = set(catalog["aeid"].astype(str))
    wanted_inchikeys = set(mapping.loc[mapping["external_match_status"] == "unique_inchikey", "inchikey"].dropna().astype(str))

    toxcast_member = choose_toxcast_member(toxcast_path, args.toxcast_member)
    dsstox_members = choose_dsstox_members(dsstox_path, args.dsstox_member)
    print(f"ToxCast activity member: {toxcast_member}")
    print(f"DSSTox identity members ({len(dsstox_members)}): {dsstox_members}")
    dsstox_matches = map_dsstox_inchikeys(dsstox_path, dsstox_members, wanted_inchikeys, args.progress_every)
    identity = build_identity_table(mapping, dsstox_matches)
    selected_dtxsids = set(identity.loc[identity["toxcast_identity_status"] == "matched", "dtxsid"])
    raw_rows, scanned_rows = stream_toxcast(toxcast_path, toxcast_member, selected_dtxsids, selected_aeids, args.progress_every)
    raw = pd.DataFrame(raw_rows, columns=["dtxsid", "aeid", "aenm", "hitc", "fitc", "ac50", "conc_unit", "resp_unit"])
    features = build_features(identity, catalog, raw)
    identity.to_csv(identity_path, index=False)
    raw.to_csv(raw_path, index=False)
    features.to_csv(output_path, index=False)

    report = {
        "source": "EPA ToxCast invitrodb v4.3 mc5-6 winning model fits + DSSTox CCD public identity table",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "toxcast_archive": display_path(toxcast_path), "toxcast_member": toxcast_member,
        "dsstox_archive": display_path(dsstox_path), "dsstox_members": dsstox_members,
        "selected_mitochondrial_aeids": sorted(selected_aeids, key=int),
        "benchmark_rows": int(len(mapping)), "benchmark_unique_inchikey_queried": int(len(wanted_inchikeys)),
        "identity_status_counts": {str(key): int(value) for key, value in identity["toxcast_identity_status"].value_counts().items()},
        "toxcast_rows_scanned": int(scanned_rows), "mitochondrial_activity_rows_retained": int(len(raw)),
        "feature_coverage": {
            "identity_matched": int(features["toxcast_mito_identity_matched"].sum()),
            "any_endpoint_tested": int((features["toxcast_mito_endpoint_tested_count"] > 0).sum()),
            "any_endpoint_hit": int((features["toxcast_mito_any_hit"] == 1).sum()),
        },
        "missingness_policy": "No DSSTox match and no ToxCast test remain missing; a test with hitc=0 is retained as a measured inactive assay.",
        "leakage_policy": "Endpoints are fixed from official assay annotations before DILI labels are read; DILI labels are not used in mapping or feature construction.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote identity map: {display_path(identity_path)}")
    print(f"Wrote raw mitochondrial rows: {display_path(raw_path)}")
    print(f"Wrote features: {display_path(output_path)}")
    print(f"Wrote QC report: {display_path(report_path)}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
