"""Inspect a local EPA ToxCast/invitrodb v4.3 download before feature creation.

This is deliberately a preflight, not a model-training script.  It inventories
the downloaded files and derives a fixed mitochondrial endpoint catalogue from
the official assay-annotation workbook.  That catalogue is label-independent
and is the audit trail used by the later activity-table collector.

Expected workflow:
  1. Download/unzip official invitrodb v4.3 summary files into data/external/toxcast_v43/.
  2. Run this script.
  3. Inspect reports/toxcast_v43_preflight.json and the endpoint catalogue.
  4. Only then build molecule-level features from the identified activity table.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Use endpoint names with an unambiguous mitochondrial meaning.  A loose search
# would falsely include ``MitoticArrest`` and MMP matrix-metalloproteinase assays.
# The terms below are fixed before any DILI label is read and can be audited in
# the generated catalogue.
MITO_PATTERN = re.compile(
    r"mitomass|mitomembpot|tox21_mmp_(?:fitc|rhodamine|ratio)$|ccte_simmons_mito_",
    re.IGNORECASE,
)
TABULAR_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xls"}
SCHEMA_HINTS = {
    "chemical_identifier": {"dtxsid", "chid", "casrn", "inchi_key", "inchikey"},
    "endpoint_identifier": {"aeid", "acid", "aid", "assay_component_endpoint_id"},
    "activity_or_potency": {"hitc", "modl_ga", "modl_acc", "modl_top", "ac50", "potency"},
}


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/external/toxcast_v43")
    parser.add_argument(
        "--annotation-file",
        default=None,
        help="Official assay-annotations xlsx; default: find it under --input-dir.",
    )
    parser.add_argument("--output-catalog", default="data/external/toxcast_v43_mito_endpoint_catalog.csv")
    parser.add_argument("--report", default="reports/toxcast_v43_preflight.json")
    return parser.parse_args()


def file_record(path: Path, root: Path) -> dict:
    return {
        "path": str(path.relative_to(root)),
        "suffix": path.suffix.lower(),
        "bytes": path.stat().st_size,
    }


def csv_columns(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(8192)
    dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
    return [str(column) for column in pd.read_csv(path, sep=dialect.delimiter, nrows=0, encoding="utf-8-sig").columns]


def tabular_schema(path: Path) -> dict:
    try:
        if path.suffix.lower() in {".xlsx", ".xls"}:
            workbook = pd.ExcelFile(path)
            sheets = {sheet: [str(column) for column in pd.read_excel(path, sheet_name=sheet, nrows=0).columns] for sheet in workbook.sheet_names}
            columns = sorted({column for values in sheets.values() for column in values})
            return {"sheets": sheets, "columns": columns}
        return {"columns": csv_columns(path)}
    except (OSError, UnicodeError, csv.Error, ValueError, pd.errors.ParserError) as error:
        return {"read_error": str(error)}


def hints(columns: list[str]) -> dict[str, list[str]]:
    normalized = {column.lower().strip(): column for column in columns}
    return {name: [normalized[key] for key in sorted(expected & normalized.keys())] for name, expected in SCHEMA_HINTS.items()}


def find_annotation_file(root: Path) -> Path | None:
    candidates = [path for path in root.rglob("*") if path.is_file() and "assay_annotation" in path.name.lower()]
    return sorted(candidates, key=lambda item: item.stat().st_size, reverse=True)[0] if candidates else None


def mitochondrial_catalog(annotation_path: Path) -> pd.DataFrame:
    workbook = pd.ExcelFile(annotation_path)
    if "annotations_combined" not in workbook.sheet_names:
        raise ValueError(f"{annotation_path.name} has no annotations_combined sheet")
    table = pd.read_excel(annotation_path, sheet_name="annotations_combined")
    required = {"aeid", "assay_component_endpoint_name"}
    if not required.issubset(table.columns):
        raise ValueError(f"Annotation workbook misses required columns: {sorted(required - set(table.columns))}")
    selected = table.loc[table["assay_component_endpoint_name"].fillna("").astype(str).str.contains(MITO_PATTERN)].copy()
    selected["mito_match_fields"] = "assay_component_endpoint_name"
    keep = [column for column in [
        "aeid", "assay_component_endpoint_name", "assay_name", "organism", "tissue", "cell_short_name",
        "timepoint_hr", "signal_direction", "cell_viability_assay", "data_usability", "mito_match_fields",
    ] if column in selected.columns]
    return selected[keep].drop_duplicates("aeid").sort_values("aeid")


def main() -> None:
    args = parse_args()
    root = project_path(args.input_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"{root} does not exist. Download and unzip the official ToxCast v4.3 summary files there first."
        )
    output_catalog, report_path = map(project_path, [args.output_catalog, args.report])
    output_catalog.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    files = [path for path in root.rglob("*") if path.is_file()]
    records = [file_record(path, root) for path in sorted(files)]
    schemas = []
    archives = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix in TABULAR_SUFFIXES:
            schema = tabular_schema(path)
            columns = schema.get("columns", [])
            schemas.append({"path": str(path.relative_to(root)), **schema, "schema_hints": hints(columns)})
        elif suffix == ".zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    archives.append({"path": str(path.relative_to(root)), "members": archive.namelist()[:2000]})
            except zipfile.BadZipFile as error:
                archives.append({"path": str(path.relative_to(root)), "read_error": str(error)})

    annotation_path = project_path(args.annotation_file) if args.annotation_file else find_annotation_file(root)
    catalog = pd.DataFrame()
    annotation_status = "not_found"
    if annotation_path:
        catalog = mitochondrial_catalog(annotation_path)
        catalog.to_csv(output_catalog, index=False)
        annotation_status = "parsed"

    activity_candidates = [
        item["path"] for item in schemas
        if set(item["schema_hints"]["endpoint_identifier"]) and set(item["schema_hints"]["chemical_identifier"])
    ]
    report = {
        "source": "EPA ToxCast / invitrodb v4.3 local download",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": display_path(root),
        "file_count": len(files),
        "files": records,
        "tabular_schemas": schemas,
        "zip_archives": archives,
        "annotation": {
            "status": annotation_status,
            "path": display_path(annotation_path) if annotation_path else None,
            "mitochondrial_endpoint_count": int(len(catalog)),
            "catalog": display_path(output_catalog) if not catalog.empty else None,
        },
        "activity_table_candidates": activity_candidates,
        "next_step": "Use a candidate containing chemical ID + aeid + potency/hit values; map to benchmark only by a documented identifier and preserve unmeasured assays as missing.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote preflight report: {display_path(report_path)}")
    if annotation_status == "parsed":
        print(f"Wrote mitochondrial endpoint catalog ({len(catalog)} endpoints): {display_path(output_catalog)}")
    else:
        print("No assay annotation workbook found; catalog was not created.")
    print(f"Activity-table candidates: {activity_candidates}")


if __name__ == "__main__":
    main()
