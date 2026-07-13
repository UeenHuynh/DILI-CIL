"""Create a fixed ToxCast high-content hepatic-stress endpoint catalogue.

The panel is restricted before reading any DILI label to the ten phenotypic
measurements from the EPA APR_HepG2 assay at 1, 24, and 72 hours: cell-cycle
arrest, cell loss, microtubule/cytoskeleton, mitochondrial mass and membrane
potential, mitotic arrest, nuclear size, phospho-H2AX, p53, and stress kinase.
It is intentionally narrower than every HepG2 assay in ToxCast, which would
mix hundreds of unrelated receptor/transcription reporter endpoints.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ASSAYS = {"APR_HepG2_1hr", "APR_HepG2_24hr", "APR_HepG2_72hr"}
EXPECTED_ENDPOINTS_PER_TIMEPOINT = 10


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/external/toxcast_v43/assay_annotations_invitrodb_v4_3_AUG2024.xlsx")
    parser.add_argument("--output", default="data/external/toxcast_apr_hepg2_stress_endpoint_catalog.csv")
    parser.add_argument("--report", default="reports/toxcast_apr_hepg2_catalog_qc.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotation_path, output_path, report_path = map(project_path, [args.annotations, args.output, args.report])
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing official ToxCast annotation workbook: {annotation_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.read_excel(annotation_path, sheet_name="annotations_combined")
    required = {"aeid", "assay_name", "organism", "tissue", "cell_short_name", "export_ready", "data_usability", "assay_component_endpoint_name"}
    if not required.issubset(table.columns):
        raise ValueError(f"Annotation workbook misses columns: {sorted(required - set(table.columns))}")
    selected = table.loc[
        table["assay_name"].isin(EXPECTED_ASSAYS)
        & table["organism"].astype(str).str.lower().eq("human")
        & table["tissue"].astype(str).str.lower().eq("liver")
        & table["cell_short_name"].astype(str).str.lower().eq("hepg2")
        & table["export_ready"].eq(1)
        & table["data_usability"].eq(1)
    ].copy()
    if selected["aeid"].duplicated().any():
        raise ValueError("APR HepG2 endpoint catalogue has duplicated aeid")
    counts = selected.groupby("assay_name")["aeid"].nunique().to_dict()
    if set(counts) != EXPECTED_ASSAYS or set(counts.values()) != {EXPECTED_ENDPOINTS_PER_TIMEPOINT}:
        raise ValueError(f"Unexpected APR HepG2 endpoint count by timepoint: {counts}")
    keep = [column for column in [
        "aeid", "assay_component_endpoint_name", "assay_name", "organism", "tissue", "cell_short_name",
        "timepoint_hr", "signal_direction", "cell_viability_assay", "data_usability",
    ] if column in selected.columns]
    catalog = selected[keep].sort_values("aeid")
    catalog.to_csv(output_path, index=False)
    report = {
        "source": "EPA ToxCast invitrodb v4.3 assay_annotations_invitrodb_v4_3_AUG2024.xlsx",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_policy": "Fixed APR_HepG2 high-content phenotypic endpoints at 1/24/72 h; human liver/HepG2; export_ready=1; data_usability=1; no DILI label used.",
        "assays": sorted(EXPECTED_ASSAYS),
        "endpoint_count": int(len(catalog)),
        "endpoint_count_by_assay": {str(key): int(value) for key, value in counts.items()},
        "output": str(output_path.relative_to(PROJECT_ROOT)),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote endpoint catalogue ({len(catalog)} endpoints): {output_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
