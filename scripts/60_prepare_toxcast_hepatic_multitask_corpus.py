"""Create a non-DILI ToxCast hepatic/mitochondrial multi-task corpus.

The source is EPA invitrodb v4.3 ``mc5-6`` winning-model rows.  We retain
APR-HepG2 stress and mitochondrial endpoints, map DSSTox substances to SMILES,
then exclude *every* molecule in the complete merged DILI benchmark (2,080
rows, before the vLess/Ambiguous filter).  Thus the resulting pretraining
corpus cannot contain an outer DILI test molecule.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


ROOT = Path(__file__).resolve().parents[1]


def path(value: str) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else ROOT / value_path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toxcast-archive", default="data/external/toxcast_v43/INVITRODB_SUMMARY.zip")
    parser.add_argument("--dsstox-archive", default="data/external/toxcast_v43/DSSTox_CCD_dump_12092025_CSVs.zip")
    parser.add_argument("--mito-catalog", default="data/external/toxcast_v43_mito_endpoint_catalog.csv")
    parser.add_argument("--apr-catalog", default="data/external/toxcast_apr_hepg2_stress_endpoint_catalog.csv")
    parser.add_argument("--all-dili", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--output", default="features/toxcast_hepatic_multitask_pretrain.npz")
    parser.add_argument("--manifest", default="reports/toxcast_hepatic_multitask_pretrain_manifest.json")
    parser.add_argument("--min-task-observed", type=int, default=500)
    parser.add_argument("--min-task-positives", type=int, default=50)
    parser.add_argument("--max-compounds", type=int, default=0, help="Optional deterministic cap; 0 retains all eligible compounds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress-every", type=int, default=2_000_000)
    return parser.parse_args()


def clean(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "na", "nan", "none", "null"} else text


def canonical(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True) if molecule is not None else None


def members(archive: zipfile.ZipFile) -> list[str]:
    return [item for item in archive.namelist() if item.lower().endswith(".csv")]


def mc5_member(archive: zipfile.ZipFile) -> str:
    found = [item for item in members(archive) if "mc5" in item.lower() and "winning_model" in item.lower()]
    if len(found) != 1:
        raise ValueError(f"Could not uniquely identify mc5-6 winning-model CSV: {found}")
    return found[0]


def selected_assays(mito_catalog: Path, apr_catalog: Path) -> dict[str, str]:
    catalog = pd.concat((pd.read_csv(mito_catalog), pd.read_csv(apr_catalog)), ignore_index=True).drop_duplicates("aeid")
    needed = {"aeid", "assay_component_endpoint_name"}
    if not needed.issubset(catalog.columns):
        raise ValueError(f"Catalogs must have {sorted(needed)}")
    return {
        str(int(row.aeid)): re.sub(r"[^a-z0-9]+", "_", str(row.assay_component_endpoint_name).lower()).strip("_")
        for row in catalog.itertuples(index=False)
    }


def scan_assays(archive_path: Path, wanted: dict[str, str], progress_every: int) -> tuple[dict[str, dict[str, int]], int]:
    values: dict[str, dict[str, int]] = defaultdict(dict)
    scanned = 0
    with zipfile.ZipFile(archive_path) as archive:
        member = mc5_member(archive)
        with archive.open(member) as binary:
            reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
            required = {"dsstox_substance_id", "aeid", "hitc"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError(f"{member} misses expected columns {sorted(required)}")
            for scanned, row in enumerate(reader, start=1):
                assay = clean(row.get("aeid"))
                dtxsid = clean(row.get("dsstox_substance_id"))
                if assay in wanted and dtxsid:
                    try:
                        hit = int(float(clean(row.get("hitc")) or 0) > 0)
                    except ValueError:
                        hit = 0
                    # Multiple substance rows are conservatively collapsed: any active call is active.
                    values[dtxsid][assay] = max(values[dtxsid].get(assay, 0), hit)
                if progress_every and scanned % progress_every == 0:
                    print(f"ToxCast rows scanned={scanned:,}; substances retained={len(values):,}", flush=True)
    return values, scanned


def dsstox_smiles(archive_path: Path, wanted: set[str], progress_every: int) -> dict[str, str]:
    found: dict[str, str] = {}
    with zipfile.ZipFile(archive_path) as archive:
        def shard_order(item: str) -> int:
            match = re.search(r"DSSToxCCDdump(\d*)\.csv$", item, re.I)
            return int(match.group(1) or 0) if match else 999999
        csv_members = sorted(members(archive), key=shard_order)
        for number, member in enumerate(csv_members, start=1):
            with archive.open(member) as binary:
                reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
                if not {"DTXSID", "SMILES"}.issubset(set(reader.fieldnames or [])):
                    continue
                for row_number, row in enumerate(reader, start=1):
                    dtxsid = clean(row.get("DTXSID"))
                    if dtxsid in wanted and dtxsid not in found:
                        value = canonical(clean(row.get("SMILES")))
                        if value:
                            found[dtxsid] = value
                    if progress_every and row_number % progress_every == 0:
                        print(f"DSSTox shard={number}/{len(csv_members)} rows={row_number:,}; mapped={len(found):,}/{len(wanted):,}", flush=True)
            print(f"Finished DSSTox shard={number}/{len(csv_members)}; mapped={len(found):,}/{len(wanted):,}", flush=True)
    return found


def main() -> None:
    args = arguments(); RDLogger.DisableLog("rdApp.warning")
    assays = selected_assays(path(args.mito_catalog), path(args.apr_catalog))
    hits, scanned = scan_assays(path(args.toxcast_archive), assays, args.progress_every)
    smiles = dsstox_smiles(path(args.dsstox_archive), set(hits), args.progress_every)
    all_dili = pd.read_csv(path(args.all_dili), usecols=["canon"])
    excluded = set(all_dili.canon.dropna().astype(str))
    rows = [(dtxsid, smiles[dtxsid]) for dtxsid in hits if dtxsid in smiles and smiles[dtxsid] not in excluded]
    rows.sort(key=lambda item: item[0])
    task_ids = sorted(assays)
    matrix = np.asarray([[hits[dtxsid].get(aeid, -1) for aeid in task_ids] for dtxsid, _ in rows], dtype=np.int8)
    observed = matrix >= 0
    task_keep = (observed.sum(axis=0) >= args.min_task_observed) & ((matrix * observed).sum(axis=0) >= args.min_task_positives) & (((1 - matrix) * observed).sum(axis=0) >= args.min_task_positives)
    matrix, observed = matrix[:, task_keep], observed[:, task_keep]
    task_names = np.asarray([assays[aeid] for aeid, keep in zip(task_ids, task_keep) if keep], dtype=str)
    if matrix.shape[1] == 0:
        raise ValueError("No tasks pass the observed/positive/negative thresholds; lower thresholds only after inspecting the source")
    if args.max_compounds and len(rows) > args.max_compounds:
        generator = np.random.default_rng(args.seed); selected = np.sort(generator.choice(len(rows), size=args.max_compounds, replace=False)); rows, matrix, observed = [rows[index] for index in selected], matrix[selected], observed[selected]
    output, manifest = path(args.output), path(args.manifest); output.parent.mkdir(parents=True, exist_ok=True); manifest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, dtxsid=np.asarray([item[0] for item in rows], dtype=str), canon=np.asarray([item[1] for item in rows], dtype=str), labels=matrix.astype(np.int8), observed=observed.astype(np.uint8), tasks=task_names)
    information = {"source": "EPA invitrodb v4.3 mc5-6 winning model fits + DSSTox CCD dump", "source_rows_scanned": scanned, "selected_endpoint_count_before_filtering": len(assays), "tasks_retained": task_names.tolist(), "n_non_dili_compounds": len(rows), "label_shape": list(matrix.shape), "all_merged_dili_compounds_excluded": len(excluded), "task_observed": observed.sum(axis=0).astype(int).tolist(), "task_positives": (matrix * observed).sum(axis=0).astype(int).tolist(), "note": "DILI exclusion is by canonical SMILES against all 2,080 merged benchmark rows, before the vLess/Ambiguous filter."}
    manifest.write_text(json.dumps(information, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(information, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
