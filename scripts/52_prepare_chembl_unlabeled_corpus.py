"""Download and prepare an inductive, unlabeled ChEMBL SMILES corpus for SSL.

The source is the official ChEMBL 37 chemreps bulk release.  Molecules that
match *any* canonical structure in the DILI benchmark are excluded before
pretraining, including structures in outer test folds.  Thus the later DILI CV
is inductive with respect to the self-supervised corpus.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import shutil
import urllib.request
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHEMBL37_CHEMREPS = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_37_chemreps.txt.gz"


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=CHEMBL37_CHEMREPS)
    parser.add_argument("--raw", default="data/external/chembl37/chembl_37_chemreps.txt.gz")
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--output", default="data/external/chembl37/chembl37_unlabeled_inductive_200k.csv.gz")
    parser.add_argument("--manifest", default="data/external/chembl37/chembl37_unlabeled_inductive_200k.manifest.json")
    parser.add_argument("--max-molecules", type=int, default=200_000)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true", help="Download --raw from --url if it is absent.")
    return parser.parse_args()


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {url} ...", flush=True)
    with urllib.request.urlopen(url) as source, temporary.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)
    temporary.replace(path)


def canonical(text: str) -> str | None:
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def main() -> None:
    args = parse_args()
    if args.max_molecules < 1 or args.chunksize < 1:
        raise ValueError("--max-molecules and --chunksize must be positive")
    raw, output, manifest_path, benchmark_path = map(project_path, [args.raw, args.output, args.manifest, args.data])
    if not raw.exists():
        if not args.download:
            raise FileNotFoundError(f"{raw} does not exist. Re-run with --download or provide --raw.")
        download(args.url, raw)
    benchmark = pd.read_csv(benchmark_path, usecols=["canon"])
    excluded = set(benchmark.canon.astype(str))
    RDLogger.DisableLog("rdApp.warning")
    # Reservoir sampling gives an unbiased fixed-size corpus without storing all
    # ~3M ChEMBL rows in RAM.  Duplicates are eliminated before sampling.
    reservoir: list[str] = []
    seen: set[str] = set()
    rng = random.Random(args.seed)
    scanned = valid = excluded_count = duplicate = invalid = 0
    with gzip.open(raw, "rt", encoding="utf-8", errors="replace") as stream:
        reader = pd.read_csv(stream, sep="\t", chunksize=args.chunksize, dtype=str, low_memory=False)
        for chunk_number, chunk in enumerate(reader, start=1):
            smiles_column = next((name for name in ["canonical_smiles", "canonical_smiles".upper(), "smiles"] if name in chunk.columns), None)
            if smiles_column is None:
                raise ValueError(f"Could not find canonical_smiles in ChEMBL columns: {chunk.columns.tolist()}")
            for text in chunk[smiles_column].dropna().astype(str):
                scanned += 1
                value = canonical(text)
                if value is None:
                    invalid += 1
                    continue
                if value in excluded:
                    excluded_count += 1
                    continue
                if value in seen:
                    duplicate += 1
                    continue
                seen.add(value)
                valid += 1
                if len(reservoir) < args.max_molecules:
                    reservoir.append(value)
                else:
                    position = rng.randrange(valid)
                    if position < args.max_molecules:
                        reservoir[position] = value
            print(f"chunks={chunk_number} scanned={scanned} unique_inductive={valid} reservoir={len(reservoir)}", flush=True)
    # Sorting makes final content independent of reservoir order for a fixed raw
    # release/seed and makes it straightforward to hash/reuse.
    result = pd.DataFrame({"canon": sorted(reservoir)})
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, compression="gzip")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest = {"source": "ChEMBL 37 official chemreps bulk release", "url": args.url, "raw": str(raw.relative_to(PROJECT_ROOT)), "benchmark_excluded": str(benchmark_path.relative_to(PROJECT_ROOT)), "policy": "Canonicalize ChEMBL structures, remove every canonical DILI benchmark structure, deduplicate, then deterministic reservoir sample.", "rows_scanned_with_smiles": scanned, "unique_inductive_valid": valid, "invalid_smiles": invalid, "excluded_benchmark_overlap": excluded_count, "duplicates": duplicate, "output": str(output.relative_to(PROJECT_ROOT)), "output_rows": len(result), "output_sha256": digest, "seed": args.seed}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
