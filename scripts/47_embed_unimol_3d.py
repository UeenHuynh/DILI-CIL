"""Create frozen Uni-Mol 3D CLS embeddings for the filtered DILI benchmark.

Uni-Mol creates an RDKit/MMFF conformer from each input SMILES and passes atom
types, coordinates, pairwise distances, and graph edges through its chemical
pretrained 3D encoder.  It is therefore a different structural representation
from the 2D PaDEL, Morgan/MACCS, Mol2vec, and SMILES-language-model features in
this repository.  The encoder never receives a DILI label.

The first execution downloads the official pretrained Uni-Mol weights through
``unimol-tools``.  Downstream supervised preprocessing and fusion must be fit
only from the training partition.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--output", default="features/unimol_v1_allh_3d_embeddings.npz")
    parser.add_argument("--metadata", default="features/unimol_v1_allh_3d_embeddings.metadata.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--remove-hs", action="store_true", help="Use the no-hydrogen model instead of the default all-hydrogen model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    try:
        from unimol_tools import UniMolRepr
    except ImportError as error:
        raise RuntimeError(
            "Missing Uni-Mol. In the dili-cil environment run: "
            "python -m pip install --upgrade unimol-tools huggingface_hub"
        ) from error

    data_path = project_path(args.data)
    dataframe = pd.read_csv(data_path, usecols=["mol_id", "canon"])
    if dataframe["mol_id"].duplicated().any() or dataframe["canon"].isna().any():
        raise ValueError("Input requires unique mol_id and non-null canon")
    smiles = dataframe["canon"].astype(str).tolist()
    print(
        f"Loading chemical-pretrained Uni-Mol 3D ({'no-H' if args.remove_hs else 'all-H'}); "
        f"embedding {len(smiles)} molecules...",
        flush=True,
    )
    # Leaving pretrained paths unset requests the official weights.  UniMolRepr
    # creates conformers internally from SMILES using RDKit/MMFF.
    encoder = UniMolRepr(data_type="molecule", remove_hs=args.remove_hs)
    batches: list[np.ndarray] = []
    for start in range(0, len(smiles), args.batch_size):
        batch = smiles[start:start + args.batch_size]
        result = encoder.get_repr(batch, return_atomic_reprs=False)
        # unimol-tools 0.1.6 returns a list of CLS vectors, whereas older
        # releases returned {"cls_repr": ...}.  Preserve compatibility with
        # both official API shapes.
        if isinstance(result, dict):
            if "cls_repr" not in result:
                raise RuntimeError("UniMolRepr result dictionary did not contain cls_repr")
            result = result["cls_repr"]
        values = np.asarray(result, dtype=np.float32)
        if values.ndim != 2 or len(values) != len(batch):
            raise RuntimeError(f"Unexpected Uni-Mol embedding shape for batch: {values.shape}")
        batches.append(values)
        print(f"embedded {min(start + len(batch), len(smiles))}/{len(smiles)} molecules", flush=True)
    embeddings = np.concatenate(batches, axis=0)
    output_path, metadata_path = project_path(args.output), project_path(args.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, mol_id=dataframe["mol_id"].to_numpy(dtype=str), embeddings=embeddings)
    metadata = {
        "model": "Uni-Mol v1 chemical-pretrained 3D encoder",
        "library": "unimol-tools",
        "library_version": importlib.metadata.version("unimol-tools"),
        "remove_hs": bool(args.remove_hs),
        "pooling": "pretrained CLS representation",
        "conformer_policy": "generated internally by unimol-tools from input SMILES (RDKit/MMFF)",
        "embedding_shape": list(embeddings.shape),
        "input": str(data_path.relative_to(PROJECT_ROOT)),
        "input_sha256": sha256(data_path),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote embeddings: {output_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
