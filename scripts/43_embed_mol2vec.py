"""Create pretrained Mol2vec mean and sum embeddings for the filtered DILI data.

No Word2Vec fitting occurs here: the 300-dimensional pretrained model is loaded
from a user-supplied path.  RDKit Morgan radius-1 identifiers are looked up in
that vocabulary, and unknown identifiers use the model's UNK vector when it is
available.  Both mean pooling and original Mol2vec-style sum pooling are saved
for downstream comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem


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
    parser.add_argument("--model", default="data/external/mol2vec/model_300dim.pkl")
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--expected-dim", type=int, default=300, help="Fail fast when the downloaded model is not the requested dimensionality; use 0 to disable.")
    parser.add_argument("--output", default="features/mol2vec_radius1_embeddings.npz")
    parser.add_argument("--metadata", default="features/mol2vec_radius1_embeddings.metadata.json")
    return parser.parse_args()


def words(molecule: Chem.Mol, radius: int) -> list[str]:
    """Morgan identifiers, repeated for each atom environment as Mol2vec uses."""
    bit_info: dict[int, list[tuple[int, int]]] = {}
    AllChem.GetMorganFingerprint(molecule, radius, bitInfo=bit_info)
    output: list[str] = []
    for identifier, occurrences in bit_info.items():
        output.extend([str(identifier)] * len(occurrences))
    return output


def main() -> None:
    args = parse_args()
    if args.radius < 0:
        raise ValueError("--radius must be non-negative")
    try:
        from gensim.models import Word2Vec
    except ImportError as error:
        raise RuntimeError("Missing gensim. Install it with: python -m pip install 'gensim>=4.3.2'") from error
    data_path, model_path = project_path(args.data), project_path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Pretrained Mol2vec model not found: {model_path}")
    dataframe = pd.read_csv(data_path, usecols=["mol_id", "canon"])
    if dataframe["mol_id"].duplicated().any() or dataframe["canon"].isna().any():
        raise ValueError("Input requires unique mol_id and non-null canon")
    print(f"Loading pretrained Mol2vec model: {model_path}", flush=True)
    vectors = Word2Vec.load(str(model_path)).wv
    dimension = vectors.vector_size
    if args.expected_dim and dimension != args.expected_dim:
        raise ValueError(
            f"Mol2vec model has {dimension} dimensions, expected {args.expected_dim}. "
            "Download the correct pretrained model instead of relying on its filename."
        )
    vocabulary = vectors.key_to_index
    unknown = vectors.get_vector("UNK") if "UNK" in vocabulary else np.zeros(dimension, dtype=np.float32)
    mean_rows, sum_rows, unknown_fractions = [], [], []
    RDLogger.DisableLog("rdApp.warning")
    for row, smiles in enumerate(dataframe["canon"].astype(str)):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row}: {smiles!r}")
        sentence = words(molecule, args.radius)
        if not sentence:
            sentence = ["UNK"]
        found = [vectors.get_vector(token) if token in vocabulary else unknown for token in sentence]
        matrix = np.asarray(found, dtype=np.float32)
        mean_rows.append(matrix.mean(axis=0))
        sum_rows.append(matrix.sum(axis=0))
        unknown_fractions.append(float(sum(token not in vocabulary for token in sentence) / len(sentence)))
    output_path, metadata_path = project_path(args.output), project_path(args.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path, mol_id=dataframe["mol_id"].to_numpy(dtype=str),
        mean_embeddings=np.vstack(mean_rows).astype(np.float32), sum_embeddings=np.vstack(sum_rows).astype(np.float32),
    )
    metadata = {
        "model": str(model_path.relative_to(PROJECT_ROOT)), "model_sha256": sha256(model_path),
        "pooling": ["mean", "sum"], "radius": args.radius, "embedding_shape": [len(dataframe), dimension],
        "mean_unknown_identifier_fraction": float(np.mean(unknown_fractions)),
        "max_unknown_identifier_fraction": float(np.max(unknown_fractions)),
        "input": str(data_path.relative_to(PROJECT_ROOT)), "input_sha256": sha256(data_path),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote embeddings: {output_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
