"""Create frozen MoLFormer embeddings with deterministic random-SMILES averaging.

The model is never fitted on DILI labels.  For each molecule this script embeds
one canonical and several atom-order-randomized, isomeric SMILES strings, then
stores their mean pooled representation.  Downstream PCA/classification must
still be fit inside the training partitions of an evaluation script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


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
    parser.add_argument("--model", default="ibm-research/MoLFormer-XL-both-10pct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--variants", type=int, default=5, help="Canonical SMILES plus deterministic random variants, total per molecule.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="features/molformer_xl_random5_embeddings.npz")
    parser.add_argument("--metadata", default="features/molformer_xl_random5_embeddings.metadata.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def make_variants(smiles: str, count: int, seed: int) -> list[str]:
    """Return unique atom-order variants reproducibly without changing chemistry."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    variants = [smiles]
    generator = np.random.default_rng(seed)
    attempts = 0
    while len(variants) < count and attempts < count * 10:
        order = generator.permutation(molecule.GetNumAtoms()).tolist()
        randomized = Chem.MolToSmiles(Chem.RenumberAtoms(molecule, order), canonical=False, isomericSmiles=True)
        if randomized not in variants:
            variants.append(randomized)
        attempts += 1
    # Small/symmetric molecules can have fewer unique serializations. Repeating
    # their valid representation preserves a fixed averaging denominator.
    while len(variants) < count:
        variants.append(variants[-1])
    return variants


def last_hidden_state(output: object):
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "__getitem__"):
        return output[0]
    raise TypeError("MoLFormer output does not expose last_hidden_state")


def main() -> None:
    args = parse_args()
    if args.variants < 1 or args.batch_size < 1 or args.max_length < 1:
        raise ValueError("--variants, --batch-size, and --max-length must be positive")
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Missing dependencies. Install transformers and torch in the dili-cil environment.") from error
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    data_path = project_path(args.data)
    dataframe = pd.read_csv(data_path, usecols=["mol_id", "canon"])
    if dataframe["mol_id"].duplicated().any() or dataframe["canon"].isna().any():
        raise ValueError("Input requires unique mol_id and non-null canon")
    RDLogger.DisableLog("rdApp.warning")
    all_smiles: list[str] = []
    owner: list[int] = []
    for row, smiles in enumerate(dataframe["canon"].astype(str)):
        variants = make_variants(smiles, args.variants, args.seed + row)
        all_smiles.extend(variants)
        owner.extend([row] * len(variants))
    print(f"Loading {args.model}@{args.revision} on {device}; embedding {len(all_smiles)} strings for {len(dataframe)} molecules...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, revision=args.revision, trust_remote_code=True).to(device)
    model.eval()
    sums: np.ndarray | None = None
    counts = np.zeros(len(dataframe), dtype=np.int32)
    with torch.no_grad():
        for start in range(0, len(all_smiles), args.batch_size):
            batch = all_smiles[start:start + args.batch_size]
            tokens = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length)
            tokens = {key: value.to(device) for key, value in tokens.items()}
            hidden = last_hidden_state(model(**tokens))
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).float().cpu().numpy()
            if sums is None:
                sums = np.zeros((len(dataframe), pooled.shape[1]), dtype=np.float64)
            batch_owner = owner[start:start + len(batch)]
            for embedding, row in zip(pooled, batch_owner, strict=True):
                sums[row] += embedding
                counts[row] += 1
            print(f"embedded {min(start + len(batch), len(all_smiles))}/{len(all_smiles)} strings", flush=True)
    assert sums is not None
    if not np.all(counts == args.variants):
        raise RuntimeError("Not every molecule received the requested number of variants")
    embeddings = (sums / counts[:, None]).astype(np.float32)
    output_path, metadata_path = project_path(args.output), project_path(args.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, mol_id=dataframe["mol_id"].to_numpy(dtype=str), embeddings=embeddings)
    metadata = {
        "model": args.model, "requested_revision": args.revision,
        "resolved_commit": getattr(model.config, "_commit_hash", None),
        "pooling": "attention-mask mean pooling of last_hidden_state, averaged across SMILES variants",
        "variant_generation": "canonical input plus deterministic atom-order randomization with RDKit",
        "variants_per_molecule": args.variants, "seed": args.seed, "max_length": args.max_length,
        "embedding_shape": list(embeddings.shape), "input": str(data_path.relative_to(PROJECT_ROOT)),
        "input_sha256": sha256(data_path),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote embeddings: {output_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
