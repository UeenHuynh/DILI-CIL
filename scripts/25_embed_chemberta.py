"""Create frozen ChemBERTa embeddings for the merged DILI benchmark.

The encoder is pretrained on SMILES and never sees DILI labels. Embeddings may
therefore be created once before CV; downstream supervised models must still use
the frozen split files. Default model: DeepChem/ChemBERTa-77M-MLM.
"""

from __future__ import annotations

import argparse
import hashlib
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
    parser.add_argument("--data", default="features/merged_dili_padel_fingerprints_16092_ml_ready.csv")
    parser.add_argument("--model", default="DeepChem/ChemBERTa-77M-MLM")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", default="features/chemberta_77m_embeddings.npz")
    parser.add_argument("--metadata", default="features/chemberta_77m_embeddings.metadata.json")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "Missing optional dependencies. Run: python -m pip install -r requirements-chemberta.txt"
        ) from error
    if args.batch_size < 1 or args.max_length < 1:
        raise ValueError("--batch-size and --max-length must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    data_path = project_path(args.data)
    dataframe = pd.read_csv(data_path, usecols=["mol_id", "canon"])
    if dataframe["mol_id"].duplicated().any() or dataframe["canon"].isna().any():
        raise ValueError("Input requires unique mol_id and non-null canon")

    print(f"Loading {args.model}@{args.revision} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModel.from_pretrained(args.model, revision=args.revision).to(device)
    model.eval()
    pooled_batches: list[np.ndarray] = []
    smiles = dataframe["canon"].astype(str).tolist()
    with torch.no_grad():
        for start in range(0, len(smiles), args.batch_size):
            batch = smiles[start:start + args.batch_size]
            tokens = tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            output = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(output.dtype)
            pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            pooled_batches.append(pooled.cpu().numpy().astype(np.float32))
            print(f"embedded {min(start + len(batch), len(smiles))}/{len(smiles)}", flush=True)
    embeddings = np.concatenate(pooled_batches, axis=0)
    output_path, metadata_path = project_path(args.output), project_path(args.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, mol_id=dataframe["mol_id"].to_numpy(dtype=str), embeddings=embeddings)
    metadata = {
        "model": args.model,
        "requested_revision": args.revision,
        "resolved_commit": getattr(model.config, "_commit_hash", None),
        "pooling": "attention-mask mean pooling of last_hidden_state",
        "max_length": args.max_length,
        "embedding_shape": list(embeddings.shape),
        "input": str(data_path.relative_to(PROJECT_ROOT)),
        "input_sha256": sha256(data_path),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote embeddings: {output_path.relative_to(PROJECT_ROOT)}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
