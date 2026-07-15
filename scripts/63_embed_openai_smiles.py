"""Fetch cached OpenAI text-embedding-3-large vectors for canonical SMILES.

The API key is read from OPENAI_API_KEY or, when absent, from a hidden terminal
prompt. It is never written to disk, logs, output files, or Git. Responses are
cached per deterministic request batch so interrupted downloads resume safely.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://api.openai.com/v1/embeddings"


def path(value: str) -> Path:
    value_path = Path(value)
    return value_path if value_path.is_absolute() else ROOT / value_path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="features/merged_dili_without_fda_vless_ambiguous_padel_16092.csv")
    parser.add_argument("--smiles-col", default="canon")
    parser.add_argument("--id-col", default="mol_id")
    parser.add_argument("--model", default="text-embedding-3-large")
    parser.add_argument("--dimensions", type=int, default=3072)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--cache-dir", default="data/external/openai_embedding_raw_batches")
    parser.add_argument("--output", default="features/openai_text_embedding_3_large_smiles_embeddings.npz")
    parser.add_argument("--metadata", default="features/openai_text_embedding_3_large_smiles_embeddings.metadata.json")
    return parser.parse_args()


def api_key() -> str:
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if not value:
        value = getpass.getpass("OpenAI API key (hidden; not saved): ").strip()
    if not value:
        raise RuntimeError("No API key entered. Set OPENAI_API_KEY or enter a key at the prompt.")
    return value


def cache_path(directory: Path, model: str, dimensions: int, indices: list[int], texts: list[str]) -> Path:
    digest = hashlib.sha256((model + str(dimensions) + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:20]
    return directory / f"batch_{indices[0]:05d}_{indices[-1]:05d}_{digest}.json"


def request_embeddings(session: requests.Session, key: str, texts: list[str], args: argparse.Namespace) -> dict:
    payload = {"model": args.model, "input": texts, "dimensions": args.dimensions, "encoding_format": "float"}
    error = None
    for attempt in range(args.retries):
        try:
            response = session.post(API_URL, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, json=payload, timeout=args.timeout)
            if response.status_code == 200:
                return response.json()
            error = f"HTTP {response.status_code}: {response.text[:500]}"
            if response.status_code in {401, 403}:
                raise RuntimeError(error)
        except requests.RequestException as exc:
            error = str(exc)
        time.sleep(min(30.0, 2.0 ** attempt))
    raise RuntimeError(f"Embedding request failed after {args.retries} attempts: {error}")


def response_matrix(payload: dict, expected_rows: int, dimensions: int) -> np.ndarray:
    rows = payload.get("data")
    if not isinstance(rows, list) or len(rows) != expected_rows:
        raise ValueError("Embedding response has an unexpected number of rows")
    ordered = sorted(rows, key=lambda item: int(item["index"]))
    matrix = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
    if matrix.shape != (expected_rows, dimensions):
        raise ValueError(f"Expected embeddings ({expected_rows}, {dimensions}), got {matrix.shape}")
    return matrix


def main() -> None:
    args = arguments()
    data = pd.read_csv(path(args.data), usecols=[args.id_col, args.smiles_col])
    if data[args.id_col].duplicated().any() or data[args.smiles_col].isna().any() or (data[args.smiles_col].astype(str).str.len() == 0).any():
        raise ValueError("Input requires unique IDs and non-empty canonical SMILES")
    cache = path(args.cache_dir); cache.mkdir(parents=True, exist_ok=True)
    output, metadata = path(args.output), path(args.metadata); output.parent.mkdir(parents=True, exist_ok=True); metadata.parent.mkdir(parents=True, exist_ok=True)
    key: str | None = None
    session = requests.Session()
    matrix = np.zeros((len(data), args.dimensions), dtype=np.float32)
    texts = data[args.smiles_col].astype(str).tolist()
    for start in range(0, len(texts), args.batch_size):
        stop = min(len(texts), start + args.batch_size); indices, batch = list(range(start, stop)), texts[start:stop]; file = cache_path(cache, args.model, args.dimensions, indices, batch)
        if file.exists():
            payload = json.loads(file.read_text(encoding="utf-8")); source = "cache"
        else:
            key = key or api_key()
            payload = request_embeddings(session, key, batch, args); file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"); source = "API"
        matrix[start:stop] = response_matrix(payload, len(batch), args.dimensions)
        print(f"batch={start // args.batch_size + 1} rows={start}:{stop} source={source}", flush=True)
    np.savez_compressed(output, mol_id=np.asarray(data[args.id_col].astype(str).tolist(), dtype=str), canon=np.asarray(texts, dtype=str), embeddings=matrix)
    info = {"model": args.model, "dimensions": args.dimensions, "rows": len(data), "data": str(path(args.data).relative_to(ROOT)), "output": str(output.relative_to(ROOT)), "cache_dir": str(cache.relative_to(ROOT)), "key_storage": "The key is read from an environment variable or hidden prompt and is never persisted.", "input_representation": "canonical SMILES only; no label or external clinical text is sent."}
    metadata.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
