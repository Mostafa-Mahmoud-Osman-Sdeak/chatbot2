import argparse
import gzip
import json
import os
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

METADATA_COLUMNS = [
    "record_id", "category", "disease_name", "question",
    "source_name", "source_url", "content_status",
]


def chunk_dataframe(df: pd.DataFrame) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = []
    for row in df.to_dict("records"):
        pieces = splitter.split_text(row["answer"]) or [row["answer"]]
        for i, piece in enumerate(pieces):
            meta = {c: row.get(c, "") for c in METADATA_COLUMNS}
            chunks.append({
                "chunk_id": f"{row['record_id']}-{i}",
                "text": f"{row['disease_name']} | {row['category']}\nQ: {row['question']}\nA: {piece}",
                "answer_chunk": piece,
                "metadata": meta,
            })
    return chunks


def load_and_chunk(input_csv: str) -> list:
    df = pd.read_csv(input_csv, dtype=str).fillna("")
    if "content_status" not in df.columns:
        df["content_status"] = "unverified_candidate"
    if not df["content_status"].isin(["unverified_candidate", "verified"]).all():
        raise ValueError("Index input only accepts primary candidate rows; quarantine is not allowed")
    if df.empty:
        raise ValueError("Input has no candidate rows")
    return chunk_dataframe(df)


def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(index: faiss.IndexFlatIP, path: Path) -> None:
    faiss.write_index(index, str(path))


def load_index(path: Path) -> faiss.IndexFlatIP:
    return faiss.read_index(str(path))


def save_chunks(chunks: list, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list:
    path = Path(path)
    gz_path = path.with_name(path.name + ".gz")
    if gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def index_exists(index_dir=None) -> bool:
    directory = Path(index_dir or config.INDEX_DIR)
    chunks_ok = (directory / "chunks.jsonl").exists() or (directory / "chunks.jsonl.gz").exists()
    return (directory / "index.faiss").exists() and chunks_ok


def run(input_csv: str, index_dir=None) -> dict:
    from .embeddings import embed_texts
    out = Path(index_dir or config.INDEX_DIR)
    out.mkdir(parents=True, exist_ok=True)
    chunks = load_and_chunk(input_csv)
    vectors = embed_texts([c["text"] for c in chunks])
    index = build_index(vectors)
    save_index(index, out / "index.faiss")
    save_chunks(chunks, out / "chunks.jsonl")
    backend = __import__("chatbot.embeddings", fromlist=["active_backend"]).active_backend()
    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_model": config.E5_ONNX_REPO if backend == "onnx-e5" else config.EMBEDDING_MODEL,
        "backend": backend,
        "chunk_count": len(chunks),
        "source_csv": str(input_csv),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"chunks={len(chunks)} dim={vectors.shape[1]} -> {out}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the persistent FAISS index from processed primary.csv")
    parser.add_argument("--input", default=str(config.DATA_PROCESSED_DIR / "primary.csv"))
    parser.add_argument("--index-dir", default=str(config.INDEX_DIR))
    args = parser.parse_args()
    run(args.input, args.index_dir)


if __name__ == "__main__":
    main()
