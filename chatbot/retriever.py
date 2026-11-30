import json
import re
from functools import lru_cache
from pathlib import Path

import config
from .embeddings import embed_query
from .vector_store import load_chunks as _load_chunks, load_index as _load_index


@lru_cache(maxsize=4)
def load_index(path):
    return _load_index(path)


@lru_cache(maxsize=4)
def load_chunks(path):
    return _load_chunks(path)

ALIASES = {
    "الربو": "asthma", "ربو": "asthma",
    "الالتهاب الرئوي": "pneumonia", "التهاب رئوي": "pneumonia",
    "الجيوب الأنفية": "sinusitis", "الجيوب الانفية": "sinusitis",
    "السل": "tuberculosis", "الدرن": "tuberculosis",
    "الانسداد الرئوي": "COPD chronic obstructive pulmonary disease",
    "استرواح": "pneumothorax",
    "أعراض": "symptoms", "اعراض": "symptoms",
    "أسبابه": "causes", "اسبابه": "causes", "أسباب": "causes", "اسباب": "causes",
    "وقاية": "prevention", "الوقاية": "prevention",
}


def expand_query(query: str) -> str:
    additions = []
    for arabic, english in ALIASES.items():
        if re.search(r"(?<!\w)" + re.escape(arabic) + r"(?!\w)", query) and english not in additions:
            additions.append(english)
    return query + "\n" + " ".join(additions) if additions else query


def search(query: str, index_dir=None, top_k: int = config.TOP_K) -> list:
    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")
    directory = Path(index_dir or config.INDEX_DIR)
    stored = load_meta(directory).get("backend")
    from .embeddings import active_backend
    active = active_backend()
    if stored and stored != active:
        raise RuntimeError(
            f"Index was built with embedding backend '{stored}' but the active backend is '{active}'. "
            "Set BGE_BACKEND to match, or rebuild the index with python -m chatbot.vector_store."
        )
    index = load_index(directory / "index.faiss")
    chunks = load_chunks(directory / "chunks.jsonl")
    scores, ids = index.search(embed_query(expand_query(query)), top_k)
    hits = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[int(idx)]
        hits.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "metadata": chunk["metadata"],
            "text": chunk["answer_chunk"],
        })
    return hits


def load_meta(index_dir=None) -> dict:
    directory = Path(index_dir or config.INDEX_DIR)
    meta_path = directory / "meta.json"
    return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
