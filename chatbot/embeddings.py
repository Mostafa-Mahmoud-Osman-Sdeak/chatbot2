import os
from functools import lru_cache

import numpy as np

import config


def _prepare_tokenizer(tokenizer):
    """Return a tokenizer usable with tokenizers 0.x and 1.0.

    0.x: enable_truncation/enable_padding/encode_batch on Tokenizer.
    1.0: those moved behind tokenizer.compile(); truncation is an object.
    Padding/truncation are also enforced manually in _padded_arrays, so
    behaviour is identical whichever version Azure actually installed.
    """
    if hasattr(tokenizer, "enable_truncation"):
        tokenizer.enable_truncation(max_length=512)
        if hasattr(tokenizer, "enable_padding"):
            tokenizer.enable_padding()
        return tokenizer
    # tokenizers >= 1.0
    try:
        from tokenizers import Truncation
        tokenizer.truncation = Truncation(max_length=512)
    except Exception:
        pass
    if hasattr(tokenizer, "compile"):
        try:
            return tokenizer.compile()
        except Exception:
            return tokenizer
    return tokenizer


def _encode_batch(tokenizer, batch):
    if hasattr(tokenizer, "encode_batch"):
        return tokenizer.encode_batch(batch)
    if hasattr(tokenizer, "encode"):
        return [tokenizer.encode(text) for text in batch]
    raise RuntimeError("tokenizer has neither encode_batch nor encode")


def _padded_arrays(encodings, max_length=512):
    rows_ids, rows_mask = [], []
    for e in encodings:
        ids = list(getattr(e, "ids", None) or e["ids"])[:max_length]
        mask = list(getattr(e, "attention_mask", None) or e["attention_mask"])[:max_length]
        if len(mask) < len(ids):
            mask = mask + [1] * (len(ids) - len(mask))
        rows_ids.append(ids)
        rows_mask.append(mask)
    width = max((len(r) for r in rows_ids), default=0)
    input_ids = np.zeros((len(rows_ids), width), dtype=np.int64)
    attention_mask = np.zeros((len(rows_mask), width), dtype=np.int64)
    for i, (ids, mask) in enumerate(zip(rows_ids, rows_mask)):
        input_ids[i, :len(ids)] = ids
        attention_mask[i, :len(mask)] = mask
    return input_ids, attention_mask


class BgeM3Onnx:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            hf_hub_download(config.ONNX_MODEL_REPO, "onnx/model_int8.onnx"),
            sess_options=options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(hf_hub_download(config.ONNX_MODEL_REPO, "tokenizer.json"))
        self.tokenizer = _prepare_tokenizer(self.tokenizer)

    def encode(self, texts, batch_size=16, **kwargs):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encodings = _encode_batch(self.tokenizer, batch)
            input_ids, attention_mask = _padded_arrays(encodings)
            inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            batch_vectors = self.session.run(["sentence_embedding"], inputs)[0]
            for vector in batch_vectors:
                vectors.append(vector / max(float(np.linalg.norm(vector)), 1e-12))
        return np.asarray(vectors, dtype="float32")


class E5Onnx:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            hf_hub_download(config.E5_ONNX_REPO, config.E5_ONNX_FILE),
            sess_options=options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(hf_hub_download(config.E5_ONNX_REPO, "tokenizer.json"))
        self.tokenizer = _prepare_tokenizer(self.tokenizer)

    def encode(self, texts, batch_size=16, **kwargs):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encodings = _encode_batch(self.tokenizer, batch)
            input_ids, attention_mask = _padded_arrays(encodings)
            inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            input_names = {i.name for i in self.session.get_inputs()}
            if "token_type_ids" in input_names:
                inputs["token_type_ids"] = np.zeros_like(input_ids)
            hidden = self.session.run(None, inputs)[0]
            mask = attention_mask.astype("float32")
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1e-9)
            for vector in pooled:
                vectors.append(vector / max(float(np.linalg.norm(vector)), 1e-12))
        return np.asarray(vectors, dtype="float32")


def active_backend() -> str:
    return os.environ.get("BGE_BACKEND", config.EMBEDDING_BACKEND)


@lru_cache(maxsize=1)
def load_model():
    backend = active_backend()
    if backend == "onnx-int8":
        return BgeM3Onnx()
    if backend == "onnx-e5":
        return E5Onnx()
    if backend == "pytorch":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "pytorch backend needs sentence-transformers and torch: "
                "pip install sentence-transformers torch"
            ) from exc
        return SentenceTransformer(config.EMBEDDING_MODEL, device=config.DEVICE)
    raise ValueError(f"Unknown BGE_BACKEND: {backend}")


def embed_texts(texts: list, model=None) -> np.ndarray:
    model = model or load_model()
    if active_backend() == "onnx-e5":
        texts = ["passage: " + t for t in texts]
    vectors = model.encode(
        texts,
        batch_size=config.BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")


def embed_query(query: str, model=None) -> np.ndarray:
    model = model or load_model()
    if active_backend() == "onnx-e5":
        query = "query: " + query
    vector = model.encode([query], normalize_embeddings=True)
    return np.asarray(vector, dtype="float32")
