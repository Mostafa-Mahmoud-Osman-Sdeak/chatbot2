import os
from functools import lru_cache

import numpy as np

import config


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
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()

    def encode(self, texts, batch_size=16, **kwargs):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            inputs = {"input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                      "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64)}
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
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()

    def encode(self, texts, batch_size=16, **kwargs):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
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
