"""Text embeddings with bge-small-en-v1.5, a 33M parameter model run on the CPU with ONNX Runtime.

The model turns a text into 384 numbers so that texts about the same thing get vectors with a high cosine. Search
uses it to find papers that match a query in meaning even when they use other words. The model files are downloaded
once from Hugging Face, pinned to one revision, and need no GPU or API key.
"""
import hashlib
from functools import cache
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DIMENSIONS = 384


def paper_text(paper):
    return (paper["title"] + ". " + (paper.get("abstract") or "")).strip()


@cache
def model():
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
    tokenizer.enable_truncation(512)
    tokenizer.enable_padding()
    weights = hf_hub_download(MODEL, "onnx/model.onnx", revision=REVISION)
    return tokenizer, onnxruntime.InferenceSession(weights, providers=["CPUExecutionProvider"])


def embed(texts, batch=32):
    """One unit vector per text: the model's output for the first token, the pooling bge was trained with."""
    tokenizer, session = model()
    vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths in a batch need less padding
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        encoded = tokenizer.encode_batch([texts[i] for i in rows])
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                 "token_type_ids": np.zeros_like(ids)}
        first = session.run(None, feeds)[0][:, 0]
        vectors[rows] = first / np.linalg.norm(first, axis=1, keepdims=True)
    return vectors


def digest(text):
    """Names a text and the model that embeds it, so a saved vector is used only for the same text and model."""
    return hashlib.sha256(f"{MODEL}@{REVISION}\n{text}".encode()).hexdigest()[:16]


def document_vectors(papers, path=None):
    """One unit vector per paper, for its title and abstract. A vector saved under path is reused while the text of
    its paper is unchanged; the other papers are embedded now. Returns the vectors and how many were embedded."""
    saved = {}
    if path and Path(path).exists():
        data = np.load(path)
        saved = dict(zip(data["digests"].tolist(), data["vectors"].astype(np.float32)))
    texts = [paper_text(p) for p in papers]
    digests = [digest(t) for t in texts]
    vectors = np.zeros((len(papers), DIMENSIONS), dtype=np.float32)
    missing = []
    for row, d in enumerate(digests):
        if d in saved:
            vectors[row] = saved[d]
        else:
            missing.append(row)
    if missing:
        vectors[missing] = embed([texts[row] for row in missing])
    return vectors, len(missing)


def save_vectors(path, papers, vectors):
    np.savez_compressed(path, ids=np.array([p["id"] for p in papers]),
                        digests=np.array([digest(paper_text(p)) for p in papers]),
                        vectors=vectors.astype(np.float16), model=f"{MODEL}@{REVISION}")
