"""Semantic retrieval: kemiripan makna prompt user dengan nama + deskripsi destinasi (embedding).

Model: multilingual-e5-small (intfloat, MIT), versi ONNX terkuantisasi dari Xenova. Jalan lokal di CPU via
onnxruntime + tokenizers, tanpa API dan tanpa GPU. Download sekali: python -m scripts.download_model

Kenapa dibutuhkan: pencocokan kata kunci (interests.py) hanya mengenal sinonim yang didaftarkan. Bahasa santai
seperti "tempat nongkrong asik", "romantis buat pacaran", "yang adem buat healing" tidak tertangkap. Embedding
menangkap kemiripan makna, tetapi tetap hanya memilih dari dataset (grounded), deterministik, dan tanpa biaya.

Kalau file model belum ada, modul ini nonaktif dan sistem kembali ke kata kunci saja (tidak error).
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

MODEL_REPO = "Xenova/multilingual-e5-small"
MODEL_FILES = {"model_quantized.onnx": "onnx/model_quantized.onnx", "tokenizer.json": "tokenizer.json"}
MODEL_DIR = Path(os.getenv("EMBED_MODEL_DIR", str(config.APP_DIR / "models" / "multilingual-e5-small")))
CACHE_FILE = config.OUTPUT_DIR / "embeddings_e5small.npz"
MAX_TOKENS = 256  # deskripsi Kaggle rata-rata < 150 token
_lock = threading.Lock()
_model = None


def available() -> bool:
    return all((MODEL_DIR / f).exists() for f in MODEL_FILES)


class _Embedder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
        self.sess = ort.InferenceSession(str(MODEL_DIR / "model_quantized.onnx"), opts,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts: list[str], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i:i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]  # (batch, seq, 384)
            m = mask[..., None].astype(np.float32)
            vec = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)  # mean pooling
            out.append(vec / np.linalg.norm(vec, axis=1, keepdims=True))  # L2 normalisasi -> cosine = dot
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


def _get():
    global _model
    with _lock:
        if _model is None:
            _model = _Embedder()
    return _model


def passage_text(row: pd.Series) -> str:
    return f"passage: {row['Place_Name']}. Kategori {row['Category']} di {row['City']}. {row.get('Description', '')}"


def destination_vectors(df: pd.DataFrame) -> np.ndarray:
    """Vektor tiap destinasi (urutan = urutan df). Di-cache ke outputs/ berdasarkan hash teks."""
    texts = [passage_text(r) for _, r in df.iterrows()]
    keys = np.array([hashlib.md5(t.encode("utf-8")).hexdigest() for t in texts])
    cache = {}
    if CACHE_FILE.exists():
        try:
            z = np.load(CACHE_FILE)
            cache = dict(zip(z["keys"], z["vecs"]))
        except Exception:
            cache = {}
    missing = [i for i, k in enumerate(keys) if k not in cache]
    if missing:
        vecs = _get().encode([texts[i] for i in missing])
        for i, v in zip(missing, vecs):
            cache[keys[i]] = v
        try:
            CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(CACHE_FILE, keys=np.array(list(cache)), vecs=np.vstack(list(cache.values())))
        except Exception:
            pass
    return np.vstack([cache[k] for k in keys])


def query_vector(prompt: str) -> np.ndarray:
    return _get().encode([f"query: {prompt.strip()}"])[0]


def similarity(df: pd.DataFrame, prompt: str) -> pd.Series | None:
    """Cosine similarity prompt vs tiap destinasi (None kalau model belum di-download)."""
    if not available() or df.empty or not prompt.strip():
        return None
    try:
        sims = destination_vectors(df) @ query_vector(prompt)
    except Exception:
        return None
    return pd.Series(sims, index=df.index, name="Semantic_Sim")


def relevance(sims: pd.Series) -> pd.Series:
    """Skor relevansi 0-1 di antara kandidat satu kota: min-max dari cosine similarity.
    (Cosine e5 berada di rentang sempit sekitar 0,75-0,90, jadi perlu dinormalisasi relatif terhadap kandidat.)"""
    lo, hi = float(sims.min()), float(sims.max())
    if hi - lo < 1e-6:
        return pd.Series(0.0, index=sims.index)
    return (sims - lo) / (hi - lo)


_GENERIC = {"di", "ke", "dan", "yang", "mau", "pengen", "ingin", "aku", "saya", "kita", "dong", "aja", "ya", "nih",
            "wisata", "rekomendasi", "rekomendasiin", "tempat", "jalan", "jalan-jalan", "liburan", "main", "buat",
            "untuk", "sama", "ada", "apa", "hari", "1", "2", "3", "sehari", "seharian", "pagi", "siang", "sore",
            "malam", "sampai", "sampe", "dari", "mulai", "jam", "trip", "travel", "destinasi", "wisatanya"}


def meaningful(prompt: str) -> bool:
    """Prompt cukup spesifik untuk pencarian makna? (bukan cuma 'rekomendasi wisata di Bandung')."""
    import re

    from .intent import _tables

    cities = {w for k in _tables()[1] for w in k.split()} | {w for k in _tables()[2] for w in k.split()}
    words = [w for w in re.findall(r"[a-z][a-z-]+", prompt.lower()) if w not in _GENERIC and w not in cities]
    return len(words) >= 1
