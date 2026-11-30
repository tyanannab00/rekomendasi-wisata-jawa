"""Orchestration layer (prinsip MCP): menyusun konteks terstruktur untuk LLM.

- build_structured_context : output DBSCAN-AHP yang sudah difilter (Structured Context Injection)
- build_naive_context      : baseline Naive RAG monolitik, seluruh data mentah destinasi
- count_tokens             : estimasi token (tiktoken cl100k, fallback 4 karakter/token)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .geo import haversine_km

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # offline / belum terinstall
    _ENC = None


def count_tokens(text: str) -> int:
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, len(text) // 4)


def tokenizer_name() -> str:
    return "tiktoken cl100k_base (estimasi)" if _ENC is not None else "heuristik 4 karakter/token"


def itinerary_order(recs: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
    """Urutan kunjungan nearest-neighbor mulai dari skor AHP tertinggi. Deterministik, bukan tugas LLM."""
    if recs.empty:
        return recs, []
    remaining = list(recs.index)
    order = [remaining.pop(0)]
    legs = []
    while remaining:
        last = recs.loc[order[-1]]
        d = [haversine_km(last["Lat"], last["Long"], recs.loc[i, "Lat"], recs.loc[i, "Long"]) for i in remaining]
        k = int(np.argmin(d))
        legs.append(float(d[k]))
        order.append(remaining.pop(k))
    return recs.loc[order], legs


def build_structured_context(city: str, category: str | None, preset: str, cr: float,
                             cluster_info: dict, recs_ordered: pd.DataFrame, legs: list[float],
                             desc_chars: int = 160) -> str:
    items = []
    for i, (_, r) in enumerate(recs_ordered.iterrows()):
        items.append({
            "urutan": i + 1,
            "nama": r["Place_Name"],
            "kategori": r["Category"],
            "harga_rp": int(r["Price"]),
            "rating": float(r["Rating"]),
            "durasi_menit": int(r["Time_Minutes"]),
            "skor_ahp": round(float(r["AHP_Score"]), 3),
            "jarak_dari_sebelumnya_km": round(legs[i - 1], 2) if i > 0 else 0.0,
            "ringkasan": str(r["Description"])[:desc_chars],
        })
    ctx = {
        "kota": city,
        "preferensi_kategori": category or "Semua",
        "preset_ahp": preset,
        "consistency_ratio": round(cr, 4),
        "klaster": cluster_info,
        "total_jarak_km": round(sum(legs), 2),
        "total_durasi_menit": int(recs_ordered["Time_Minutes"].sum()) if len(recs_ordered) else 0,
        "total_harga_rp": int(recs_ordered["Price"].sum()) if len(recs_ordered) else 0,
        "rekomendasi": items,
    }
    return json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))


def build_naive_context(all_destinations: pd.DataFrame) -> str:
    """Naive RAG monolitik: semua baris destinasi mentah (termasuk deskripsi penuh)."""
    cols = ["Place_Name", "Description", "Category", "City", "Price", "Rating", "Time_Minutes", "Lat", "Long"]
    return all_destinations[cols].to_csv(index=False)


SYSTEM_PROMPT = (
    "Kamu adalah asisten perencana perjalanan wisata. Gunakan HANYA data pada KONTEKS. "
    "Jangan menambahkan destinasi, harga, atau jarak yang tidak ada di KONTEKS. "
    "Urutan kunjungan sudah ditentukan sistem, ikuti urutan tersebut. "
    "Tulis dalam Bahasa Indonesia yang ramah dan ringkas (maksimal 250 kata): pembuka singkat, "
    "lalu satu paragraf pendek per destinasi (alasan dipilih berdasarkan skor & kriteria), "
    "dan penutup berisi total estimasi waktu, jarak, dan biaya tiket."
)


def build_user_prompt(context_json: str) -> str:
    return f"KONTEKS (JSON):\n{context_json}\n\nBuatkan narasi rekomendasi itinerary berdasarkan KONTEKS di atas."
