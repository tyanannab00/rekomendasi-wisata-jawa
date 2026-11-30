"""Lapisan reasoning: LLM via Groq API (model-agnostic, nama model di .env).

Kalau GROQ_API_KEY kosong / API gagal, sistem pakai narasi template (mode offline) supaya
demo tetap jalan. Mode yang dipakai selalu dilaporkan di hasil.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import pandas as pd

from . import config
from .context_builder import SYSTEM_PROMPT, build_user_prompt


@dataclass
class LLMResult:
    text: str
    mode: str  # "groq" | "template"
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float | None = None
    error: str | None = None


# Urutan fallback model (arsitektur model-agnostic, revisi dosen poin 5). Model pertama yang tersedia di akun
# Groq dipakai kalau GROQ_MODEL tidak bisa diakses.
MODEL_FALLBACK = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
                  "qwen/qwen3.8-27b", "qwen/qwen3-32b"]
NON_CHAT = ("whisper", "guard", "orpheus", "tts", "playai", "distil")
_resolved: dict = {}


def chat_models(api_key: str) -> list[str]:
    from groq import Groq

    ids = sorted(m.id for m in Groq(api_key=api_key).models.list().data)
    return [i for i in ids if not any(x in i.lower() for x in NON_CHAT)]


def resolve_model(api_key: str, wanted: str | None = None) -> str:
    """Model yang diminta kalau tersedia, selain itu fallback pertama yang tersedia (hasil di-cache)."""
    wanted = wanted or config.GROQ_MODEL
    key = (api_key[-6:], wanted)
    if key in _resolved:
        return _resolved[key]
    try:
        avail = chat_models(api_key)
    except Exception:
        return wanted
    pick = wanted if wanted in avail else next((m for m in MODEL_FALLBACK if m in avail), avail[0] if avail else wanted)
    _resolved[key] = pick
    return pick


def rupiah(x: int) -> str:
    return "Rp" + f"{int(x):,}".replace(",", ".")


def _template_narrative(context_json: str) -> str:
    ctx = json.loads(context_json)
    lines = [f"Rekomendasi itinerary di {ctx['kota']} (preferensi: {ctx['preferensi_kategori']}, "
             f"preset AHP {ctx['preset_ahp']}):", ""]
    for it in ctx["rekomendasi"]:
        leg = f", {it['jarak_dari_sebelumnya_km']} km dari titik sebelumnya" if it["urutan"] > 1 else ""
        lines.append(f"{it['urutan']}. {it['nama']} ({it['kategori']}), rating {it['rating']}, "
                     f"tiket {rupiah(it['harga_rp'])}, sekitar {it['durasi_menit']} menit{leg}. "
                     f"Skor AHP {it['skor_ahp']}.")
    lines += ["", f"Total jarak antar destinasi sekitar {ctx['total_jarak_km']} km, estimasi durasi "
              f"{ctx['total_durasi_menit']} menit, total tiket {rupiah(ctx['total_harga_rp'])}.",
              "", "_(Mode template: isi GROQ_API_KEY di .env untuk narasi dari LLM.)_"]
    return "\n".join(lines)


def generate(context_json: str, api_key: str | None = None, model: str | None = None) -> LLMResult:
    api_key = api_key if api_key is not None else config.GROQ_API_KEY
    if not api_key:
        return LLMResult(text=_template_narrative(context_json), mode="template", model="-")
    try:
        from groq import Groq

        model = resolve_model(api_key, model)
        client = Groq(api_key=api_key)
        t0 = time.time()
        resp = client.chat.completions.create(
            model=model,
            temperature=config.LLM_TEMPERATURE,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(context_json)},
            ],
        )
        usage = getattr(resp, "usage", None)
        return LLMResult(
            text=resp.choices[0].message.content,
            mode="groq",
            model=model,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            latency_s=round(time.time() - t0, 2),
        )
    except Exception as e:  # jaringan / kuota / model tidak tersedia
        return LLMResult(text=_template_narrative(context_json), mode="template", model=model, error=str(e))


def grounding_check(text: str, context_names: list[str], all_names: list[str]) -> dict:
    """Cek halusinasi sederhana: nama destinasi dataset yang disebut LLM tapi tidak ada di konteks."""
    low = text.lower()
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    mentioned_ctx = [n for n in context_names if norm(n) in low]
    ctx_norm = [norm(c) for c in context_names]
    # abaikan nama yang merupakan potongan nama konteks (mis. "Museum Bank" di dalam "Museum Bank Indonesia")
    outside = [n for n in all_names if n not in context_names and len(n) > 6 and norm(n) in low
               and not any(norm(n) in c for c in ctx_norm)]
    return {
        "destinasi_konteks_disebut": len(mentioned_ctx),
        "destinasi_konteks_total": len(context_names),
        "destinasi_di_luar_konteks": outside,
        "grounded": len(outside) == 0,
    }
