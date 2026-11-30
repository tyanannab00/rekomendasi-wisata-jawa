"""Lapisan scoring: AHP semi-dinamis berbasis intent (Persamaan 2.9 - 2.12).

Tiga hal yang membedakan AHP di sistem ini dari AHP pariwisata pada umumnya:
1. Kriteria spasial diturunkan dari DBSCAN (kepadatan lokal, jarak ke pusat klaster).
2. Kriteria aksesibilitas dari data terbuka OSM (jarak transportasi publik, jumlah hotel sekitar).
3. Bobot semi-dinamis: preset per kategori dipilih otomatis, lalu skor kepentingan kriteria yang
   ditekankan pengguna dalam bahasa alami ("yang murah", "dekat stasiun") dinaikkan. Matriks baru
   WAJIB lolos CR < 0,1, kalau tidak sistem kembali ke preset. LLM hanya menentukan kriteria mana
   yang ditekankan, bukan angka bobotnya.

CATATAN UNTUK DOSBING: nilai kepentingan di PRESET_IMPORTANCE adalah judgement awal peneliti (draft).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

CRITERIA = [
    # key, label, tipe (benefit = makin besar makin baik, cost = makin kecil makin baik), kolom sumber
    ("rating", "Rating destinasi", "benefit", "Rating"),
    ("jumlah_rating", "Jumlah rating (proksi popularitas)", "benefit", "Rating_Count"),
    ("kesesuaian_kategori", "Kesesuaian dengan preferensi (kategori, kata kunci, makna)", "benefit", "Category_Match"),
    ("kepadatan", "Kepadatan lokal (tetangga dalam eps)", "benefit", "Local_Density"),
    ("jarak_pusat", "Jarak ke pusat klaster (km)", "cost", "Dist_To_Center_Km"),
    ("harga", "Harga tiket (Rp)", "cost", "Price"),
    ("durasi", "Durasi kunjungan (menit)", "cost", "Time_Minutes"),
    ("akses_transportasi", "Jarak ke stasiun/halte terdekat (km)", "cost", "Dist_Transit_Km"),
    ("akomodasi", "Jumlah hotel dalam radius 1 km", "benefit", "Hotels_1km"),
]
CRITERIA_KEYS = [c[0] for c in CRITERIA]
CRITERIA_COL = {c[0]: c[3] for c in CRITERIA}
CRITERIA_LABEL = {c[0]: c[1] for c in CRITERIA}

# Urutan sesuai CRITERIA_KEYS
PRESET_IMPORTANCE: dict[str, list[int]] = {
    "Umum": [6, 5, 1, 4, 4, 3, 3, 4, 3],
    "Taman Hiburan": [5, 4, 6, 3, 3, 6, 2, 3, 2],
    "Budaya": [6, 4, 6, 4, 4, 2, 3, 4, 2],
    "Cagar Alam": [6, 3, 6, 3, 5, 2, 4, 2, 2],
    "Bahari": [5, 3, 6, 3, 5, 3, 3, 2, 3],
    "Tempat Ibadah": [4, 3, 7, 5, 5, 1, 2, 4, 1],
    "Pusat Perbelanjaan": [4, 5, 6, 5, 6, 1, 2, 5, 2],
    # user tidak menyebut kategori tapi menyebut minat spesifik / keinginan bebas ("kulineran", "romantis buat
    # pacaran"): C3 kesesuaian preferensi jadi kriteria terpenting, kriteria lain mengikuti preset Umum
    "Minat Spesifik": [5, 4, 8, 4, 4, 3, 3, 4, 3],
}
EMPHASIS_BOOST = 3  # tambahan skor kepentingan untuk kriteria yang ditekankan pengguna (maks 9)

# Tabel 2.3
RI_TABLE = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def region_keys(region: str | None = None) -> list[str]:
    """Kriteria wilayah: C8 akses transportasi & C9 akomodasi hanya kalau data hotel + transit OSM ada."""
    return CRITERIA_KEYS if config.access_ready(region) else CRITERIA_KEYS[:7]


def _to_saaty(ratio: float) -> float:
    if ratio >= 1:
        return float(min(9, max(1, round(ratio))))
    return 1.0 / min(9, max(1, round(1 / ratio)))


def pairwise_from_importance(importance: list[int]) -> np.ndarray:
    s = np.asarray(importance, dtype=float)
    n = len(s)
    A = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            A[i, j] = _to_saaty(s[i] / s[j])
            A[j, i] = 1.0 / A[i, j]  # resiprokal
    return A


@dataclass
class AHPResult:
    matrix: np.ndarray
    weights: np.ndarray
    lambda_max: float
    ci: float
    cr: float
    keys: list[str] = field(default_factory=lambda: list(CRITERIA_KEYS))
    preset: str = ""
    emphasis: list[str] = field(default_factory=list)  # kriteria yang ditekankan pengguna
    adjusted: bool = False  # True kalau bobot berasal dari preset yang disesuaikan
    fallback: bool = False  # True kalau penyesuaian ditolak karena CR >= 0,1

    @property
    def consistent(self) -> bool:
        return self.cr < 0.1

    def weight_of(self, key: str) -> float:
        return float(self.weights[self.keys.index(key)]) if key in self.keys else 0.0


def compute_ahp(A: np.ndarray, keys: list[str] | None = None) -> AHPResult:
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    norm = A / A.sum(axis=0)  # bagi tiap elemen dengan jumlah kolomnya
    w = norm.mean(axis=1)  # (2.9) rata-rata baris
    lambda_max = float(np.mean((A @ w) / w))  # (2.10)
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0  # (2.11)
    ri = RI_TABLE.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0  # (2.12)
    return AHPResult(matrix=A, weights=w, lambda_max=lambda_max, ci=ci, cr=cr,
                     keys=list(keys) if keys is not None else list(CRITERIA_KEYS)[:n])


def preset_for(category: str | None) -> str:
    return category if category in PRESET_IMPORTANCE else "Umum"


def importance_for(name: str, keys: list[str]) -> list[int]:
    full = dict(zip(CRITERIA_KEYS, PRESET_IMPORTANCE[name]))
    return [full[k] for k in keys]


def get_preset(name: str, keys: list[str] | None = None) -> AHPResult:
    keys = keys or region_keys()
    res = compute_ahp(pairwise_from_importance(importance_for(name, keys)), keys)
    res.preset = name
    return res


def get_weights(name: str, keys: list[str], emphasis: list[str] | None = None) -> AHPResult:
    """Preset + penyesuaian dari intent pengguna, dengan gerbang konsistensi CR < 0,1."""
    base = get_preset(name, keys)
    emphasis = [e for e in (emphasis or []) if e in keys]
    if not emphasis:
        return base
    imp = importance_for(name, keys)
    for e in emphasis:
        i = keys.index(e)
        imp[i] = min(9, imp[i] + EMPHASIS_BOOST)
    adj = compute_ahp(pairwise_from_importance(imp), keys)
    adj.preset, adj.emphasis = name, emphasis
    if adj.consistent:
        adj.adjusted = True
        return adj
    base.emphasis, base.fallback = emphasis, True
    return base


def all_presets_table(keys: list[str] | None = None) -> pd.DataFrame:
    keys = keys or region_keys()
    rows = []
    for name in PRESET_IMPORTANCE:
        r = get_preset(name, keys)
        row = {"preset": name, "lambda_max": round(r.lambda_max, 4), "CI": round(r.ci, 4),
               "CR": round(r.cr, 4), "konsisten (CR<0,1)": r.consistent}
        row.update({k: round(float(w), 4) for k, w in zip(keys, r.weights)})
        rows.append(row)
    return pd.DataFrame(rows)


def active_keys(df: pd.DataFrame, region: str | None = None) -> list[str]:
    """Kriteria yang kolomnya ada dan tidak kosong semua di kandidat (data-driven: C8/C9 ikut kalau
    fitur aksesibilitas OSM sudah ditambahkan di data_prep)."""
    keys = []
    for k in CRITERIA_KEYS:
        col = CRITERIA_COL[k]
        if col == "Category_Match" or (col in df.columns and df[col].notna().any()):
            keys.append(k)
    return keys


def normalize_criteria(df: pd.DataFrame, keys: list[str] | None = None) -> pd.DataFrame:
    """Min-max per kriteria dalam himpunan kandidat. Cost dibalik. Nilai kosong = terburuk."""
    keys = keys or [k for k in CRITERIA_KEYS if CRITERIA_COL[k] in df.columns]
    kinds = {c[0]: c[2] for c in CRITERIA}
    out = pd.DataFrame(index=df.index)
    for key in keys:
        kind, x = kinds[key], df[CRITERIA_COL[key]].astype(float)
        if kind == "cost":
            x = x.fillna(x.max() if x.notna().any() else 0)
        else:
            x = x.fillna(x.min() if x.notna().any() else 0)
        lo, hi = x.min(), x.max()
        if hi - lo == 0:
            v = pd.Series(1.0, index=df.index)
        else:
            v = (x - lo) / (hi - lo)
            if kind == "cost":
                v = 1 - v
        out[key] = v
    return out


def preference_score(df: pd.DataFrame, preferred_category: str | None, keyword_match: pd.Series | None = None,
                     semantic_rel: pd.Series | None = None) -> pd.Series | float:
    """C3 kesesuaian preferensi (0-1), hybrid:
      bagian leksikal = rata-rata dari [cocok kategori, cocok kata kunci minat] yang tersedia
      C3 = 0,5 x leksikal + 0,5 x semantik   (kalau embedding tersedia)
    Bobot 0,5/0,5 dipilih dari evaluasi retrieval (scripts/eval_retrieval.py, data_eval/retrieval_labels.csv)."""
    parts = []
    if preferred_category:
        parts.append((df["Category"] == preferred_category).astype(float))
    if keyword_match is not None:
        parts.append(keyword_match.reindex(df.index).fillna(0).astype(float))
    lexical = sum(parts) / len(parts) if parts else None
    if semantic_rel is not None:
        sem = semantic_rel.reindex(df.index).fillna(0).astype(float)
        return 0.5 * lexical + 0.5 * sem if lexical is not None else sem
    return lexical if lexical is not None else 1.0


def score(df: pd.DataFrame, preferred_category: str | None, emphasis: list[str] | None = None,
          region: str | None = None, keyword_match: pd.Series | None = None,
          semantic_rel: pd.Series | None = None, preset: str | None = None) -> tuple[pd.DataFrame, AHPResult, str]:
    """Hitung skor AHP (0-1) untuk setiap destinasi kandidat. C3 lihat preference_score()."""
    df = df.copy()
    df["Category_Match"] = preference_score(df, preferred_category, keyword_match, semantic_rel)
    if region is None:
        region = "jabodetabek" if "Dist_Transit_Km" in df.columns else "lima_kota"
    keys = active_keys(df, region)
    preset_name = preset or preset_for(preferred_category)
    res = get_weights(preset_name, keys, emphasis)
    norm = normalize_criteria(df, keys)
    df["AHP_Score"] = norm[keys].values @ res.weights
    for k in keys:
        df[f"n_{k}"] = norm[k]
    return df.sort_values("AHP_Score", ascending=False), res, preset_name
