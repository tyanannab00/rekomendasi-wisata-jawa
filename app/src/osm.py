"""Integrasi data OpenStreetMap ke dataset Kaggle.

- map_category        : tag OSM -> 6 kategori dataset Kaggle
- load_osm_destinations / load_points : baca CSV hasil scripts/fetch_osm.py
- merge_with_kaggle   : gabung Kaggle Jakarta + OSM Jabodetabek, deduplikasi lewat nama + jarak
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import haversine_matrix_km

OSM_ID_OFFSET = 100_000  # Place_Id destinasi OSM dimulai dari sini supaya tidak bentrok dengan Kaggle
MATCH_MAX_KM = 0.5
MATCH_MIN_SIM = 0.72

# Taman lingkungan (bukan destinasi wisata) dibuang
EXCLUDE_NAME = re.compile(r"^(rptra|taman (rt|rw)\b|lapangan|makam (umum|keluarga)|tpu\b)", re.I)
# Entri OSM yang jelas bukan destinasi wisata keluarga (data crowdsourced, kadang ada label iseng)
# Taman (leisure=park/garden) tanpa tag tourism/wikidata kebanyakan taman lingkungan perumahan. Hanya yang
# namanya menunjukkan taman publik skala kota/wisata yang dipertahankan.
PUBLIC_PARK = re.compile(r"(?:alun-?alun|taman kota|hutan kota|wisata|kebun raya|eco ?park|nasional|safari|"
                         r"binatang|water ?park|tahura|taman hutan|situ |danau|kebun (?:raya|wisata)|botani)", re.I)
EXCLUDE_ANY = re.compile(r"red ?light|lokalisasi|pungli|panti pijat|\bspa\b|karaoke|\bbar\b|club malam", re.I)
# titik yang bukan destinasi: fasilitas pendukung, rumah pribadi, penanda batas
EXCLUDE_JUNK = re.compile(r"gift ?shop|souvenir shop|\bparkir|parking|\bloket\b|ticket|toilet|"
                          r"rumah pribad|private house|tripoint", re.I)
# pintu masuk mall dsb. -> nama induk (lalu digabung oleh dedup spasial)
ENTRANCE = [
    re.compile(r"\s*[-(]?\s*\b(main|side|back|front|alternative|south|north|east|west)?\s*entrance\b.*$", re.I),
    re.compile(r"\s*-\s*pintu masuk.*$", re.I),
    re.compile(r"^pintu masuk( utama)?\s+", re.I),
]
DEDUP_RADIUS_KM = 0.3       # nama mirip (similarity >= 0.8)
DEDUP_SAME_NAME_KM = 0.5    # nama persis sama

WILAYAH_OF = [("Jakarta", "Jakarta"), ("Bogor", "Bogor"), ("Depok", "Depok"),
              ("Tangerang", "Tangerang"), ("Bekasi", "Bekasi")]


def wilayah(kabkota: str) -> str:
    for key, w in WILAYAH_OF:
        if key.lower() in str(kabkota).lower():
            return w
    return str(kabkota)


def map_category(tags: dict, name: str = "") -> str | None:
    """Urutan aturan penting: tag paling spesifik dulu."""
    n = name.lower()
    t = lambda k: str(tags.get(k, "")).lower()
    if t("amenity") == "place_of_worship":
        return "Tempat Ibadah"
    if t("shop") == "mall" or re.search(r"\b(mall|plaza|pasar|square)\b", n):
        return "Pusat Perbelanjaan"
    if t("natural") == "beach" or t("leisure") == "marina" or re.search(r"\b(pantai|pulau|dermaga|pelabuhan)\b", n):
        return "Bahari"
    if (t("leisure") == "nature_reserve" or t("natural") == "peak" or t("waterway") == "waterfall"
            or t("tourism") == "viewpoint"
            or re.search(r"\b(curug|gunung|danau|situ|hutan|kebun raya|air terjun|telaga|bukit)\b", n)):
        return "Cagar Alam"
    if (t("tourism") in ("museum", "gallery") or tags.get("historic")
            or re.search(r"\b(museum|monumen|candi|keraton|kota tua|prasasti|galeri|benteng)\b", n)):
        return "Budaya"
    if (t("tourism") in ("theme_park", "zoo", "aquarium", "attraction")
            or t("leisure") in ("park", "water_park", "garden")):
        return "Taman Hiburan"
    return None


def _parse_price(tags: dict) -> float:
    if str(tags.get("fee", "")).lower() == "no":
        return 0.0
    m = re.search(r"(\d[\d.,]*)", str(tags.get("charge", "")))
    if m:
        try:
            return float(m.group(1).replace(".", "").replace(",", ""))
        except ValueError:
            pass
    return np.nan


TARGET_NAME = re.compile(r"jakarta|kepulauan seribu|bogor|depok|tangerang|bekasi", re.I)
_BOUNDARY_CACHE: dict = {}


def load_boundaries(path: Path) -> list[dict]:
    """Batas kab/kota dari scripts/fetch_boundaries.py, segmen garis per polygon untuk ray casting."""
    key = str(path)
    if key in _BOUNDARY_CACHE:
        return _BOUNDARY_CACHE[key]
    out = []
    if path.exists():
        for b in json.loads(path.read_text(encoding="utf-8")):
            segs = []
            for way in b["ways"]:
                a = np.asarray(way, dtype=float)
                if len(a) >= 2:
                    segs.append(np.column_stack([a[:-1], a[1:]]))  # lat1, lon1, lat2, lon2
            if segs:
                S = np.vstack(segs)
                out.append({"name": b["name"], "segs": S,
                            "bbox": (S[:, [0, 2]].min(), S[:, [1, 3]].min(), S[:, [0, 2]].max(), S[:, [1, 3]].max())})
    _BOUNDARY_CACHE[key] = out
    return out


def point_in_polygon(lat: np.ndarray, lon: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Ray casting even-odd atas seluruh segmen batas (outer + inner), tanpa perlu menyambung ring."""
    y1, x1, y2, x2 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    py, px = lat[:, None], lon[:, None]
    cond = (y1 > py) != (y2 > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        xin = (x2 - x1) * (py - y1) / (y2 - y1) + x1
    return ((cond & (px < xin)).sum(axis=1) % 2) == 1


def kabkota_label(name: str) -> str:
    return "DKI Jakarta" if re.search(r"jakarta|kepulauan seribu", name, re.I) else name


def assign_by_boundary(df: pd.DataFrame, boundaries: list[dict]) -> pd.DataFrame:
    """Label kabkota dari polygon resmi. Titik di luar kab/kota Jabodetabek diberi label None."""
    lat, lon = df["lat"].astype(float).values, df["lon"].astype(float).values
    label = np.array([None] * len(df), dtype=object)
    for b in boundaries:
        s_, w, n, e = b["bbox"]
        cand = np.where((lat >= s_) & (lat <= n) & (lon >= w) & (lon <= e) & (label == None))[0]  # noqa: E711
        for chunk in np.array_split(cand, max(1, len(cand) // 500 + 1)):
            if len(chunk):
                inside = point_in_polygon(lat[chunk], lon[chunk], b["segs"])
                label[chunk[inside]] = b["name"]
    df = df.copy()
    df["kabkota_osm"] = df["kabkota"]
    df["kabkota"] = [kabkota_label(x) if x and TARGET_NAME.search(x) else None for x in label]
    return df


def load_points(path: Path, boundaries_path: Path | None = None) -> pd.DataFrame:
    """CSV mentah fetch_osm.py -> DataFrame (name, lat, lon, kabkota, Wilayah, tags dict).
    Kalau osm_boundaries.json ada, label wilayah diganti hasil point-in-polygon dan titik di luar
    Jabodetabek dibuang."""
    if not path.exists():
        return pd.DataFrame(columns=["osm_id", "name", "lat", "lon", "kabkota", "Wilayah", "tags"])
    df = pd.read_csv(path)
    df["tags"] = df["tags"].apply(lambda s: json.loads(s) if isinstance(s, str) and s else {})
    df = df.drop_duplicates("osm_id")
    boundaries_path = boundaries_path or path.parent / "osm_boundaries.json"
    bounds = load_boundaries(boundaries_path)
    df.attrs["di_luar_wilayah"] = 0
    if bounds:
        df = assign_by_boundary(df, bounds)
        outside = df["kabkota"].isna()
        df.attrs["di_luar_wilayah"] = int(outside.sum())
        df = df[~outside].copy()
    df["Wilayah"] = df["kabkota"].map(wilayah)
    return df


def load_osm_destinations(osm_dir: Path) -> tuple[pd.DataFrame, dict]:
    raw = load_points(osm_dir / "osm_destinations.csv")
    report = {"osm_mentah": int(len(raw) + raw.attrs.get("di_luar_wilayah", 0)),
              "osm_di_luar_wilayah": raw.attrs.get("di_luar_wilayah", 0),
              "label_wilayah": "batas administrasi OSM" if (osm_dir / "osm_boundaries.json").exists() else "query area/bbox"}
    if raw.empty:
        return pd.DataFrame(), report
    raw = raw[~raw["name"].str.match(EXCLUDE_NAME) & ~raw["name"].str.contains(EXCLUDE_ANY)]
    junk = raw["name"].str.contains(EXCLUDE_JUNK)
    report["osm_fasilitas_pendukung_dibuang"] = int(junk.sum())
    raw = raw[~junk].copy()
    raw["_renamed"] = False
    for pat in ENTRANCE:
        new = raw["name"].str.replace(pat, "", regex=True).str.strip(" -()")
        changed = (new != raw["name"]) & (new.str.len() >= 3)
        raw.loc[changed, "name"] = new[changed]
        raw.loc[changed, "_renamed"] = True
    report["osm_pintu_masuk_dinormalisasi"] = int(raw["_renamed"].sum())
    is_local_park = raw["tags"].map(lambda t: t.get("leisure") in ("park", "garden")
                                    and not (t.get("tourism") or t.get("wikidata")))
    local = is_local_park & ~raw["name"].str.contains(PUBLIC_PARK)
    report["osm_taman_lingkungan_dibuang"] = int(local.sum())
    raw = raw[~local]
    raw["Category"] = [map_category(t, n) for t, n in zip(raw["tags"], raw["name"])]
    report["osm_tanpa_kategori"] = int(raw["Category"].isna().sum())
    raw = raw[raw["Category"].notna()]
    # nama sama + jarak < 100 m (mis. node dan way untuk objek yang sama) -> ambil satu
    raw["_key"] = raw["name"].str.lower().str.strip() + "|" + raw["lat"].round(3).astype(str) + "|" + raw["lon"].round(3).astype(str)
    raw = raw.drop_duplicates("_key")
    before = len(raw)
    raw = dedup_spatial(raw)
    report["osm_duplikat_digabung"] = int(before - len(raw))
    out = pd.DataFrame({
        "Place_Id": OSM_ID_OFFSET + np.arange(len(raw)),
        "Place_Name": raw["name"].values,
        "Description": [t.get("description") or f"{c} di {k}. Sumber data: OpenStreetMap."
                        for t, c, k in zip(raw["tags"], raw["Category"], raw["kabkota"])],
        "Category": raw["Category"].values,
        "City": raw["Wilayah"].values,
        "KabKota": raw["kabkota"].values,
        "Price": [_parse_price(t) for t in raw["tags"]],
        "Rating": np.nan,
        "Time_Minutes": np.nan,
        "Lat": raw["lat"].astype(float).values,
        "Long": raw["lon"].astype(float).values,
        "Rating_Count": np.nan,
        "OSM_Id": raw["osm_id"].values,
        "Has_Wikidata": [bool(t.get("wikidata")) for t in raw["tags"]],
        "Source": "osm",
    })
    report["osm_destinasi_bersih"] = int(len(out))
    report["osm_per_wilayah"] = out["City"].value_counts().to_dict()
    report["osm_per_kategori"] = out["Category"].value_counts().to_dict()
    return out, report


GENERIC = {"taman", "museum", "pantai", "wisata", "kota", "pasar", "jakarta", "the", "dan", "di", "of", "park"}


def _norm(s: str) -> str:
    toks = [t for t in re.findall(r"[a-z0-9]+", str(s).lower()) if t not in GENERIC]
    return " ".join(toks)


def name_similarity(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na in nb or nb in na:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _haversine_km(lat, lon, lats, lons) -> np.ndarray:
    lat, lon, lats, lons = map(np.radians, (lat, lon, lats, lons))
    a = np.sin((lats - lat) / 2) ** 2 + np.cos(lat) * np.cos(lats) * np.sin((lons - lon) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def dedup_spatial(raw: pd.DataFrame) -> pd.DataFrame:
    """Gabungkan titik OSM yang merepresentasikan objek sama (node/way ganda, pintu masuk, nama varian).
    Aturan: wilayah sama DAN (nama persis sama & jarak <= 500 m ATAU nama mirip >= 0.8 & jarak <= 300 m).
    Yang dipertahankan: punya wikidata, bukan hasil rename pintu masuk, tag paling lengkap."""
    if raw.empty:
        return raw
    df = raw.copy()
    df["_exact"] = df["name"].map(lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower()))
    df["_prio"] = [(-int(bool(t.get("wikidata"))), int(r), -len(t))
                   for t, r in zip(df["tags"], df.get("_renamed", pd.Series(False, index=df.index)))]
    df = df.sort_values("_prio", kind="stable")
    keep, dropped = [], set()
    for city, g in df.groupby("Wilayah", sort=False):
        idx, lats, lons = list(g.index), g["lat"].astype(float).values, g["lon"].astype(float).values
        names, exact = list(g["name"]), list(g["_exact"])
        for i, ix in enumerate(idx):
            if ix in dropped:
                continue
            keep.append(ix)
            d = _haversine_km(lats[i], lons[i], lats[i + 1:], lons[i + 1:])
            for j in np.where(d <= DEDUP_SAME_NAME_KM)[0]:
                jx = idx[i + 1 + j]
                if jx in dropped:
                    continue
                if exact[i] == exact[i + 1 + j] or (d[j] <= DEDUP_RADIUS_KM
                                                   and name_similarity(names[i], names[i + 1 + j]) >= 0.8):
                    dropped.add(jx)
    return df.loc[[i for i in raw.index if i in set(keep)]].drop(columns=["_exact", "_prio"])


def merge_with_kaggle(kaggle: pd.DataFrame, osm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Destinasi OSM yang cocok (nama mirip + jarak <= 500 m) dengan Kaggle dianggap objek yang sama:
    atribut Kaggle dipertahankan, OSM-nya dibuang. Sisanya ditambahkan sebagai destinasi baru."""
    kaggle = kaggle.copy()
    kaggle["Source"] = "kaggle"
    kaggle["KabKota"] = kaggle.get("KabKota", "DKI Jakarta")
    kaggle["Has_Wikidata"] = False
    if osm.empty:
        return kaggle, {"cocok_kaggle_osm": 0}
    D = haversine_matrix_km_pair(kaggle["Lat"].values, kaggle["Long"].values, osm["Lat"].values, osm["Long"].values)
    matched_osm = set()
    for i, kname in enumerate(kaggle["Place_Name"].values):
        near = np.where(D[i] <= MATCH_MAX_KM)[0]
        best, best_sim = None, 0.0
        for j in near:
            s = name_similarity(kname, osm["Place_Name"].iat[j])
            if s > best_sim:
                best, best_sim = j, s
        if best is not None and best_sim >= MATCH_MIN_SIM:
            matched_osm.add(best)
            kaggle.iloc[i, kaggle.columns.get_loc("Source")] = "kaggle+osm"
    extra = osm.drop(index=osm.index[list(matched_osm)])
    merged = pd.concat([kaggle, extra], ignore_index=True)
    return merged, {"cocok_kaggle_osm": len(matched_osm), "osm_ditambahkan": int(len(extra))}


def haversine_matrix_km_pair(lat1, lon1, lat2, lon2) -> np.ndarray:
    from .geo import haversine_km

    return haversine_km(np.asarray(lat1)[:, None], np.asarray(lon1)[:, None],
                        np.asarray(lat2)[None, :], np.asarray(lon2)[None, :])
