"""Fitur aksesibilitas per destinasi dari data OSM:
- Dist_Transit_Km      : jarak ke stasiun KRL/MRT/LRT atau halte TransJakarta terdekat
- Nearest_Transit      : nama titik transit terdekat
- Hotels_1km           : jumlah akomodasi dalam radius HOTEL_RADIUS_KM
Dipakai sebagai kriteria AHP tambahan (C8 akses transportasi, C9 ketersediaan akomodasi).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from . import config

R = config.EARTH_RADIUS_KM


def _tree(points: pd.DataFrame) -> BallTree:
    return BallTree(np.radians(points[["lat", "lon"]].values.astype(float)), metric="haversine")


def add_features(dest: pd.DataFrame, transit: pd.DataFrame, hotels: pd.DataFrame,
                 hotel_radius_km: float = config.HOTEL_RADIUS_KM) -> pd.DataFrame:
    dest = dest.copy()
    X = np.radians(dest[["Lat", "Long"]].values.astype(float))
    if transit is not None and len(transit):
        d, idx = _tree(transit).query(X, k=1)
        dest["Dist_Transit_Km"] = d[:, 0] * R
        dest["Nearest_Transit"] = transit["name"].values[idx[:, 0]]
    else:
        dest["Dist_Transit_Km"] = np.nan
        dest["Nearest_Transit"] = None
    if hotels is not None and len(hotels):
        dest["Hotels_1km"] = _tree(hotels).query_radius(X, r=hotel_radius_km / R, count_only=True)
    else:
        dest["Hotels_1km"] = np.nan
    return dest


_HOTEL_STOP = {"hotel", "the", "by", "and", "&", "inn", "resort", "residence", "suites", "suite", "guest", "house",
               "guesthouse", "homestay", "jakarta", "bandung", "semarang", "yogyakarta", "jogja", "surabaya",
               "bogor", "depok", "tangerang", "bekasi"}


def _hotel_key(name: str) -> str:
    import re
    toks = [t for t in re.findall(r"[a-z0-9]+", str(name).lower()) if t not in _HOTEL_STOP]
    return " ".join(sorted(toks)) or str(name).lower()


def nearest_hotels(hotels: pd.DataFrame, lat: float, lon: float, k: int = 3) -> pd.DataFrame:
    if hotels is None or hotels.empty:
        return pd.DataFrame()
    kk = min(k * 3, len(hotels))  # ambil lebih banyak lalu buang nama kembar (mis. "X Hotel" vs "Hotel X Bandung")
    d, idx = _tree(hotels).query(np.radians([[lat, lon]]), k=kk)
    out = hotels.iloc[idx[0]].copy()
    out["Dist_Km"] = d[0] * R
    out = out[~out["name"].str.contains(r"\bkost?\b|kos-kosan|boarding", case=False, regex=True)]  # bukan akomodasi wisata
    out = out[~out["name"].map(_hotel_key).duplicated()].head(k)
    out["Stars"] = [t.get("stars") if isinstance(t, dict) else None for t in out["tags"]]
    out["Type"] = [t.get("tourism") if isinstance(t, dict) else None for t in out["tags"]]
    return out[["name", "lat", "lon", "kabkota", "Dist_Km", "Stars", "Type"]]
