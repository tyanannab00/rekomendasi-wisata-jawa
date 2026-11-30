"""Lapisan spasial: DBSCAN dengan metrik Haversine + penentuan eps via K-Distance + evaluasi klaster.

Mode:
- per_kota : DBSCAN dijalankan terpisah untuk tiap kota (dipakai aplikasi)
- global   : DBSCAN pada seluruh 5 kota sekaligus (pembanding di BAB IV)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import BallTree, NearestNeighbors

from . import config
from .geo import haversine_km, haversine_matrix_km

R = config.EARTH_RADIUS_KM


# ---------------------------------------------------------------- K-Distance & eps
def k_distance(lat, lon, k: int = config.MIN_PTS) -> np.ndarray:
    """Jarak (km) ke tetangga ke-k (tidak termasuk diri sendiri), diurutkan naik."""
    X = np.radians(np.column_stack([lat, lon]))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="haversine").fit(X)
    dist, _ = nn.kneighbors(X)
    return np.sort(dist[:, -1] * R)


def knee_point(sorted_dist: np.ndarray) -> tuple[int, float]:
    """Persamaan 2.2: titik dengan jarak tegak lurus terbesar ke garis p1 -> pn."""
    n = len(sorted_dist)
    x = np.arange(n, dtype=float)
    # normalisasi sumbu supaya skala index vs km sebanding
    xn = x / max(x[-1], 1)
    span = sorted_dist[-1] - sorted_dist[0]
    yn = (sorted_dist - sorted_dist[0]) / (span if span > 0 else 1)
    p1 = np.array([xn[0], yn[0]])
    v = np.array([xn[-1], yn[-1]]) - p1
    pts = np.column_stack([xn, yn]) - p1
    d_line = np.abs(pts[:, 0] * v[1] - pts[:, 1] * v[0]) / np.linalg.norm(v)
    idx = int(np.argmax(d_line))
    return idx, float(sorted_dist[idx])


# ---------------------------------------------------------------- grid search eps
EPS_GRID_KM = [0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
MAX_NOISE = 0.30  # batas rasio noise supaya Silhouette tidak "dimenangkan" dengan membuang titik
# batas porsi klaster terbesar: pada data padat, eps besar membuat hampir semua titik "menyambung" jadi
# satu klaster raksasa (chaining). Silhouette bisa tinggi tapi klaster tidak berguna untuk itinerary.
MAX_CLUSTER_SHARE = 0.50


def sweep_eps(lat, lon, min_pts: int = config.MIN_PTS, grid=EPS_GRID_KM) -> pd.DataFrame:
    rows = []
    for eps in grid:
        labels = run_dbscan(lat, lon, eps, min_pts)
        rows.append({"eps_km": eps, **evaluate(lat, lon, labels)})
    return pd.DataFrame(rows)


def select_eps(sweep: pd.DataFrame, max_noise: float = MAX_NOISE,
               max_share: float = MAX_CLUSTER_SHARE) -> float | None:
    """eps dengan Silhouette tertinggi, syarat: noise <= max_noise, klaster >= 2, klaster terbesar
    <= max_share dari seluruh titik. Kalau tidak ada yang memenuhi, syarat klaster terbesar dilonggarkan."""
    base = sweep[(sweep["rasio_noise"] <= max_noise) & (sweep["n_klaster"] >= 2) & sweep["silhouette"].notna()]
    ok = base[base["klaster_terbesar"] <= max_share] if "klaster_terbesar" in base else base
    if ok.empty:
        ok = base
    if ok.empty:
        return None
    return float(ok.sort_values(["silhouette", "n_klaster"], ascending=False).iloc[0]["eps_km"])


# ---------------------------------------------------------------- DBSCAN
def run_dbscan(lat, lon, eps_km: float, min_pts: int = config.MIN_PTS) -> np.ndarray:
    X = np.radians(np.column_stack([lat, lon]))
    model = DBSCAN(eps=eps_km / R, min_samples=min_pts, metric="haversine", algorithm="ball_tree")
    return model.fit_predict(X)


HDBSCAN_MIN_CLUSTER = 5  # ukuran klaster minimum (setara 1 itinerary 5 destinasi)


def run_hdbscan(lat, lon, min_pts: int = config.MIN_PTS, min_cluster_size: int = HDBSCAN_MIN_CLUSTER) -> np.ndarray:
    """HDBSCAN (Campello et al., 2013): DBSCAN hierarkis tanpa parameter eps, tahan terhadap kepadatan
    yang bervariasi. min_samples = MinPts (Pers. 2.1) supaya sebanding dengan DBSCAN."""
    from sklearn.cluster import HDBSCAN

    X = np.radians(np.column_stack([lat, lon]))
    if len(X) < min_cluster_size:
        return np.full(len(X), -1)
    model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_pts, metric="haversine", copy=True)
    return model.fit_predict(X)


def _project_km(lat, lon) -> np.ndarray:
    """Proyeksi equirectangular lokal ke km, dipakai DBI & CHI (butuh ruang Euclidean)."""
    lat0 = np.radians(np.mean(lat))
    x = R * np.radians(lon) * np.cos(lat0)
    y = R * np.radians(lat)
    return np.column_stack([x, y])


def evaluate(lat, lon, labels) -> dict:
    labels = np.asarray(labels)
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    out = {
        "n_titik": int(len(labels)),
        "n_klaster": int(n_clusters),
        "n_noise": int((~mask).sum()),
        "rasio_noise": round(float((~mask).mean()), 4),
        "klaster_terbesar": round(float(np.bincount(labels[mask]).max() / len(labels)), 4) if mask.any() else 0.0,
        "silhouette": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
    }
    if n_clusters >= 2 and mask.sum() > n_clusters:
        lat_c, lon_c, lab_c = np.asarray(lat)[mask], np.asarray(lon)[mask], labels[mask]
        D = haversine_matrix_km(lat_c, lon_c)
        out["silhouette"] = round(float(silhouette_score(D, lab_c, metric="precomputed")), 4)
        P = _project_km(lat_c, lon_c)
        out["davies_bouldin"] = round(float(davies_bouldin_score(P, lab_c)), 4)
        out["calinski_harabasz"] = round(float(calinski_harabasz_score(P, lab_c)), 2)
    return out


# ---------------------------------------------------------------- fitur spasial per destinasi
def spatial_features(lat, lon, labels, eps_km: float) -> pd.DataFrame:
    """Kepadatan lokal (jumlah tetangga dalam eps) & jarak ke pusat klaster (km)."""
    lat, lon, labels = np.asarray(lat), np.asarray(lon), np.asarray(labels)
    X = np.radians(np.column_stack([lat, lon]))
    tree = BallTree(X, metric="haversine")
    density = tree.query_radius(X, r=eps_km / R, count_only=True) - 1

    dist_center = np.full(len(lat), np.nan)
    for c in set(labels) - {-1}:
        m = labels == c
        clat, clon = lat[m].mean(), lon[m].mean()
        dist_center[m] = haversine_km(lat[m], lon[m], clat, clon)
    return pd.DataFrame({"Local_Density": density, "Dist_To_Center_Km": dist_center})


@dataclass
class ClusterResult:
    df: pd.DataFrame  # destinasi + Cluster + fitur spasial
    metrics: pd.DataFrame  # metrik per unit (kota / global)
    kdist: dict = field(default_factory=dict)  # unit -> (sorted_dist, knee_idx, eps)
    sweeps: dict = field(default_factory=dict)  # unit -> DataFrame sweep eps


def cluster_destinations(
    df: pd.DataFrame, mode: str = "per_kota", eps_override: dict | float | None = None,
    min_pts: int = config.MIN_PTS, eps_method: str = "grid", max_noise: float = MAX_NOISE,
) -> ClusterResult:
    """Jalankan DBSCAN sesuai mode.

    eps_method: "knee" (K-Distance, Pers. 2.2) atau "grid" (Silhouette maksimum dengan batas noise).
    eps_override: float (semua unit) atau dict {unit: eps_km}, mengalahkan eps_method.
    """
    df = df.copy()
    units = [("Global", df.index)] if mode == "global" else [
        (city, df.index[df["City"] == city]) for city in df["City"].unique()
    ]
    rows, kdist, sweeps = [], {}, {}
    df["Cluster"] = -1
    df["Local_Density"] = 0
    df["Dist_To_Center_Km"] = np.nan

    for unit, idx in units:
        sub = df.loc[idx]
        kd = k_distance(sub["Lat"].values, sub["Long"].values, k=min_pts)
        knee_idx, eps_knee = knee_point(kd)
        sw = sweep_eps(sub["Lat"].values, sub["Long"].values, min_pts)
        sweeps[unit] = sw
        eps_grid = select_eps(sw, max_noise)
        eps_auto = eps_knee if (eps_method == "knee" or eps_grid is None) else eps_grid
        if isinstance(eps_override, dict) and unit in eps_override:
            eps, source = float(eps_override[unit]), "manual"
        elif isinstance(eps_override, (int, float)) and eps_override:
            eps, source = float(eps_override), "manual"
        else:
            eps = eps_auto
            source = "knee" if (eps_method == "knee" or eps_grid is None) else "grid"
        kdist[unit] = (kd, knee_idx, eps_knee)

        if eps_method == "hdbscan" and not eps_override:
            labels = run_hdbscan(sub["Lat"].values, sub["Long"].values, min_pts)
            source = "hdbscan"
            eps = eps_grid or eps_knee  # radius untuk fitur kepadatan lokal
        else:
            labels = run_dbscan(sub["Lat"].values, sub["Long"].values, eps, min_pts)
        feats = spatial_features(sub["Lat"].values, sub["Long"].values, labels, eps)
        prefix = "G" if mode == "global" else unit[:3].upper()
        df.loc[idx, "Cluster"] = labels
        df.loc[idx, "Cluster_Id"] = [f"{prefix}-{l}" if l != -1 else "NOISE" for l in labels]
        df.loc[idx, "Local_Density"] = feats["Local_Density"].values
        df.loc[idx, "Dist_To_Center_Km"] = feats["Dist_To_Center_Km"].values

        m = evaluate(sub["Lat"].values, sub["Long"].values, labels)
        rows.append({"unit": unit, "eps_km": round(eps, 3), "sumber_eps": source,
                     "eps_knee_km": round(eps_knee, 3), "min_pts": min_pts, **m})

    metrics = pd.DataFrame(rows)
    df["Cluster"] = df["Cluster"].astype(int)
    return ClusterResult(df=df, metrics=metrics, kdist=kdist, sweeps=sweeps)
