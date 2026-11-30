"""Haversine Formula (Persamaan 2.6 - 2.8). Ditulis manual supaya bisa di-white-box test."""
from __future__ import annotations

import numpy as np

from .config import EARTH_RADIUS_KM


def haversine_km(lat1, lon1, lat2, lon2):
    """Jarak great-circle dalam km. Input derajat desimal, bisa scalar atau array."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = phi2 - phi1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2) ** 2  # (2.6)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))  # (2.7)
    return EARTH_RADIUS_KM * c  # (2.8)


def haversine_matrix_km(lat, lon) -> np.ndarray:
    """Matriks jarak n x n (km)."""
    lat = np.asarray(lat)[:, None]
    lon = np.asarray(lon)[:, None]
    return haversine_km(lat, lon, lat.T, lon.T)


def mean_pairwise_km(lat, lon) -> float:
    """Rata-rata jarak antar semua pasangan titik. Dipakai untuk metrik kekompakan rekomendasi."""
    n = len(lat)
    if n < 2:
        return 0.0
    m = haversine_matrix_km(lat, lon)
    return float(m[np.triu_indices(n, k=1)].mean())
