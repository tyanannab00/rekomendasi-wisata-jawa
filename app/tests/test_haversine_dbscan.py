"""White-box: DBSCAN scikit-learn benar-benar memakai jarak Haversine yang sama dengan Persamaan (2.6)-(2.8) di geo.py."""
import numpy as np
from sklearn.metrics.pairwise import haversine_distances

from src import config
from src.clustering import run_dbscan
from src.geo import haversine_matrix_km

LAT = np.array([-6.90, -6.90, -6.90, -6.90])
LON = np.array([107.600, 107.603, 107.606, 107.650])  # tiga titik berdekatan (~0,33 km) dan satu titik jauh (~5,5 km)


def test_sklearn_haversine_equals_manual_formula():
    manual = haversine_matrix_km(LAT, LON)
    sk = haversine_distances(np.radians(np.column_stack([LAT, LON]))) * config.EARTH_RADIUS_KM
    assert np.allclose(manual, sk, atol=1e-9)


def test_dbscan_eps_in_km_is_converted_to_radian():
    labels = run_dbscan(LAT, LON, eps_km=1.0, min_pts=3)
    assert len(set(labels[:3])) == 1 and labels[0] != -1   # tiga titik dekat satu klaster
    assert labels[3] == -1                                  # titik 5,5 km menjadi noise
    assert (run_dbscan(LAT, LON, eps_km=0.2, min_pts=3) == -1).all()  # eps 0,2 km: semua noise
