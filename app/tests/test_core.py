"""White-box test untuk logika inti pipeline (sesuai rencana 2.7.3).

Jalankan dari folder app/:  python -m pytest -v
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import ahp
from src.clustering import evaluate, k_distance, knee_point, run_dbscan
from src.context_builder import build_naive_context, count_tokens
from src.data_prep import prepare
from src.geo import haversine_km
from src.pipeline import recommend
from src.clustering import cluster_destinations


# ------------------------------------------------------------ (1) Haversine & DBSCAN
def test_haversine_zero_and_symmetry():
    assert haversine_km(-6.2, 106.8, -6.2, 106.8) == pytest.approx(0.0)
    a = haversine_km(-6.1754, 106.8272, -6.9175, 107.6191)
    b = haversine_km(-6.9175, 107.6191, -6.1754, 106.8272)
    assert a == pytest.approx(b)


def test_haversine_known_distance():
    # Monas (Jakarta) ke Alun-alun Bandung, garis lurus sekitar 118 km
    d = haversine_km(-6.1754, 106.8272, -6.9217, 107.6071)
    assert 110 < d < 125


def test_haversine_one_degree_latitude():
    # 1 derajat lintang = 2*pi*R/360 = 111,19 km
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.195, abs=0.01)


def test_dbscan_two_groups_and_noise():
    rng = np.random.default_rng(0)
    g1 = np.column_stack([-6.20 + rng.normal(0, 0.002, 10), 106.80 + rng.normal(0, 0.002, 10)])
    g2 = np.column_stack([-6.30 + rng.normal(0, 0.002, 10), 106.95 + rng.normal(0, 0.002, 10)])
    noise = np.array([[-6.60, 107.30]])
    pts = np.vstack([g1, g2, noise])
    labels = run_dbscan(pts[:, 0], pts[:, 1], eps_km=1.0, min_pts=4)
    assert len(set(labels) - {-1}) == 2
    assert labels[-1] == -1
    m = evaluate(pts[:, 0], pts[:, 1], labels)
    assert m["silhouette"] > 0.9


def test_knee_point_on_elbow_curve():
    y = np.array([0.1] * 20 + [0.2, 0.5, 1.0, 2.0, 4.0])
    idx, val = knee_point(y)
    assert 18 <= idx <= 22


def test_k_distance_sorted():
    rng = np.random.default_rng(1)
    kd = k_distance(-6.2 + rng.normal(0, 0.05, 30), 106.8 + rng.normal(0, 0.05, 30), k=4)
    assert np.all(np.diff(kd) >= 0)


# ------------------------------------------------------------ (2) AHP & CR
def test_ahp_textbook_consistent_matrix():
    A = np.array([[1, 2, 4], [1 / 2, 1, 2], [1 / 4, 1 / 2, 1]])
    r = ahp.compute_ahp(A)
    assert r.weights == pytest.approx([4 / 7, 2 / 7, 1 / 7], abs=1e-6)
    assert r.lambda_max == pytest.approx(3.0, abs=1e-6)
    assert r.cr == pytest.approx(0.0, abs=1e-6)


def test_ahp_inconsistent_matrix_detected():
    A = np.array([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert ahp.compute_ahp(A).cr >= 0.1


@pytest.mark.parametrize("preset", list(ahp.PRESET_IMPORTANCE.keys()))
def test_all_presets_consistent_and_reciprocal(preset):
    r = ahp.get_preset(preset)
    assert r.weights.sum() == pytest.approx(1.0)
    assert np.allclose(r.matrix * r.matrix.T, 1.0)
    assert r.cr < 0.1


def test_cost_criteria_inverted():
    df = pd.DataFrame({"Rating": [4, 4], "Rating_Count": [10, 10], "Category": ["Budaya"] * 2,
                       "Local_Density": [3, 3], "Dist_To_Center_Km": [1, 1],
                       "Price": [0, 100000], "Time_Minutes": [60, 60]})
    scored, _, _ = ahp.score(df, "Budaya")
    assert scored.iloc[0]["Price"] == 0  # yang lebih murah harus di atas


# ------------------------------------------------------------ (3) Data & konteks LLM
@pytest.fixture(scope="module")
def data():
    return prepare(region="lima_kota")


def test_prepare_no_missing_and_outliers_removed(data):
    d = data.destinations
    assert d["Time_Minutes"].isna().sum() == 0
    assert 9 not in set(d["Place_Id"])  # Pelabuhan Marina (koordinat Batam)
    assert not any(c.startswith("Unnamed") for c in d.columns)


@pytest.fixture(scope="module")
def rec(data):
    cl = cluster_destinations(data.destinations, "per_kota")
    return recommend(cl.df, "Yogyakarta", "Budaya", 5, use_llm=False)


def test_structured_context_only_contains_recommendations(rec):
    ctx = json.loads(rec.structured_context)
    names = [x["nama"] for x in ctx["rekomendasi"]]
    assert names == list(rec.recs["Place_Name"])
    assert len(names) == 5
    for item in ctx["rekomendasi"]:
        assert len(item["ringkasan"]) <= 160  # bukan deskripsi mentah penuh


def test_recommendations_from_single_cluster(rec):
    assert rec.recs["Cluster_Id"].nunique() == 1
    assert rec.chosen_cluster != "NOISE"


def test_token_reduction_positive(rec):
    assert rec.tokens["structured_prompt_tokens"] < rec.tokens["naive_prompt_tokens"]
    assert rec.tokens["token_reduction_rate_%"] > 90


def test_template_narrative_grounded(rec):
    assert rec.llm_result.mode == "template"
    assert rec.grounding["grounded"]
