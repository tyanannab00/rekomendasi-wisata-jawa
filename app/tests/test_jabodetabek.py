"""Test mode Jabodetabek (Kaggle Jakarta + OSM) memakai data OSM SINTETIS di tests/fixtures/osm."""
from pathlib import Path

import pytest

from src import ahp, osm, trip
from src.clustering import cluster_destinations
from src.data_prep import prepare
from src.intent import parse_keywords

FIX = Path(__file__).parent / "fixtures" / "osm"


@pytest.fixture(scope="module")
def prep():
    return prepare(region="jabodetabek", osm_dir=FIX)


def test_category_mapping():
    assert osm.map_category({"amenity": "place_of_worship"}, "Masjid Istiqlal") == "Tempat Ibadah"
    assert osm.map_category({"tourism": "museum"}, "Museum Nasional") == "Budaya"
    assert osm.map_category({"leisure": "park"}, "Taman Suropati") == "Taman Hiburan"
    assert osm.map_category({"waterway": "waterfall"}, "Curug Leuwi Hejo") == "Cagar Alam"
    assert osm.map_category({"shop": "mall"}, "Grand Indonesia") == "Pusat Perbelanjaan"
    assert osm.map_category({"amenity": "cafe"}, "Kopi Kenangan") is None


def test_merge_dedup_and_sources(prep):
    r = prep.report
    assert r["cocok_kaggle_osm"] >= 5  # 5 duplikat sengaja di fixture
    assert set(prep.destinations["City"]) == {"Jakarta", "Bogor", "Depok", "Tangerang", "Bekasi"}
    assert not prep.destinations["Place_Name"].str.startswith("RPTRA").any()  # taman lingkungan dibuang


def test_osm_rows_imputed_and_flagged(prep):
    d = prep.destinations
    assert d[["Price", "Rating", "Time_Minutes", "Rating_Count"]].isna().sum().sum() == 0
    assert (~d.loc[d["Source"] == "osm", "Data_Lengkap"]).all()


def test_accessibility_features(prep):
    d = prep.destinations
    assert d["Dist_Transit_Km"].notna().all() and (d["Dist_Transit_Km"] >= 0).all()
    assert d["Hotels_1km"].notna().all()


def test_ahp_nine_criteria_and_emphasis(prep):
    cl = cluster_destinations(prep.destinations, "per_kota").df
    scored, res, _ = ahp.score(cl[cl["City"] == "Jakarta"], "Budaya", ["harga", "akses_transportasi"])
    assert len(res.keys) == 9 and res.cr < 0.1 and res.adjusted
    base = ahp.get_preset("Budaya", res.keys)
    assert res.weight_of("harga") > base.weight_of("harga")
    assert res.weight_of("akses_transportasi") > base.weight_of("akses_transportasi")


@pytest.mark.parametrize("preset", list(ahp.PRESET_IMPORTANCE))
def test_every_emphasis_combination_stays_consistent(preset):
    from itertools import combinations
    keys = [k for k in ahp.CRITERIA_KEYS if k != "kesesuaian_kategori"]
    for combo in combinations(keys, 2):
        assert ahp.get_weights(preset, ahp.CRITERIA_KEYS, list(combo)).cr < 0.1


def test_intent_jabodetabek_region():
    it = parse_keywords("weekend ke bogor wisata alam yang murah dan bisa naik KRL, sekalian nginep", "jabodetabek")
    assert it.city == "Bogor" and not it.out_of_scope
    assert it.emphasis == ["harga", "akses_transportasi", "akomodasi"]
    far = parse_keywords("mau ke bandung lihat alam", "jabodetabek")
    assert far.out_of_scope and far.city == "Bogor"


def test_trip_with_hotels_and_emphasis(prep):
    cl = cluster_destinations(prep.destinations, "per_kota").df
    it = parse_keywords("jalan-jalan di jakarta lihat museum, murah, sekalian nginep", "jabodetabek")
    main, alts = trip.run(cl, it, api_key="", hotels=prep.hotels)
    assert main.city == "Jakarta" and "harga" in main.emphasis
    assert not main.hotels.empty and len(main.hotels) == 3
    assert main.grounding["grounded"]
    assert all(a.city != "Jakarta" for a in alts)


def test_boundary_relabel_and_drop_outside(tmp_path):
    import json
    import shutil

    for f in ["osm_destinations.csv", "osm_hotels.csv", "osm_transit.csv"]:
        shutil.copy(FIX / f, tmp_path / f)
    # satu polygon "Kota Depok" (kotak di sekitar pusat Depok) dan satu wilayah luar Jabodetabek
    box = lambda s, w, n, e: [[[s, w], [n, w], [n, e], [s, e], [s, w]]]
    (tmp_path / "osm_boundaries.json").write_text(json.dumps([
        {"name": "Kota Depok", "osm_id": 1, "ways": box(-6.47, 106.75, -6.33, 106.89)},
        {"name": "Kabupaten Cianjur", "osm_id": 2, "ways": box(-7.5, 106.9, -6.6, 107.5)},
    ]))
    pts = osm.load_points(tmp_path / "osm_destinations.csv")
    assert set(pts["kabkota"]) == {"Kota Depok"}
    assert pts.attrs["di_luar_wilayah"] > 0
    assert ((pts["lat"] > -6.47) & (pts["lat"] < -6.33)).all()


def test_osm_junk_dan_dedup():
    import pandas as pd
    from src import osm
    rows = [
        ("ITC Depok", -6.3920, 106.8230, {"shop": "mall"}),
        ("ITC Depok (Side Entrance)", -6.3925, 106.8233, {"entrance": "yes"}),
        ("D'Mall Depok", -6.3900, 106.8300, {"shop": "mall", "wikidata": "Q1"}),
        ("D Mall", -6.3902, 106.8301, {"shop": "mall"}),
        ("Gunung Batu", -6.60, 106.70, {"natural": "peak"}),
        ("Gunung Batu", -6.70, 106.90, {"natural": "peak"}),  # jauh -> objek beda
        ("Kebun Raya Gift Shop", -6.5970, 106.7990, {"shop": "gift"}),
        ("Toko Merah", -6.1340, 106.8130, {"historic": "building"}),
    ]
    raw = pd.DataFrame([{"name": n, "lat": a, "lon": b, "tags": t, "Wilayah": "Depok"} for n, a, b, t in rows])
    assert raw["name"].str.contains(osm.EXCLUDE_JUNK).tolist() == [False] * 6 + [True, False]
    raw = raw[~raw["name"].str.contains(osm.EXCLUDE_JUNK)].copy()
    raw["_renamed"] = False
    for pat in osm.ENTRANCE:
        new = raw["name"].str.replace(pat, "", regex=True).str.strip(" -()")
        raw.loc[new != raw["name"], "_renamed"] = True
        raw["name"] = new
    out = osm.dedup_spatial(raw)
    names = out["name"].tolist()
    assert names.count("ITC Depok") == 1 and names.count("Gunung Batu") == 2
    assert "D'Mall Depok" in names and "D Mall" not in names  # yang punya wikidata dipertahankan
    assert "Toko Merah" in names


def test_lima_kota_enrich_hotel_transit(monkeypatch):
    """Mode 5 kota: destinasi tetap 100% Kaggle, OSM hanya menambah fitur C8/C9."""
    from src import config
    monkeypatch.setattr(config, "ACCESS_DIR_LIMA", FIX)
    r = prepare(region="lima_kota")
    d = r.destinations
    assert set(d["Source"]) == {"kaggle"} and d["Data_Lengkap"].all()
    assert set(d["City"]) == {"Jakarta", "Bandung", "Semarang", "Yogyakarta", "Surabaya"}
    assert d["Dist_Transit_Km"].notna().all() and "Hotels_1km" in d
    assert len(ahp.active_keys(cluster_destinations(d, "per_kota").df)) == 9
    assert ahp.region_keys("lima_kota") == ahp.CRITERIA_KEYS
    monkeypatch.setattr(config, "ACCESS_DIR_LIMA", FIX / "tidak_ada")
    d7 = prepare(region="lima_kota").destinations
    assert len(ahp.active_keys(cluster_destinations(d7, "per_kota").df)) == 7


def test_near_duplicate_spelling():
    import pandas as pd
    df = pd.DataFrame({"Place_Name": ["Taman Hutan Raya Ir. H. Djuanda", "Taman Hutan Raya Ir. H. Juanda",
                                      "Gedung Sate", "Museum Gedung Sate"],
                       "Lat": [-6.857, -6.856, -6.902, -6.902], "Long": [107.630, 107.631, 107.619, 107.619]})
    out = trip._drop_near_duplicates(df)
    assert list(out["Place_Name"]) == ["Taman Hutan Raya Ir. H. Djuanda", "Gedung Sate", "Museum Gedung Sate"]
