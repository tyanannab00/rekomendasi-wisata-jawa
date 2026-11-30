"""Test Mode Wisatawan: intent parsing, trip planner, media matching."""
import pytest

from src import trip
from src.clustering import cluster_destinations
from src.data_prep import prepare
from src.intent import parse_keywords
from src.media import _title_matches


def test_intent_out_of_scope_malang_to_surabaya():
    it = parse_keywords("mau ke malang, pengen ke pantai tapi tetep pengen strolling di daerah perkotaannya", "lima_kota")
    assert it.out_of_scope and it.requested_place == "Malang" and it.city == "Surabaya"
    assert it.categories[:2] == ["Bahari", "Taman Hiburan"]


def test_intent_alias_budget_and_n():
    it = parse_keywords("3 tempat bersejarah di jogja budget 50rb", "lima_kota")
    assert it.city == "Yogyakarta" and not it.out_of_scope
    assert it.categories == ["Budaya"] and it.budget_max == 50000 and it.n == 3


def test_intent_city_name_alone_is_not_category():
    assert parse_keywords("liburan ke kota bandung lihat museum", "lima_kota").categories == ["Budaya"]


def test_intent_no_city():
    it = parse_keywords("tempat seru buat keluarga", "lima_kota")
    assert it.city is None and it.categories == ["Taman Hiburan"]


@pytest.fixture(scope="module")
def clustered():
    return cluster_destinations(prepare(region="lima_kota").destinations, "per_kota").df


def test_plan_respects_budget_and_categories(clustered):
    it = parse_keywords("bandung alam sejuk dan belanja budget 20rb", "lima_kota")
    plan = trip.plan_trip(clustered, it.city, it.categories, it.n, it.budget_max)
    assert (plan.items["Price"] <= 20000).all()
    assert set(it.categories) <= set(plan.items["Category"])
    assert all(cr < 0.1 for _, cr in plan.presets.values())


def test_plan_schedule_monotonic(clustered):
    plan = trip.plan_trip(clustered, "Yogyakarta", ["Budaya"], 5)
    starts = list(plan.items["Start"])
    assert starts == sorted(starts) and starts[0] == "08:00"


def test_run_gives_alternatives_in_other_cities(clustered):
    it = parse_keywords("mau ke malang, pengen ke pantai", "lima_kota")
    main, alts = trip.run(clustered, it, api_key="")
    assert main.city == "Surabaya"
    assert alts and all(a.city != "Surabaya" for a in alts)
    assert main.grounding["grounded"] and main.tokens["reduction_%"] > 90


def test_media_title_guard():
    assert _title_matches("Museum Benteng Vredeburg Yogyakarta", "Benteng Vredeburg")
    assert not _title_matches("Taman Prestasi", "Taman Bungkul")


def test_time_and_unsupported_parsing():
    from src.intent import parse_keywords
    it = parse_keywords("mulai jam 10 di Semarang sampai malam", region="lima_kota")
    assert it.start_hour == 10 and it.end_hour == 20.0 and not it.sunset
    it = parse_keywords("Jakarta belanja, sorenya sunsetan di pantai", region="lima_kota")
    assert it.sunset and it.end_hour == 17.5 and "Bahari" in it.categories
    assert parse_keywords("ngopi di coffee shop Bandung", region="lima_kota").interests == ["kafe"]
    assert parse_keywords("kulineran di Bandung", region="lima_kota").interests == ["kuliner"]
    assert parse_keywords("kulineran di Bandung", region="lima_kota").categories == []
    assert parse_keywords("karaoke di Jakarta", region="lima_kota").unsupported == ["hiburan malam"]
    assert parse_keywords("wisata di Jawa Barat, di situ ada apa", region="lima_kota").interests == []
    it = parse_keywords("1 hari di Bandung dari pagi sampai sore", region="lima_kota")
    assert not it.n_explicit and it.start_hour == 8 and it.end_hour == 17.5


def test_sunset_puts_beach_last_and_fills_day():
    from src import config
    from src.clustering import cluster_destinations
    from src.data_prep import prepare
    from src.intent import parse_keywords
    p = prepare(region="lima_kota")
    c = cluster_destinations(p.destinations, "per_kota").df
    plan, _ = trip.run(c, parse_keywords("Jakarta belanja, sorenya sunsetan di pantai", region="lima_kota"), api_key="")
    assert plan.items["Category"].iloc[-1] == "Bahari" and plan.items["End"].iloc[-1] >= "16:00"
    plan, _ = trip.run(c, parse_keywords("Seharian di Jogja sampai sore", region="lima_kota"), api_key="")
    assert len(plan.items) > 5 and plan.items["End"].iloc[-1] >= "15:30"


def test_interest_matching_picks_matching_places():
    from src.clustering import cluster_destinations
    from src.data_prep import prepare
    p = prepare(region="lima_kota")
    c = cluster_destinations(p.destinations, "per_kota").df
    plan, _ = trip.run(c, parse_keywords("kulineran di Bandung", region="lima_kota"), api_key="")
    assert sum(bool(x) for x in plan.items["Interests_Matched"]) >= 3  # ~60% itinerary sesuai minat
    plan, _ = trip.run(c, parse_keywords("masjid bersejarah di Semarang", region="lima_kota"), api_key="")
    assert sum("masjid" in x for x in plan.items["Interests_Matched"]) == 2  # Kaggle Semarang cuma punya 2 masjid
    plan, _ = trip.run(c, parse_keywords("sunset di Bandung", region="lima_kota"), api_key="")
    assert plan.items["Category"].iloc[-1] in ("Bahari", "Cagar Alam") and plan.notes  # pengganti sunset
    plan, _ = trip.run(c, parse_keywords("ngopi di Jakarta", region="lima_kota"), api_key="")
    assert plan.missing_interests.get("kafe") == "tidak ada"  # Kaggle Jakarta tidak punya kafe


def test_photo_title_rules():
    assert not _title_matches("Pasar Baru", "Gaya Baru Malam Selatan")
    assert _title_matches("Taman Sejarah Bandung", "Taman Sejarah")
    assert not _title_matches("Kebun Binatang Ragunan", "Kebun binatang")
    assert not _title_matches("Taman Sejarah Bandung", "2023 Suzuki XL7 1.5 Alpha 03")


def test_semantic_optional_and_meaningful():
    from src import semantic
    assert semantic.meaningful("tempat romantis buat pacaran di Bandung")
    assert not semantic.meaningful("rekomendasi wisata di Bandung")
    if not semantic.available():  # tanpa model, sistem tetap jalan dengan kata kunci saja
        assert semantic.similarity(prepare(region="lima_kota").destinations, "romantis") is None


def test_priority_sesuai_is_more_relevant_but_longer():
    from dataclasses import replace
    p = prepare(region="lima_kota")
    c = cluster_destinations(p.destinations, "per_kota").df
    it = parse_keywords("kulineran di Bandung", region="lima_kota")
    near, _ = trip.run(c, it, api_key="")
    far, _ = trip.run(c, replace(it, priority="sesuai"), api_key="")
    hits = lambda pl: sum(bool(x) for x in pl.items["Interests_Matched"])
    assert hits(far) >= hits(near) and far.items["Leg_Km"].sum() >= near.items["Leg_Km"].sum()
    assert far.cluster_id == "SEMUA AREA"


def test_multi_day_schedule_splits_days():
    p = prepare(region="lima_kota")
    c = cluster_destinations(p.destinations, "per_kota").df
    it = parse_keywords("2 hari di Bandung alam dan belanja", region="lima_kota")
    assert it.days == 2 and it.n == 8
    plan, _ = trip.run(c, it, api_key="")
    assert len(plan.items) == 8 and plan.items["Day"].max() == 2
    assert (plan.items.groupby("Day")["End_Min"].max() <= 18 * 60 + 120).all()
