"""Trip planner untuk Mode Wisatawan.

Alur (tetap DBSCAN -> AHP -> LLM sesuai BAB I-II):
1. Kandidat = destinasi kota tujuan (hasil DBSCAN per kota), difilter budget.
2. AHP semi-dinamis dijalankan PER kategori preferensi dengan preset kategori masing-masing.
3. Tiap klaster DBSCAN diberi skor: rata-rata skor AHP destinasi terpilih x cakupan preferensi.
   Klaster terbaik jadi "area utama" itinerary (destinasi saling berdekatan).
4. Kategori yang tidak ada di area utama diambil dari destinasi terbaik kategori tsb di kota yang sama
   (ditandai "di luar area utama"), supaya keinginan user tetap terpenuhi.
5. Urutan kunjungan nearest-neighbor + estimasi jadwal, lalu dinarasikan LLM (konteks terstruktur).
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import ahp, config, context_builder as cb, interests as kwi, llm, semantic
from .geo import haversine_km
from .intent import TripIntent

CITY_SPEED_KMH = 20.0  # asumsi kecepatan rata-rata dalam kota (estimasi kasar, bukan rute jalan)
TRAVEL_BUFFER_MIN = 15  # cadangan per perpindahan: parkir, antre, macet (asumsi, bukan data lalu lintas)
WALK_BUFFER_MIN = 5  # perpindahan < 1 km (jalan kaki / sangat dekat)
START_HOUR = 8
SUNSET_SLOT_HOUR = 16.0  # destinasi sunset dijadwalkan mulai sekitar jam 16:00
SUNSET_CATEGORIES = ["Bahari", "Cagar Alam"]  # kategori yang cocok untuk menutup hari saat sore
MAX_DETOUR_KM = 25.0  # batas destinasi tambahan di luar klaster utama

REASON_TEXT = {
    "rating": "rating tinggi",
    "jumlah_rating": "banyak diulas pengunjung",
    "kesesuaian_kategori": "sesuai keinginanmu",
    "kepadatan": "dekat banyak destinasi lain",
    "jarak_pusat": "di tengah area wisata",
    "harga": "tiket terjangkau",
    "durasi": "kunjungan singkat",
    "akses_transportasi": "dekat transportasi umum",
    "akomodasi": "banyak hotel di sekitar",
}


@dataclass
class TripPlan:
    city: str
    categories: list[str]
    items: pd.DataFrame  # urut itinerary
    cluster_id: str
    cluster_score: float
    coverage: float
    missing_categories: list[str] = field(default_factory=list)
    context_json: str = ""
    narrative: llm.LLMResult | None = None
    tokens: dict = field(default_factory=dict)
    grounding: dict = field(default_factory=dict)
    presets: dict = field(default_factory=dict)  # kategori -> (nama preset, CR)
    emphasis: list[str] = field(default_factory=list)  # kriteria yang ditekankan user
    weights: dict = field(default_factory=dict)  # kategori -> {kriteria: bobot}
    hotels: pd.DataFrame = field(default_factory=pd.DataFrame)  # hotel terdekat dari area itinerary
    notes: list[str] = field(default_factory=list)  # catatan penjadwalan untuk UI & narasi
    interests: list[str] = field(default_factory=list)  # minat spesifik user (kuliner, kafe, masjid, ...)
    missing_interests: dict = field(default_factory=dict)  # minat -> "tidak ada" / "jauh"
    more_matches: pd.DataFrame = field(default_factory=pd.DataFrame)  # destinasi cocok minat di luar itinerary


def _reasons(row: pd.Series, res) -> list[str]:
    contrib = {k: float(row[f"n_{k}"]) * w for k, w in zip(res.keys, res.weights)}
    top = sorted(contrib, key=contrib.get, reverse=True)
    return [REASON_TEXT[k] for k in top if row[f"n_{k}"] >= 0.6][:3]


def _score_per_category(cand: pd.DataFrame, categories: list[str], emphasis: list[str] | None = None,
                        keyword_match: pd.Series | None = None, semantic_rel: pd.Series | None = None) -> dict:
    out = {}
    specific = keyword_match is not None or semantic_rel is not None
    for cat in categories or [None]:
        preset = "Minat Spesifik" if (cat is None and specific) else None
        scored, res, preset = ahp.score(cand, cat, emphasis, keyword_match=keyword_match, semantic_rel=semantic_rel,
                                        preset=preset)
        scored["Reasons"] = [_reasons(r, res) for _, r in scored.iterrows()]
        out[cat] = (scored, res, preset)
    return out


def _quotas(n: int, categories: list[str]) -> dict:
    if not categories:
        return {None: n}
    q = {c: n // len(categories) for c in categories}
    for c in categories[: n % len(categories)]:
        q[c] += 1
    return q


def _pick_in_pool(pool_ids: set, per_cat: dict, quotas: dict) -> list[dict]:
    picks, used = [], set()
    for cat, q in quotas.items():
        scored = per_cat[cat][0]
        sub = scored[scored.index.isin(pool_ids) & ~scored.index.isin(used)]
        if cat:
            sub = sub[sub["Category"] == cat]
        for idx, r in sub.head(q).iterrows():
            picks.append({"idx": idx, "cat": cat, "score": float(r["AHP_Score"]), "role": "utama"})
            used.add(idx)
    return picks


def _covers(row: pd.Series, interests: list[str]) -> bool:
    return any(bool(row.get(f"KW_{g}", False)) for g in interests)


def interest_quota(n: int, interests: list[str], categories: list[str], share: float = 0.6) -> int:
    """Minimal destinasi per minat. Minat spesifik jadi tema utama (sekitar 60% itinerary dibagi rata antar minat)
    kalau user tidak menyebut kategori lain di luar kategori induk minat itu (mis. "main air sama keluarga":
    wahana air adalah subjenis Taman Hiburan). Kalau ada kategori lain yang juga diminta, cukup 1 per minat."""
    if not interests:
        return 0
    if interests == [SEMANTIC_LABEL]:  # kemiripan makna sudah memperhitungkan seluruh prompt, termasuk kategori
        return max(1, round(share * n))
    parents = {kwi.INTEREST_CATEGORY.get(g) for g in interests}
    if categories and not set(categories) <= parents:
        return 1
    return max(1, round(share * n / len(interests)))


def _ensure_interests(picks: list[dict], scored: pd.DataFrame, interests: list[str], categories: list[str],
                      n: int, role: str, allowed: pd.Index | None = None, share: float = 0.6) -> list[str]:
    """Pastikan tiap minat spesifik terwakili minimal interest_quota() destinasi. Kalau slot penuh, yang diganti
    adalah destinasi yang tidak memenuhi minat apa pun (pelengkap dulu, lalu skor AHP terendah).
    Return daftar minat yang sama sekali tidak terwakili."""
    quota = interest_quota(n, interests, categories, share)
    unmet, assigned = [], set()  # satu destinasi dihitung untuk satu minat saja, supaya minat berbeda dapat tempat berbeda
    distinct = len(interests) > 1 and quota > 1 or (len(interests) > 1 and not categories)
    for g in interests:
        col = f"KW_{g}"
        own = lambda: [p["idx"] for p in picks if bool(scored.at[p["idx"], col])
                       and (not distinct or p["idx"] not in assigned)]
        while len(own()) < quota:
            cands = scored[scored[col] & ~scored.index.isin([p["idx"] for p in picks])]
            if allowed is not None:
                cands = cands[cands.index.isin(allowed)]
            if cands.empty:
                break
            best = cands.iloc[0]  # scored sudah urut AHP_Score
            if len(picks) >= n:
                victims = [p for p in picks if not _covers(scored.loc[p["idx"]], interests)]
                if not victims:
                    break
                picks.remove(min(victims, key=lambda p: (p["role"] != "pelengkap", p["score"])))
            picks.append({"idx": best.name, "cat": best["Category"] if best["Category"] in categories else None,
                          "score": float(best["AHP_Score"]), "role": role})
        assigned.update(own()[:quota])
        if not any(bool(scored.at[p["idx"], col]) for p in picks):
            unmet.append(g)
    return unmet


SESUAI_RADIUS_KM = 30.0  # mode "paling sesuai": radius maksimal dari destinasi paling relevan
DAY_END_MIN = 18 * 60  # itinerary beberapa hari: lewat jam ini pindah ke hari berikutnya
LATEST_END_MIN = 21 * 60  # jadwal tidak boleh lewat jam 21:00, destinasi terakhir dibuang kalau lewat
SEMANTIC_LABEL = "mirip keinginanmu"
SEMANTIC_TOP_K = 12  # destinasi paling mirip makna di satu kota yang dianggap memenuhi prompt parafrase
MAX_HOTEL_KM = 15.0
NEAR_DUP_SIM, NEAR_DUP_KM = 0.9, 1.0


def _drop_near_duplicates(cand: pd.DataFrame) -> pd.DataFrame:
    """Varian ejaan objek yang sama di dataset (mis. 'Ir. H. Juanda' vs 'Ir. H. Djuanda'):
    rasio kemiripan nama lengkap >= 0.9 dan jarak <= 1 km -> ambil yang pertama (Rating_Count tertinggi).
    Sengaja tanpa aturan substring supaya 'Gedung Sate' dan 'Museum Gedung Sate' tetap dua objek."""
    from difflib import SequenceMatcher

    from .geo import haversine_km

    def name_similarity(a, b):
        return SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()

    keep = []
    for ix, r in cand.iterrows():
        dup = any(haversine_km(r["Lat"], r["Long"], cand.at[k, "Lat"], cand.at[k, "Long"]) <= NEAR_DUP_KM
                  and name_similarity(r["Place_Name"], cand.at[k, "Place_Name"]) >= NEAR_DUP_SIM for k in keep)
        if not dup:
            keep.append(ix)
    return cand.loc[keep]


def plan_trip(clustered: pd.DataFrame, city: str, categories: list[str], n: int = 5,
              budget_max: int | None = None, emphasis: list[str] | None = None,
              hotels: pd.DataFrame | None = None, start_hour: float | None = None,
              sunset: bool = False, interests: list[str] | None = None,
              query: str | None = None, priority: str = "dekat", days: int = 1) -> TripPlan | None:
    """priority: "dekat" (default) = destinasi dipilih dalam satu klaster DBSCAN supaya rutenya pendek,
    "sesuai" = destinasi paling relevan (C3) di seluruh kota dipilih dulu, rute boleh lebih jauh."""
    cand = clustered[clustered["City"] == city].copy()
    if budget_max is not None:
        cand = cand[cand["Price"] <= budget_max]
    if cand.empty:
        return None
    # nama kembar di kota yang sama (mis. beberapa puncak "Gunung Batu") cukup muncul sekali di itinerary
    key = cand["Place_Name"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    order = cand.sort_values(["Rating_Count", "Rating"], ascending=False, na_position="last").index
    cand = cand.loc[order][~key.loc[order].duplicated()]
    cand = _drop_near_duplicates(cand).sort_index()
    interests = list(interests or [])
    kw = sem = None
    if interests:  # minat spesifik: kata kunci di nama/deskripsi ikut kriteria C3
        cand = cand.join(kwi.match_columns(cand, interests))
        kw = cand["Keyword_Match"]
    # Semantik dipakai kalau prompt tidak punya kata kunci minat yang dikenali (parafrase/bahasa bebas).
    # Kalau kata kunci ada, sinyal leksikal lebih presisi (lihat outputs/eval_retrieval.md, presisi itinerary).
    use_sem = query and not interests and semantic.meaningful(query)
    sims = semantic.similarity(cand, query) if use_sem else None
    if sims is not None:  # kemiripan makna prompt vs deskripsi (embedding), dinormalisasi di antara kandidat kota
        sem = semantic.relevance(sims)
        cand["Semantic_Sim"], cand["Semantic_Rel"] = sims, sem
        if not interests:
            # prompt parafrase (mis. "romantis buat pacaran"): tidak ada kata kunci minat yang cocok,
            # jadi destinasi paling mirip maknanya diperlakukan sebagai satu minat "mirip keinginanmu"
            top = sims.sort_values(ascending=False).index[:SEMANTIC_TOP_K]
            cand[f"KW_{SEMANTIC_LABEL}"] = cand.index.isin(top)
            interests = [SEMANTIC_LABEL]
    if interests or sem is not None:
        emphasis = list(dict.fromkeys(list(emphasis or []) + ["kesesuaian_kategori"]))
    per_cat = _score_per_category(cand, categories, emphasis, kw, sem)
    quotas = _quotas(n, categories)
    base_cat = categories[0] if categories else None

    best = None
    if priority == "sesuai":
        # mode "paling sesuai": urutkan berdasarkan kesesuaian preferensi (C3) dulu, baru skor AHP; tanpa batas klaster
        per_cat = {c: (sc.sort_values(["Category_Match", "AHP_Score"], ascending=False), res, pr)
                   for c, (sc, res, pr) in per_cat.items()}
        # tetap dibatasi radius dari destinasi paling sesuai, supaya itinerary masih mungkin dijalani sehari
        anchor = per_cat[base_cat][0].iloc[0]
        dist = haversine_km(cand["Lat"].values, cand["Long"].values, anchor["Lat"], anchor["Long"])
        area = set(cand.index[dist <= SESUAI_RADIUS_KM])
        picks = _pick_in_pool(area, per_cat, quotas)
        used = {p["idx"] for p in picks}
        filler = per_cat[base_cat][0]
        filler = filler[filler.index.isin(area) & ~filler.index.isin(used)]
        picks += [{"idx": i, "cat": None, "score": float(r["AHP_Score"]), "role": "pelengkap"}
                  for i, r in filler.head(max(0, n - len(picks))).iterrows()]
        if interests:
            _ensure_interests(picks, per_cat[base_cat][0], interests, categories, n, "utama",
                              allowed=pd.Index(sorted(area)), share=1.0)
        best = (float(np.mean([p["score"] for p in picks])) if picks else 0.0, "SEMUA AREA", picks, 1.0)
    for cid, g in ([] if priority == "sesuai" else cand[cand["Cluster"] != -1].groupby("Cluster_Id")):
        pool = set(g.index)
        picks = _pick_in_pool(pool, per_cat, quotas)
        matched = len(picks)
        # isi sisa slot dengan destinasi terbaik (preset kategori utama) di klaster yang sama
        if matched < n:
            used = {p["idx"] for p in picks}
            filler = per_cat[base_cat][0]
            filler = filler[filler.index.isin(pool) & ~filler.index.isin(used)].head(n - matched)
            picks += [{"idx": i, "cat": None, "score": float(r["AHP_Score"]), "role": "pelengkap"}
                      for i, r in filler.iterrows()]
        if not picks:
            continue
        coverage = matched / n if categories else min(len(g), n) / n
        if interests:
            unmet = _ensure_interests(picks, per_cat[base_cat][0], interests, categories, n, "utama", g.index)
            coverage = 0.5 * coverage + 0.5 * (1 - len(unmet) / len(interests))
        if interests or sem is not None:
            # permintaan spesifik: klaster dinilai juga dari seberapa relevan isinya (C3), bukan cuma skor umum
            rel = float(np.mean([per_cat[base_cat][0].at[p["idx"], "Category_Match"] for p in picks]))
            coverage = 0.5 * coverage + 0.5 * rel
        size_cov = min(len(g), n) / n
        score = float(np.mean([p["score"] for p in picks])) * (0.5 * size_cov + 0.5 * coverage)
        if best is None or score > best[0]:
            best = (score, cid, picks, coverage)

    if best is None:  # semua noise: ambil top-n langsung
        scored = per_cat[base_cat][0]
        picks = [{"idx": i, "cat": base_cat, "score": float(r["AHP_Score"]), "role": "utama"}
                 for i, r in scored.head(n).iterrows()]
        best = (0.0, "NOISE", picks, 1.0)
    score, cid, picks, coverage = best

    # kategori yang kurang dari kuotanya di area utama -> ambil destinasi terbaik kategori tsb di kota,
    # maksimal MAX_DETOUR_KM dari area utama (ditandai "di luar area utama")
    centroid = cand.loc[[p["idx"] for p in picks], ["Lat", "Long"]].mean()
    for cat in categories:
        shortfall = quotas[cat] - sum(1 for p in picks if p["cat"] == cat)
        if shortfall <= 0:
            continue
        scored = per_cat[cat][0]
        sub = scored[(scored["Category"] == cat) & ~scored.index.isin([p["idx"] for p in picks])].copy()
        sub_int = [g for g in interests if g in kwi.EXCLUSIVE_SUBTYPES and kwi.INTEREST_CATEGORY.get(g) == cat]
        if sub_int:  # user minta subjenis (mis. gereja): jangan tambal kuota pakai subjenis lain (masjid)
            sub = sub[[_covers(r, sub_int) for _, r in sub.iterrows()]] if len(sub) else sub
        sub["_d"] = haversine_km(sub["Lat"].values, sub["Long"].values, centroid["Lat"], centroid["Long"])
        sub = sub[sub["_d"] <= MAX_DETOUR_KM].head(shortfall)
        for idx, r in sub.iterrows():
            fillers = [p for p in picks if p["role"] == "pelengkap"]
            if fillers:  # ganti pelengkap dengan skor terendah
                picks.remove(min(fillers, key=lambda p: p["score"]))
            elif len(picks) >= n:
                break
            picks.append({"idx": idx, "cat": cat, "score": float(r["AHP_Score"]), "role": "di luar area utama"})

    missing_interests, more = {}, pd.DataFrame()
    if interests:  # minat yang belum terwakili di area utama -> cari di kota, maks MAX_DETOUR_KM
        base_scored = per_cat[base_cat][0].copy()
        base_scored["_d"] = haversine_km(base_scored["Lat"].values, base_scored["Long"].values,
                                         centroid["Lat"], centroid["Long"])
        near_ids = base_scored.index[base_scored["_d"] <= MAX_DETOUR_KM]
        for g in _ensure_interests(picks, base_scored, interests, categories, n, "di luar area utama", near_ids):
            missing_interests[g] = "jauh" if base_scored[f"KW_{g}"].any() else "tidak ada"
        used = [p["idx"] for p in picks]
        hits = base_scored[[_covers(r, interests) for _, r in base_scored.iterrows()] & ~base_scored.index.isin(used)]
        more = hits[hits["_d"] <= MAX_DETOUR_KM].head(3).copy()
        if len(more):
            more["Cocok"] = [", ".join(kwi.matched_labels(r, interests)) for _, r in more.iterrows()]
            more = more[["Place_Id", "Place_Name", "Category", "Lat", "Long", "Price", "Rating", "_d", "Cocok"]]

    rows = []
    for p in picks:
        cat_key = p["cat"] if p["cat"] in per_cat else base_cat
        r = per_cat[cat_key][0].loc[p["idx"]].copy()
        r["Role"] = p["role"]
        r["Matched_Category"] = p["cat"] or r["Category"]
        r["Score"] = p["score"]
        r["Dist_From_Area_Km"] = float(haversine_km(r["Lat"], r["Long"], centroid["Lat"], centroid["Long"]))
        r["Interests_Matched"] = kwi.matched_labels(r, interests)
        if r["Interests_Matched"]:
            r["Reasons"] = [x if x == SEMANTIC_LABEL else f"cocok: {x}" for x in r["Interests_Matched"]] + \
                list(r["Reasons"])[:2]
        rows.append(r)
    items = pd.DataFrame(rows).sort_values("Score", ascending=False)
    items, legs = cb.itinerary_order(items)
    notes = []
    start_min = int(round((start_hour or START_HOUR) * 60))
    if sunset:
        items, legs, start_min, note = _sunset_order(items, legs, start_min, start_hour is not None)
        if note:
            notes.append(note)
            missing_interests.pop("sunset", None)  # pantai/alam di akhir hari dipakai sebagai pengganti
    items = _schedule(items, legs, start_min, days)
    dropped = []
    while len(items) > 2 and items["End_Min"].iloc[-1] > LATEST_END_MIN:
        dropped.append(items["Place_Name"].iloc[-1])
        items = items.iloc[:-1]
        items = _schedule(items, _legs(items), start_min, days)
    if dropped:
        notes.append(f"{', '.join(dropped)} tidak dimasukkan karena jadwal akan lewat jam 21:00.")

    presets = {c or "Semua": (per_cat[c][2], round(per_cat[c][1].cr, 4)) for c in per_cat}
    weights = {c or "Semua": {k: round(float(w), 4) for k, w in zip(per_cat[c][1].keys, per_cat[c][1].weights)}
               for c in per_cat}
    still_missing = [c for c in categories if c not in set(items["Category"])]
    near = pd.DataFrame()
    if hotels is not None and len(hotels):
        from .accessibility import nearest_hotels

        near = nearest_hotels(hotels, float(items["Lat"].mean()), float(items["Long"].mean()), k=3)
        near = near[near["Dist_Km"] <= MAX_HOTEL_KM]  # jangan tampilkan hotel di kota lain
    any_res = next(iter(per_cat.values()))[1]
    return TripPlan(city=city, categories=categories, items=items, cluster_id=cid, cluster_score=round(score, 4),
                    coverage=round(coverage, 3), missing_categories=still_missing, presets=presets,
                    emphasis=list(any_res.emphasis) if any_res.adjusted else [], weights=weights, hotels=near,
                    notes=notes, interests=interests, missing_interests=missing_interests, more_matches=more)


def _legs(items: pd.DataFrame) -> list[float]:
    lat, lon = items["Lat"].values, items["Long"].values
    return [float(haversine_km(lat[i], lon[i], lat[i + 1], lon[i + 1])) for i in range(len(items) - 1)]


def _sunset_order(items: pd.DataFrame, legs: list[float], start_min: int, fixed_start: bool):
    """User ingin menutup hari saat sore/sunset: destinasi Bahari (atau Cagar Alam) dipindah ke urutan terakhir,
    lalu jam mulai digeser supaya destinasi itu dimulai sekitar SUNSET_SLOT_HOUR."""
    pick = None
    if "KW_sunset" in items and items["KW_sunset"].fillna(False).astype(bool).any():
        pick = items.index[items["KW_sunset"].fillna(False).astype(bool)][0]
    for cat in ([] if pick is not None else SUNSET_CATEGORIES):
        cand = items[items["Category"] == cat]
        if len(cand):
            pick = cand.index[-1] if items.index[-1] in cand.index else cand.index[0]
            break
    if pick is not None and pick != items.index[-1]:
        others, _ = cb.itinerary_order(items.drop(index=pick))
        p = items.loc[pick]
        d_first = haversine_km(others["Lat"].iloc[0], others["Long"].iloc[0], p["Lat"], p["Long"])
        d_last = haversine_km(others["Lat"].iloc[-1], others["Long"].iloc[-1], p["Lat"], p["Long"])
        if d_first < d_last:  # rute dibalik supaya berakhir di dekat destinasi sore
            others = others.iloc[::-1]
        items = pd.concat([others, items.loc[[pick]]])
        legs = _legs(items)
    if pick is None:
        return items, legs, start_min, None
    if fixed_start:
        return items, legs, start_min, f"{items.loc[pick, 'Place_Name']} ditaruh di akhir biar kebagian suasana sore."
    probe = _schedule(items, legs, start_min)
    last_start = int(probe["End_Min"].iloc[-1] - probe["Time_Minutes"].iloc[-1])
    shift = int(SUNSET_SLOT_HOUR * 60) - last_start
    new_start = max(7 * 60, min(13 * 60, start_min + shift))
    new_start = 15 * (new_start // 15)
    note = None
    if pick is not None:
        note = (f"{items.loc[pick, 'Place_Name']} ditaruh di akhir biar kebagian suasana sore, "
                f"jadi perjalanan dimulai jam {new_start // 60:02d}:{new_start % 60:02d}.")
    return items, legs, new_start, note


def _schedule(items: pd.DataFrame, legs: list[float], start_min: int | None = None, days: int = 1) -> pd.DataFrame:
    """Jadwal mulai START_HOUR. Untuk itinerary beberapa hari, destinasi yang akan selesai lewat DAY_END_MIN
    dipindah ke hari berikutnya (mulai lagi START_HOUR, perjalanan dari penginapan tidak dihitung)."""
    items = items.copy()
    first = START_HOUR * 60 if start_min is None else int(start_min)
    t, day = first, 1
    starts, ends, travel, day_of = [], [], [], []
    for i, (_, r) in enumerate(items.iterrows()):
        leg = legs[i - 1] if i > 0 else 0.0
        buffer = WALK_BUFFER_MIN if leg < 1.0 else TRAVEL_BUFFER_MIN
        mins = 0 if i == 0 else int(5 * math.ceil(leg / CITY_SPEED_KMH * 60 / 5)) + buffer
        if i > 0 and day < days and t + mins + int(r["Time_Minutes"]) > DAY_END_MIN:
            day, t, mins = day + 1, START_HOUR * 60, 0
        t += mins
        starts.append(t)
        t += int(r["Time_Minutes"])
        ends.append(t)
        travel.append((round(leg, 2), mins))
        day_of.append(day)
    fmt = lambda m: f"{m // 60:02d}:{m % 60:02d}"
    items["Leg_Km"] = [x[0] for x in travel]
    items["Travel_Min"] = [x[1] for x in travel]
    items["Start"] = [fmt(s) for s in starts]
    items["End"] = [fmt(e) for e in ends]
    items["End_Min"] = ends
    items["Day"] = day_of
    return items


# ---------------------------------------------------------------------------- konteks & narasi
TRIP_SYSTEM_PROMPT = (
    "Kamu adalah teman perencana liburan yang ramah. Gunakan HANYA data pada KONTEKS, jangan menambah "
    "destinasi, harga, atau jarak. Ikuti urutan dan jam yang sudah ditentukan sistem. Tulis dalam Bahasa "
    "Indonesia santai, maksimal 150 kata, 1 paragraf pembuka yang menyapa sesuai keinginan user, lalu "
    "sebut highlight tiap destinasi secara singkat berdasarkan field 'alasan'. Kalau ada destinasi berstatus "
    "'di luar area utama', jelaskan bahwa itu sedikit lebih jauh tapi sesuai keinginan user. Jangan menjanjikan "
    "aktivitas atau tempat yang tidak ada di itinerary. Kalau ada field 'tidak_tersedia_di_dataset', sampaikan "
    "dengan jujur bahwa jenis tempat itu belum ada di data. Kalau ada 'catatan_jadwal', sebutkan singkat."
)


def build_context(plan: TripPlan, intent: TripIntent) -> str:
    items = []
    for i, (_, r) in enumerate(plan.items.iterrows()):
        items.append({
            "urutan": i + 1, "nama": r["Place_Name"], "kategori": r["Category"],
            "jam": (f"hari {int(r['Day'])}, " if plan.items["Day"].max() > 1 else "") + f"{r['Start']}-{r['End']}",
            "harga_rp": int(r["Price"]), "rating": float(r["Rating"]), "status": r["Role"],
            "jarak_dari_sebelumnya_km": r["Leg_Km"], "alasan": r["Reasons"],
            "ringkasan": str(r["Description"])[:140],
        })
        if r.get("Interests_Matched"):
            items[-1]["cocok_dengan_minat"] = r["Interests_Matched"]
        if pd.notna(r.get("Dist_Transit_Km", np.nan)):
            items[-1]["transit_terdekat"] = f"{r['Nearest_Transit']} ({r['Dist_Transit_Km']:.1f} km)"
    ctx = {
        "permintaan_user": intent.raw[:300],
        "kota": plan.city,
        "kota_diminta_di_luar_cakupan": intent.requested_place if intent.out_of_scope else None,
        "preferensi": plan.categories or ["Semua"],
        "total_tiket_rp": int(plan.items["Price"].sum()),
        "selesai_sekitar": plan.items["End"].iloc[-1],
        "prioritas_user": [ahp.CRITERIA_LABEL[e] for e in plan.emphasis],
        "itinerary": items,
    }
    if plan.interests:
        ctx["minat_spesifik_user"] = plan.interests
    missing = list(intent.unsupported) + [g for g, why in plan.missing_interests.items()]
    if missing:
        ctx["tidak_tersedia_di_dataset"] = missing
    if plan.notes:
        ctx["catatan_jadwal"] = plan.notes
    if not plan.hotels.empty:
        ctx["hotel_terdekat"] = [f"{h['name']} ({h['Dist_Km']:.1f} km)" for _, h in plan.hotels.iterrows()]
    return json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))


def template_narrative(plan: TripPlan, intent: TripIntent) -> str:
    pref = " + ".join(plan.categories) if plan.categories else "jalan-jalan santai"
    names = ", ".join(plan.items["Place_Name"].head(3))
    prio = (" Prioritasmu (" + ", ".join(REASON_TEXT.get(e, e) for e in plan.emphasis) + ") ikut dihitung di bobot AHP."
            if plan.emphasis else "")
    txt = (f"Buat rencana {pref.lower()} di {plan.city}, aku siapin {len(plan.items)} destinasi yang rutenya "
           f"saling berdekatan, mulai dari {names}. Estimasi selesai sekitar jam {plan.items['End'].iloc[-1]} "
           f"dengan total tiket {llm.rupiah(plan.items['Price'].sum())}.")
    far = plan.items[plan.items["Role"] == "di luar area utama"]
    if not far.empty:
        txt += (f" {', '.join(far['Place_Name'])} agak di luar area utama, tapi sengaja dimasukkan biar "
                f"keinginan {', '.join(far['Category'].str.lower())} kamu tetap kesampaian.")
    if not plan.hotels.empty:
        txt += f" Kalau mau menginap, hotel terdekat dari area ini antara lain {plan.hotels['name'].iloc[0]}."
    missing = list(intent.unsupported) + list(plan.missing_interests)
    if missing:
        txt += f" Maaf, {' dan '.join(missing)} belum ada di data kami untuk area ini, jadi belum bisa aku rekomendasikan."
    return txt + prio


def narrate(plan: TripPlan, intent: TripIntent, clustered: pd.DataFrame, api_key: str | None = None) -> TripPlan:
    """Narasi LLM + grounding check. Kalau narasi menyebut destinasi dataset di luar itinerary (halusinasi),
    LLM diminta menulis ulang sekali. Kalau masih gagal, dipakai narasi template (deterministik)."""
    ctx = build_context(plan, intent)
    plan.context_json = ctx
    key = api_key if api_key is not None else config.GROQ_API_KEY
    ctx_names, all_names = list(plan.items["Place_Name"]), list(clustered["Place_Name"])
    res = llm.LLMResult(text=template_narrative(plan, intent), mode="template", model="-")
    attempts, first_grounded = 0, None
    if key:
        try:
            from groq import Groq
            import time

            t0 = time.time()
            model = llm.resolve_model(key)
            client = Groq(api_key=key)
            messages = [{"role": "system", "content": TRIP_SYSTEM_PROMPT},
                        {"role": "user", "content": f"KONTEKS (JSON):\n{ctx}"}]
            p_tok = c_tok = 0
            for attempts in (1, 2):
                resp = client.chat.completions.create(model=model, temperature=config.LLM_TEMPERATURE,
                                                      messages=messages)
                u = getattr(resp, "usage", None)
                p_tok += getattr(u, "prompt_tokens", 0) or 0
                c_tok += getattr(u, "completion_tokens", 0) or 0
                text = resp.choices[0].message.content or ""
                g = llm.grounding_check(text, ctx_names, all_names)
                if first_grounded is None:
                    first_grounded = g["grounded"]
                if g["grounded"]:
                    res = llm.LLMResult(text=text, mode="groq", model=model, prompt_tokens=p_tok,
                                        completion_tokens=c_tok, latency_s=round(time.time() - t0, 2))
                    break
                messages += [{"role": "assistant", "content": text},
                             {"role": "user", "content": "Narasi tadi menyebut " + ", ".join(g["destinasi_di_luar_konteks"])
                              + " yang TIDAK ada di itinerary. Tulis ulang narasinya, hanya sebut destinasi di KONTEKS."}]
            else:  # dua kali gagal grounding -> template
                res.mode, res.model = "template (fallback grounding)", model
                res.prompt_tokens, res.completion_tokens = p_tok, c_tok
                res.latency_s = round(time.time() - t0, 2)
        except Exception as e:
            res.error = str(e)
    plan.narrative = res
    naive = cb.build_naive_context(clustered)
    t_s = cb.count_tokens(TRIP_SYSTEM_PROMPT + ctx)
    t_n = cb.count_tokens(TRIP_SYSTEM_PROMPT + naive)
    plan.tokens = {"structured": t_s, "naive": t_n, "reduction_%": round(100 * (t_n - t_s) / t_n, 2),
                   "groq_actual": res.prompt_tokens}
    plan.grounding = llm.grounding_check(res.text, ctx_names, all_names)
    plan.grounding["percobaan_llm"] = attempts
    plan.grounding["grounded_percobaan_pertama"] = first_grounded
    return plan


def alternatives(clustered: pd.DataFrame, intent: TripIntent, exclude: str | None, k: int = 2,
                 hotels: pd.DataFrame | None = None) -> list[TripPlan]:
    """Jalankan pipeline yang sama di kota lain, urutkan berdasarkan cakupan preferensi lalu skor klaster."""
    plans = []
    for city in list(dict.fromkeys(clustered["City"])):
        if city == exclude:
            continue
        p = plan_trip(clustered, city, intent.categories, intent.n, intent.budget_max, intent.emphasis, hotels,
                      intent.start_hour, intent.sunset, intent.interests, intent.raw, intent.priority,
                      intent.days)
        if p is not None:
            plans.append(p)
    plans.sort(key=lambda p: (-len(p.missing_categories), p.coverage, p.cluster_score), reverse=True)
    return plans[:k]


def _fit_to_end(clustered, intent: TripIntent, hotels) -> tuple[TripPlan | None, TripIntent]:
    """Kalau user menyebut sampai jam berapa (mis. 'sampai sore') tapi tidak menyebut jumlah tempat,
    jumlah destinasi ditambah sampai jadwal mendekati jam tersebut (maks 8)."""
    args = lambda n: (clustered, intent.city, intent.categories, n, intent.budget_max, intent.emphasis, hotels,
                      intent.start_hour, intent.sunset, intent.interests, intent.raw, intent.priority,
                      intent.days)
    plan = plan_trip(*args(intent.n))
    if plan is None or intent.end_hour is None or intent.n_explicit:
        return plan, intent
    target = int(intent.end_hour * 60) - 75
    n = intent.n
    while plan.items["End_Min"].iloc[-1] < target and n < 8:
        nxt = plan_trip(*args(n + 1))
        if nxt is None or len(nxt.items) <= len(plan.items) or nxt.items["End_Min"].iloc[-1] > intent.end_hour * 60 + 60:
            break
        plan, n = nxt, n + 1
    if plan.items["End_Min"].iloc[-1] < target:
        plan.notes.append("Destinasi yang cocok di area ini sudah habis, jadi jadwalnya selesai lebih awal "
                          "dari yang kamu minta.")
    return plan, replace(intent, n=n)


def run(clustered: pd.DataFrame, intent: TripIntent, api_key: str | None = None,
        hotels: pd.DataFrame | None = None):
    """Entry point Mode Wisatawan. Return (plan utama, list alternatif)."""
    if intent.city:
        main, intent = _fit_to_end(clustered, intent, hotels)
        alts = alternatives(clustered, intent, exclude=intent.city, hotels=hotels)
    else:
        ranked = alternatives(clustered, intent, exclude=None, k=clustered["City"].nunique(), hotels=hotels)
        main, alts = (ranked[0], ranked[1:3]) if ranked else (None, [])
        if main is not None and intent.end_hour is not None and not intent.n_explicit:
            main, intent = _fit_to_end(clustered, replace(intent, city=main.city), hotels)
            intent = replace(intent, city=None)
    if main is not None:
        main = narrate(main, intent, clustered, api_key)
    return main, alts
