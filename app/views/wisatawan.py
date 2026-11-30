"""Mode Wisatawan: user cukup menulis keinginannya, sistem menjalankan DBSCAN -> AHP -> LLM di belakang layar
dan hanya menampilkan destinasi + itinerary. Detail analisis ada di halaman Mode Analisis.

"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from html import escape

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src import ahp, config, intent as intent_mod, media, trip
from src.clustering import cluster_destinations
from src.data_prep import prepare
from src.db import Database
from src.llm import rupiah


CAT_COLOR = {"Bahari": "#1f77b4", "Cagar Alam": "#2ca02c", "Budaya": "#8c564b", "Taman Hiburan": "#ff7f0e",
             "Tempat Ibadah": "#9467bd", "Pusat Perbelanjaan": "#d62728"}
EXAMPLES = {
    "lima_kota": [
        "Mau ke Malang, pengen ke pantai tapi tetep pengen strolling di daerah perkotaannya",
        "Liburan di Jogja lihat keraton dan museum, budget 50rb per tempat",
        "Weekend di Bandung, pengen wisata alam yang sejuk terus belanja",
        "Rekomendasi tempat seru buat keluarga",
    ],
    "jabodetabek": [
        "Weekend ke Bogor, pengen wisata alam yang murah dan bisa naik KRL",
        "Jalan-jalan di Jakarta lihat museum dan sejarah, sekalian nginep di hotel dekat situ",
        "Mau ke Bandung lihat alam",
        "Tempat seru buat keluarga di Tangerang yang gak jauh-jauh",
    ],
}[config.REGION]

st.markdown("""
<style>
.block-container{max-width:1180px;padding-top:2.2rem;padding-bottom:3rem}
h1,h2,h3,h4{letter-spacing:-.01em}
.hero{background:linear-gradient(135deg,#0f766e 0%,#115e59 55%,#134e4a 100%);color:#fff;border-radius:18px;
      padding:26px 28px;margin-bottom:14px}
.hero h1{color:#fff;margin:0 0 6px 0;font-size:2rem;padding:0}
.hero p{margin:0;opacity:.92;font-size:1rem}
.chip{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.8rem;margin:8px 6px 0 0;
      background:rgba(255,255,255,.16);color:#fff}
.tag{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.76rem;color:#fff;margin:0 6px 4px 0}
.reason{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.74rem;background:#ecfdf5;color:#065f46;
        border:1px solid #a7f3d0;margin:2px 4px 2px 0}
.ph{height:170px;border-radius:12px;display:flex;align-items:center;justify-content:center;color:#fff;font-weight:600}
.time{display:inline-block;font-weight:700;font-size:.9rem;color:#0f766e;background:#f0fdfa;border:1px solid #99f6e4;
      border-radius:8px;padding:1px 9px;margin-bottom:4px}
.place{font-size:1.15rem;font-weight:700;margin:2px 0 6px 0;line-height:1.3}
.meta{font-size:.9rem;color:#374151;margin:4px 0}
.leg{text-align:center;color:#6b7280;font-size:.82rem;margin:2px 0}
.summary{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 14px 0}
.stat{flex:1 1 130px;background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:10px 14px}
.stat .v{font-size:1.15rem;font-weight:700;color:#111827}
.stat .k{font-size:.75rem;color:#6b7280;text-transform:uppercase;letter-spacing:.04em}
.st-key-narr{background:#fff;border:1px solid #e5e7eb;border-left:4px solid #0f766e;border-radius:12px;
      padding:14px 18px;margin-bottom:6px}
div[class*="st-key-card"]{background:#fff;border-radius:14px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.hotel{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:10px 14px;margin-bottom:8px}
div[data-testid="stImage"] img{border-radius:12px;object-fit:cover;max-height:210px}
@media (max-width:640px){
  .block-container{padding-left:.9rem;padding-right:.9rem;padding-top:3.2rem}
  .hero{padding:20px 18px;border-radius:14px}
  .hero h1{font-size:1.5rem}
  .place{font-size:1.05rem}
  .stat{flex:1 1 42%}
}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_clustered() -> tuple[pd.DataFrame, pd.DataFrame]:
    prep = prepare()
    return cluster_destinations(prep.destinations, "per_kota", eps_method=config.CLUSTER_METHOD).df, prep.hotels


@st.cache_data(show_spinner=False, ttl=3600)
def parse_cached(prompt: str):
    """Parsing intent (Groq) di-cache per prompt, supaya ganti prioritas tidak memanggil LLM ulang."""
    return intent_mod.parse(prompt)


@st.cache_resource
def get_db():
    return Database()


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_media(rows: tuple) -> dict:
    """rows: tuple of (place_id, name, city, lat, lon). Diambil paralel supaya cepat."""
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(lambda r: media.get_media(*r), rows))
    return {r[0]: m for r, m in zip(rows, res)}


def tag(text: str, color: str) -> str:
    return f"<span class='tag' style='background:{color}'>{text}</span>"


def image_or_placeholder(m: dict, category: str, height: int = 170):
    if m and m.get("image"):
        st.image(m["image"], width="stretch")
        st.caption(f"Foto: [{m.get('source_title')}]({m.get('source_url')}) · {m.get('source')}")
    else:
        st.markdown(f"<div class='ph' style='height:{height}px;background:{CAT_COLOR.get(category, '#607d8b')}'>"
                    f"{category}</div>", unsafe_allow_html=True)


def route_map(items: pd.DataFrame) -> folium.Map:
    m = folium.Map(location=[items["Lat"].mean(), items["Long"].mean()], zoom_start=13, tiles="OpenStreetMap")
    folium.PolyLine(items[["Lat", "Long"]].values.tolist(), color="#d62728", weight=3, dash_array="6").add_to(m)
    for i, (_, r) in enumerate(items.iterrows()):
        c = CAT_COLOR.get(r["Category"], "#333")
        folium.Marker([r["Lat"], r["Long"]], tooltip=f"{i + 1}. {r['Place_Name']} ({r['Start']})",
                      icon=folium.DivIcon(html=f"<div style='background:{c};color:white;border-radius:50%;width:26px;"
                                               f"height:26px;text-align:center;line-height:26px;font-weight:bold;"
                                               f"border:2px solid white'>{i + 1}</div>")).add_to(m)
    m.fit_bounds(items[["Lat", "Long"]].values.tolist(), padding=(30, 30))
    return m


# ------------------------------------------------------------------ input
def _use_example():
    ex = st.session_state.get("example_pick")
    if ex:
        st.session_state["prompt"] = ex
        st.session_state["city_override"] = None
        st.session_state["go"] = True
    st.session_state["example_pick"] = None


chips = "".join(f"<span class='chip'>{c}</span>" for c in config.CITIES)
st.markdown(f"<div class='hero'><h1>Mau jalan-jalan ke mana?</h1>"
            f"<p>Ceritain aja keinginanmu pakai bahasa sehari-hari. Aku susunin destinasi dan itinerary-nya.</p>"
            f"{chips}</div>", unsafe_allow_html=True)

# Panduan UAT di dalam aplikasi, muncul bila dibuka lewat URL ...?uat=1, supaya responden tidak bolak-balik ke Form
if st.query_params.get("uat") == "1":
    with st.expander("Panduan uji coba: kerjakan 6 tugas ini, lalu kembali ke Google Form",
                     expanded=not st.session_state.get("go"), icon=":material/checklist:"):
        st.markdown(
            "1. **Cari rekomendasi.** Tulis keinginanmu dengan bahasa sehari-hari, sebut satu kota dan boleh sebut waktu. "
            "Contoh: *1 hari di Bandung dari pagi sampai sore, pengen lihat alam yang sejuk*\n"
            "2. **Batasi budget.** Contoh: *museum di Jakarta budget 10rb*. Cek harga tiket semua destinasi.\n"
            "3. **Kota yang tidak tersedia.** Contoh: *liburan ke Malang lihat pantai*. Perhatikan pesan dan kota penggantinya.\n"
            "4. **Lihat detail.** Dari hasil pencarian, lihat jadwal, peta rute, tombol *Buka seluruh rute di Google Maps*, foto atau video, dan hotel terdekat.\n"
            "5. **Kota lain.** Gulir ke *Opsi serupa di kota lain*, klik *Pakai rencana ini*.\n"
            "6. **Keinginan spesifik.** Contoh: *ngopi sambil lihat pemandangan di Bandung* atau *tempat romantis di Jakarta*. "
            "Lalu ganti Prioritas ke *Paling sesuai* dan bandingkan hasilnya.")
        st.caption("Panduan ini bisa dibuka lagi kapan saja dengan mengetuk judulnya.")

with st.form("ask", border=False):
    prompt = st.text_area("Keinginanmu", key="prompt", height=90, label_visibility="collapsed",
                          placeholder="contoh: 2 hari di Semarang, pengen lihat bangunan bersejarah dan kulineran")
    if st.form_submit_button("Cari rekomendasi", type="primary", icon=":material/search:", width="stretch"):
        st.session_state["city_override"] = None
        st.session_state["go"] = True

PRIORITY = {"Rute dekat": "dekat", "Paling sesuai": "sesuai"}
st.segmented_control("Prioritas", list(PRIORITY), default="Rute dekat", key="priority_label",
                     help="Rute dekat: destinasi berdekatan (satu klaster DBSCAN), rute pendek dan realistis "
                          "dalam sehari. Paling sesuai: destinasi paling cocok dengan keinginanmu di seluruh kota, "
                          "rutenya bisa jauh lebih panjang.")
st.pills("Atau coba contoh ini:", EXAMPLES, key="example_pick", on_change=_use_example)

if not st.session_state.get("go") or not st.session_state.get("prompt", "").strip():
    st.stop()

# ------------------------------------------------------------------ proses (DBSCAN -> AHP -> LLM)
clustered, hotels = load_clustered()
with st.spinner("Memahami permintaanmu dan menyusun itinerary... (sekitar 5-15 detik)"):
    it = replace(parse_cached(st.session_state["prompt"]),
                 priority=PRIORITY.get(st.session_state.get("priority_label") or "Rute dekat", "dekat"))
    if st.session_state.get("city_override"):
        it.city, it.out_of_scope, it.requested_place = st.session_state["city_override"], False, None
    main, alts = trip.run(clustered, it, hotels=hotels)

if main is None:
    st.warning("Belum ada destinasi yang cocok dengan kriteria itu. Coba longgarkan budget atau ganti kategori.")
    st.stop()

if it.out_of_scope:
    st.info(f"Maaf, dataset kami belum mencakup **{it.requested_place}**. Sementara aku alihkan ke kota terdekat "
            f"yang tersedia, yaitu **{main.city}** (sekitar {it.distance_to_city_km} km). "
            f"Kalau nanti ada update kota lain, kami kabari ya!")
elif not it.city and not st.session_state.get("city_override"):
    st.info(f"Kamu belum menyebut kota, jadi aku pilihkan yang paling cocok: **{main.city}**.")

db = get_db()
log_key = (st.session_state["prompt"], main.city)
if db.ok and st.session_state.get("last_logged") != log_key:
    db.log_trip(it, main)
    st.session_state["last_logged"] = log_key

pref = ", ".join(main.categories) if main.categories else "Semua kategori"
budget = f"maks {rupiah(it.budget_max)}" if it.budget_max is not None else "Bebas"
total_tiket = main.items["Price"].sum()


def stat(k, v):
    return f"<div class='stat'><div class='k'>{k}</div><div class='v'>{v}</div></div>"


st.markdown(f"### Rencana di {main.city}")
if it.priority == "sesuai":
    st.caption("Prioritas **paling sesuai**: destinasi dipilih dari seluruh kota berdasarkan kecocokan dengan "
               "keinginanmu, jadi rutenya bisa lebih jauh.")
st.markdown("<div class='summary'>" + stat("Destinasi", len(main.items)) + stat("Preferensi", pref)
            + stat("Budget per tempat", budget)
            + stat("Total tiket", "Gratis" if total_tiket == 0 else rupiah(total_tiket))
            + stat("Jadwal", f"{int(main.items['Day'].max())} hari" if main.items["Day"].max() > 1
                   else f"{main.items['Start'].iloc[0]} - {main.items['End'].iloc[-1]}")
            + "</div>", unsafe_allow_html=True)
with st.container(key="narr"):
    st.markdown(main.narrative.text)
shown_emph = [e for e in main.emphasis if e != "kesesuaian_kategori"]  # C3 otomatis naik kalau ada minat spesifik
if shown_emph:
    st.markdown("Prioritasmu ikut dihitung: " + "".join(
        f"<span class='reason'>{ahp.CRITERIA_LABEL[e].split(' (')[0]}</span>" for e in shown_emph),
        unsafe_allow_html=True)
if main.interests:
    found = [g for g in main.interests if g not in main.missing_interests and g != trip.SEMANTIC_LABEL]
    if found:
        st.markdown("Minat spesifikmu: " + "".join(f"<span class='reason'>{escape(g)}</span>" for g in found),
                    unsafe_allow_html=True)
gone = list(it.unsupported) + [g for g, why in main.missing_interests.items() if why == "tidak ada"]
far = [g for g, why in main.missing_interests.items() if why == "jauh"]
if gone:
    st.warning(f"Maaf, **{' dan '.join(gone)}** belum ada di data kami untuk {main.city}, jadi belum bisa "
               f"direkomendasikan. Di bawah ini rekomendasi wisata lain yang paling cocok.", icon=":material/info:")
if far:
    st.info(f"Destinasi untuk **{' dan '.join(far)}** di {main.city} letaknya lebih dari "
            f"{int(trip.MAX_DETOUR_KM)} km dari area itinerary, jadi tidak dimasukkan.", icon=":material/info:")
if main.missing_categories:
    st.caption(f"Catatan: kategori {', '.join(main.missing_categories)} belum tersedia di data {main.city}.")
for note in main.notes:
    st.caption(f"🕓 {note}")

rows = tuple((int(r.Place_Id), r.Place_Name, r.City, float(r.Lat), float(r.Long)) for r in main.items.itertuples())
alt_rows = tuple((int(r.Place_Id), r.Place_Name, r.City, float(r.Lat), float(r.Long))
                 for p in alts for r in p.items.head(3).itertuples())
media_map = fetch_media(rows + alt_rows)

# ------------------------------------------------------------------ itinerary
left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Itinerary kamu")
    multi_day = main.items["Day"].max() > 1
    prev_day = 0
    for i, (_, r) in enumerate(main.items.iterrows()):
        new_day = multi_day and int(r["Day"]) != prev_day
        if new_day:
            st.markdown(f"##### Hari {int(r['Day'])}")
            prev_day = int(r["Day"])
        elif i > 0:
            st.markdown(f"<div class='leg'>↓ sekitar {r['Leg_Km']} km · ±{r['Travel_Min']} menit perjalanan</div>",
                        unsafe_allow_html=True)
        with st.container(border=True, key=f"card_{i}"):
            c1, c2 = st.columns([2, 3], gap="medium")
            with c1:
                image_or_placeholder(media_map.get(int(r["Place_Id"])), r["Category"])
            with c2:
                badges = tag(r["Category"], CAT_COLOR.get(r["Category"], "#607d8b"))
                if r["Role"] == "di luar area utama":
                    badges += tag("sedikit di luar area", "#607d8b")
                price = "Gratis" if r["Price"] == 0 else rupiah(r["Price"])
                if not bool(r.get("Data_Lengkap", True)):
                    meta = f"🎟️ {price}* · ⏱️ ±{int(r['Time_Minutes'])} menit*"
                else:
                    meta = f"⭐ {r['Rating']} · 🎟️ {price} · ⏱️ ±{int(r['Time_Minutes'])} menit"
                st.markdown(f"<span class='time'>{r['Start']} - {r['End']}</span>"
                            f"<div class='place'>{i + 1}. {escape(str(r['Place_Name']))}</div>{badges}"
                            f"<div class='meta'>{meta}</div>", unsafe_allow_html=True)
                if not bool(r.get("Data_Lengkap", True)):
                    st.caption("*estimasi, destinasi ini dari OpenStreetMap dan belum punya data rating/harga")
                if pd.notna(r.get("Dist_Transit_Km", float("nan"))):
                    st.caption(f"🚉 Transit terdekat: {r['Nearest_Transit']} ({r['Dist_Transit_Km']:.1f} km)")
                if r["Reasons"]:
                    st.markdown("".join(f"<span class='reason'>{x}</span>" for x in r["Reasons"]),
                                unsafe_allow_html=True)
                desc = str(r["Description"])
                with st.expander("Deskripsi"):
                    st.write(desc)
                vid = media.youtube_video(int(r["Place_Id"]), r["Place_Name"], r["City"])
                if vid:
                    with st.expander("Tonton video"):
                        st.video(f"https://www.youtube.com/watch?v={vid}")
                b1, b2 = st.columns(2)
                b1.link_button("Buka di Maps", media.maps_url(r["Lat"], r["Long"], r["Place_Name"]),
                               icon=":material/map:", width="stretch")
                b2.link_button("Cari di YouTube", media.youtube_search_url(r["Place_Name"], r["City"]),
                               icon=":material/play_circle:", width="stretch")

with right:
    st.subheader("Peta rute")
    st_folium(route_map(main.items), height=400, use_container_width=True, returned_objects=[], key="route")
    st.link_button("Buka seluruh rute di Google Maps",
                   media.route_url(list(zip(main.items["Lat"], main.items["Long"]))),
                   icon=":material/directions:", type="primary", width="stretch")
    st.caption("Rute dimulai dari lokasimu saat ini, dengan waktu tempuh sesuai kondisi lalu lintas di Google Maps.")
    total_km = main.items["Leg_Km"].sum()
    st.markdown("<div class='summary'>" + stat("Jarak antar lokasi", f"{total_km:.1f} km")
                + stat("Selesai sekitar", main.items["End"].iloc[-1]) + "</div>", unsafe_allow_html=True)
    if main.items["End_Min"].iloc[-1] > 18 * 60 and main.items["Day"].max() == 1:
        st.caption("Jadwal cukup padat, bisa dibagi jadi 2 hari (tulis misalnya \"2 hari di ...\").")
    st.caption("Jadwal di sini estimasi kasar: jarak garis lurus (Haversine), kecepatan rata-rata 20 km/jam, "
               "plus cadangan 15 menit tiap perpindahan untuk parkir atau macet.")
    if not main.hotels.empty:
        st.subheader("Hotel terdekat")
        for _, h in main.hotels.iterrows():
            stars = f" · bintang {h['Stars']}" if pd.notna(h["Stars"]) and str(h["Stars"]).strip() else ""
            st.markdown(f"<div class='hotel'>🏨 <b>{escape(str(h['name']))}</b><br>"
                        f"<span class='meta'>{h['Dist_Km']:.1f} km dari area itinerary{stars}</span></div>",
                        unsafe_allow_html=True)
        st.caption("Data akomodasi: OpenStreetMap (ODbL).")

# ------------------------------------------------------------------ mungkin cocok (minat spesifik)
if len(main.more_matches):
    st.divider()
    st.subheader("Mungkin cocok juga")
    st.caption(f"Destinasi lain di {main.city} yang nama, deskripsi, atau maknanya cocok dengan keinginanmu, "
               f"tapi tidak masuk itinerary karena lokasinya lebih jauh atau slotnya penuh."
               + (" Pilih prioritas **Paling sesuai** di atas untuk memasukkannya ke itinerary."
                  if it.priority == "dekat" else ""))
    mm = main.more_matches
    cols = st.columns(len(mm))
    mm_media = fetch_media(tuple((int(r.Place_Id), r.Place_Name, main.city, float(r.Lat), float(r.Long))
                                 for r in mm.itertuples()))
    for col, (_, r) in zip(cols, mm.iterrows()):
        with col:
            image_or_placeholder(mm_media.get(int(r["Place_Id"])), r["Category"], height=120)
            st.markdown(f"**{r['Place_Name']}**")
            label = r["Cocok"] if r["Cocok"] == trip.SEMANTIC_LABEL else f"cocok: {r['Cocok']}"
            st.caption(f"{label} · {r['_d']:.1f} km dari area itinerary")
            st.link_button("Buka di Maps", media.maps_url(r["Lat"], r["Long"], r["Place_Name"]),
                           icon=":material/map:", width="stretch")

# ------------------------------------------------------------------ alternatif kota lain
if alts:
    st.divider()
    st.subheader("Opsi serupa di kota lain")
    for p in alts:
        with st.container(border=True, key=f"card_alt_{p.city}"):
            h1, h2 = st.columns([3, 1], vertical_alignment="center")
            h1.markdown(f"#### {p.city}")
            h1.caption(f"{len(p.items)} destinasi · tiket {rupiah(p.items['Price'].sum())} · "
                       f"selesai sekitar {p.items['End'].iloc[-1]}")
            if h2.button("Pakai rencana ini", key=f"alt_{p.city}", icon=":material/swap_horiz:", width="stretch"):
                st.session_state["city_override"] = p.city
                st.rerun()
            cc = st.columns(3)
            for col, (_, r) in zip(cc, p.items.head(3).iterrows()):
                with col:
                    image_or_placeholder(media_map.get(int(r["Place_Id"])), r["Category"], height=120)
                    st.markdown(f"**{r['Place_Name']}**")
                    st.caption(f"{r['Category']}" + (f" · rating {r['Rating']}" if bool(r.get("Data_Lengkap", True)) else ""))

st.divider()
st.caption("Rekomendasi dihitung dengan DBSCAN (kedekatan lokasi), AHP (skor multi-kriteria), dan LLM (narasi). "
           "Detail perhitungan ada di menu **Mode Analisis** di bagian atas.")
