"""Mode Analisis: dashboard peneliti (peta klaster, metrik DBSCAN, AHP/CR, perbandingan, token).

Memenuhi 1.3 poin 6 & Tujuan 3 (visualisasi peta klaster, tabel skor AHP, narasi).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src import ahp, config
from src.clustering import cluster_destinations
from src.data_prep import prepare
from src.db import Database
from src.llm import rupiah
from src.pipeline import recommend


PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
           "#17becf", "#bcbd22", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173"]


# ------------------------------------------------------------------ cache
@st.cache_data(show_spinner="Menyiapkan data...")
def load_data():
    r = prepare()
    return r.destinations, r.report, r.dropped


@st.cache_data(show_spinner="Menjalankan DBSCAN...")
def run_clustering(mode: str, eps_method: str, max_noise: float, min_pts: int, eps_manual: float | None):
    df, _, _ = load_data()
    res = cluster_destinations(df, mode=mode, eps_method=eps_method, max_noise=max_noise,
                               min_pts=min_pts, eps_override=eps_manual)
    return res.df, res.metrics, res.kdist, res.sweeps


@st.cache_resource
def get_db():
    return Database()


def color_for(cid: str) -> str:
    if cid == "NOISE":
        return "#9e9e9e"
    try:
        return PALETTE[int(cid.split("-")[-1]) % len(PALETTE)]
    except ValueError:
        return "#333333"


def base_map(df: pd.DataFrame) -> folium.Map:
    return folium.Map(location=[df["Lat"].mean(), df["Long"].mean()], zoom_start=12, tiles="OpenStreetMap")


def cluster_map(df: pd.DataFrame, recs: pd.DataFrame | None = None, rule: pd.DataFrame | None = None):
    m = base_map(df if recs is None or recs.empty else recs)
    for _, r in df.iterrows():
        folium.CircleMarker(
            [r["Lat"], r["Long"]], radius=4, color=color_for(r["Cluster_Id"]), fill=True, fill_opacity=0.7,
            tooltip=f"{r['Place_Name']} | {r['Category']} | {r['Cluster_Id']}",
        ).add_to(m)
    if rule is not None and not rule.empty:
        for _, r in rule.iterrows():
            folium.Marker([r["Lat"], r["Long"]], tooltip=f"[Rule-based] {r['Place_Name']}",
                          icon=folium.Icon(color="lightgray", icon="info-sign")).add_to(m)
    if recs is not None and not recs.empty:
        folium.PolyLine(recs[["Lat", "Long"]].values.tolist(), color="#d62728", weight=3).add_to(m)
        for i, (_, r) in enumerate(recs.iterrows()):
            folium.Marker(
                [r["Lat"], r["Long"]], tooltip=f"{i + 1}. {r['Place_Name']} (AHP {r['AHP_Score']:.3f})",
                icon=folium.DivIcon(html=f"<div style='background:#d62728;color:white;border-radius:50%;"
                                         f"width:24px;height:24px;text-align:center;font-weight:bold;"
                                         f"line-height:24px;border:2px solid white'>{i + 1}</div>"),
            ).add_to(m)
        m.fit_bounds(recs[["Lat", "Long"]].values.tolist(), padding=(40, 40))
    return m


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Parameter")
city = st.sidebar.selectbox("Kota tujuan", config.CITIES, index=0)
cat_opt = st.sidebar.selectbox("Preferensi kategori", ["Semua"] + config.CATEGORIES, index=2)
category = None if cat_opt == "Semua" else cat_opt
n_recs = st.sidebar.slider("Jumlah destinasi", 3, 8, 5)
use_budget = st.sidebar.checkbox("Batasi harga tiket per destinasi")
budget = st.sidebar.number_input("Harga maks (Rp)", 0, 1_000_000, 50_000, 5_000) if use_budget else None

st.sidebar.subheader("DBSCAN")
mode_label = st.sidebar.radio("Mode clustering", ["Per kota", "Global 5 kota"], horizontal=True)
mode = "per_kota" if mode_label == "Per kota" else "global"
eps_label = st.sidebar.radio("Metode / penentuan eps", ["Grid (Silhouette maks, noise dibatasi)",
                                                        "Knee K-Distance (Pers. 2.2)", "HDBSCAN (tanpa eps)", "Manual"])
eps_method = "knee" if eps_label.startswith("Knee") else "hdbscan" if eps_label.startswith("HDBSCAN") else "grid"
eps_manual = st.sidebar.slider("eps manual (km)", 0.25, 8.0, 2.0, 0.25) if eps_label == "Manual" else None
max_noise = st.sidebar.slider("Batas rasio noise (mode grid)", 0.10, 0.50, 0.30, 0.05)
min_pts = st.sidebar.number_input("MinPts", 3, 10, config.MIN_PTS, help="Default Pers. 2.1: max(2d, 4) = 4")

st.sidebar.subheader("LLM")
use_llm = st.sidebar.toggle("Gunakan Groq LLM", value=True)
key_input = st.sidebar.text_input("Groq API key (opsional, override .env)", type="password")
api_key = key_input or config.GROQ_API_KEY

# ------------------------------------------------------------------ run
dest, report, dropped = load_data()
clustered, metrics, kdist, sweeps = run_clustering(mode, eps_method, max_noise, int(min_pts), eps_manual)
city_df = clustered[clustered["City"] == city]
cluster_ids = sorted(set(city_df["Cluster_Id"]) - {"NOISE"})
cluster_choice = st.sidebar.selectbox("Klaster", ["auto"] + cluster_ids)

db = get_db()

st.title("Mode Analisis")
st.caption("DBSCAN (Haversine) → AHP semi-dinamis → LLM | Dataset Indonesia Tourism Destination (Kaggle), 5 kota Pulau Jawa")

tabs = st.tabs(["Rekomendasi", "Evaluasi DBSCAN", "AHP", "Perbandingan & Token", "Data", "Log"])

# ================================================================== TAB 1
with tabs[0]:
    run = st.button("Buat rekomendasi", type="primary")
    if run or "rec" in st.session_state:
        if run:
            with st.spinner("Menjalankan pipeline DBSCAN → AHP → LLM..."):
                rec = recommend(clustered, city, category, n_recs, budget, cluster_choice,
                                use_llm=use_llm, api_key=api_key)
            st.session_state["rec"] = rec
            db.log_recommendation(rec, mode)
        rec = st.session_state["rec"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Preset AHP", rec.preset)
        c2.metric("Consistency Ratio", f"{rec.ahp_result.cr:.4f}", "konsisten" if rec.ahp_result.consistent else "TIDAK")
        c3.metric("Klaster terpilih", rec.chosen_cluster)
        c4.metric("Token Reduction Rate", f"{rec.tokens['token_reduction_rate_%']}%")

        left, right = st.columns([1, 1])
        with left:
            st_folium(cluster_map(clustered[clustered["City"] == rec.city], rec.recs),
                      height=480, use_container_width=True, returned_objects=[])
        with right:
            st.subheader("Itinerary")
            show = rec.recs[["Place_Name", "Category", "Price", "Rating", "Time_Minutes", "AHP_Score"]].copy()
            show.insert(0, "Urutan", range(1, len(show) + 1))
            show["Jarak (km)"] = [0.0] + [round(x, 2) for x in rec.legs]
            show["Price"] = show["Price"].map(rupiah)
            show["AHP_Score"] = show["AHP_Score"].round(3)
            st.dataframe(show, hide_index=True, width="stretch")
            if rec.category:
                match_pct = (rec.recs["Category"] == rec.category).mean() * 100
                if match_pct < 100:
                    in_city = rec.candidates[rec.candidates["Category"] == rec.category]
                    st.warning(f"Kesesuaian kategori {match_pct:.0f}%. Destinasi {rec.category} di {rec.city}: "
                               f"{len(in_city)}, sebaran klaster: {in_city['Cluster_Id'].value_counts().to_dict()}. "
                               "Destinasi berstatus NOISE tidak masuk itinerary klaster.")
            st.caption(f"Total jarak {sum(rec.legs):.2f} km | durasi {int(rec.recs['Time_Minutes'].sum())} menit | "
                       f"tiket {rupiah(rec.recs['Price'].sum())}")

        st.subheader("Narasi rekomendasi")
        lr = rec.llm_result
        badge = f"LLM: **{lr.mode}**" + (f" ({lr.model}, {lr.latency_s}s)" if lr.mode == "groq" else "")
        st.markdown(badge)
        if lr.error:
            st.warning(f"Groq gagal, fallback ke template: {lr.error[:200]}")
        st.markdown(lr.text)
        g = rec.grounding
        (st.success if g["grounded"] else st.error)(
            f"Grounding check: {g['destinasi_konteks_disebut']}/{g['destinasi_konteks_total']} destinasi konteks disebut, "
            f"destinasi di luar konteks: {g['destinasi_di_luar_konteks'] or 'tidak ada'}")
        with st.expander("Konteks terstruktur yang dikirim ke LLM"):
            st.json(json.loads(rec.structured_context))
    else:
        st.info("Atur parameter di sidebar lalu klik **Buat rekomendasi**.")

# ================================================================== TAB 2
with tabs[1]:
    st.subheader("Metrik kualitas klaster")
    st.caption("Silhouette dihitung dengan matriks jarak Haversine (noise dikecualikan). DBI & CHI memakai "
               "proyeksi koordinat ke km. Rasio noise wajib dibaca bersama Silhouette.")
    both = []
    for m_name, m_key in [("Per kota", "per_kota"), ("Global 5 kota", "global")]:
        _, mt, _, _ = run_clustering(m_key, eps_method, max_noise, int(min_pts), eps_manual)
        both.append(mt.assign(mode=m_name))
    allm = pd.concat(both, ignore_index=True)
    st.dataframe(allm[["mode", "unit", "eps_km", "sumber_eps", "eps_knee_km", "min_pts", "n_titik", "n_klaster",
                       "n_noise", "rasio_noise", "silhouette", "davies_bouldin", "calinski_harabasz"]],
                 hide_index=True, width="stretch")
    pk = allm[allm["mode"] == "Per kota"]
    ca, cb_, cc = st.columns(3)
    ca.metric("Rata-rata Silhouette per kota", f"{pk['silhouette'].mean():.4f}")
    cb_.metric("Rata-rata DBI per kota", f"{pk['davies_bouldin'].mean():.4f}")
    cc.metric("Rata-rata noise per kota", f"{pk['rasio_noise'].mean():.2%}")

    unit = st.selectbox("Detail unit", list(kdist.keys()))
    kd, knee_idx, eps_knee = kdist[unit]
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Grafik K-Distance ({unit})**, knee = {eps_knee:.3f} km")
        kdf = pd.DataFrame({"titik (urut)": np.arange(len(kd)), "jarak k-NN (km)": kd})
        line = alt.Chart(kdf).mark_line().encode(x="titik (urut)", y="jarak k-NN (km)")
        rule = alt.Chart(pd.DataFrame({"y": [eps_knee]})).mark_rule(color="red", strokeDash=[4, 4]).encode(y="y")
        st.altair_chart(line + rule, width="stretch")
    with col2:
        st.markdown(f"**Sensitivitas eps ({unit})**")
        sw = sweeps[unit].copy()
        long = sw.melt(id_vars="eps_km", value_vars=["silhouette", "rasio_noise"], var_name="metrik", value_name="nilai")
        st.altair_chart(alt.Chart(long).mark_line(point=True).encode(x="eps_km", y="nilai", color="metrik"),
                        width="stretch")
        with st.expander("Tabel sweep eps"):
            st.dataframe(sw, hide_index=True)
    st.markdown("**Peta klaster**")
    map_df = clustered if unit == "Global" else clustered[clustered["City"] == unit]
    st_folium(cluster_map(map_df), height=450, use_container_width=True, returned_objects=[], key="clmap")

# ================================================================== TAB 3
with tabs[2]:
    st.subheader("Konsistensi seluruh preset AHP")
    st.dataframe(ahp.all_presets_table(), hide_index=True, width="stretch")
    st.caption("Nilai kepentingan relatif antar kriteria masih draft peneliti dan perlu divalidasi bersama pembimbing.")
    crit = pd.DataFrame([c for c in ahp.CRITERIA if c[0] in ahp.region_keys()],
                        columns=["kode", "kriteria", "tipe", "kolom dataset"])
    st.markdown("**Kriteria**")
    st.dataframe(crit, hide_index=True, width="stretch")
    preset_name = st.selectbox("Lihat matriks perbandingan berpasangan", list(ahp.PRESET_IMPORTANCE.keys()),
                               index=list(ahp.PRESET_IMPORTANCE).index(ahp.preset_for(category)))
    res = ahp.get_preset(preset_name)
    mat = pd.DataFrame(res.matrix, index=res.keys, columns=res.keys).round(3)
    st.dataframe(mat, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("λmax", f"{res.lambda_max:.4f}")
    c2.metric("CI", f"{res.ci:.4f}")
    c3.metric("CR", f"{res.cr:.4f}")
    if "rec" in st.session_state:
        rec = st.session_state["rec"]
        st.markdown(f"**Skor AHP kandidat {rec.city}** (top 20, nilai kriteria sudah dinormalisasi)")
        cols = ["Place_Name", "Category", "Cluster_Id", "AHP_Score"] + [f"n_{k}" for k in ahp.CRITERIA_KEYS if f"n_{k}" in rec.candidates.columns]
        st.dataframe(rec.candidates[cols].head(20).round(3), hide_index=True, width="stretch")
        st.markdown("**Peringkat klaster**")
        st.dataframe(rec.cluster_scores, hide_index=True, width="stretch")

# ================================================================== TAB 4
with tabs[3]:
    if "rec" not in st.session_state:
        st.info("Buat rekomendasi dulu di tab Rekomendasi.")
    else:
        rec = st.session_state["rec"]
        st.subheader("DBSCAN-AHP vs Rule-based statis")
        st.dataframe(rec.comparison, width="stretch")
        st.caption("Rule-based: filter kota + kategori, urut Rating lalu jumlah rating. "
                   "Metrik jarak memakai Haversine. Skor AHP rule-based dihitung dengan preset yang sama.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Rekomendasi rule-based**")
            st.dataframe(rec.rule_recs[["Place_Name", "Category", "Rating", "Price", "Cluster_Id"]],
                         hide_index=True, width="stretch")
        with c2:
            st_folium(cluster_map(clustered[clustered["City"] == rec.city], rec.recs, rec.rule_recs),
                      height=380, use_container_width=True, returned_objects=[], key="cmpmap")

        st.subheader("Efisiensi token: Structured Context vs Naive RAG")
        t = rec.tokens
        tdf = pd.DataFrame({"pendekatan": ["Structured (DBSCAN-AHP)", "Naive RAG monolitik"],
                            "token prompt": [t["structured_prompt_tokens"], t["naive_prompt_tokens"]]})
        st.altair_chart(alt.Chart(tdf).mark_bar().encode(x="token prompt", y="pendekatan"), width="stretch")
        st.write(f"Token Reduction Rate = (naive − structured) / naive = **{t['token_reduction_rate_%']}%** "
                 f"(tokenizer: {t['tokenizer']}).")
        if t["groq_prompt_tokens_aktual"]:
            st.write(f"Token prompt aktual dari Groq (structured): {t['groq_prompt_tokens_aktual']}")

# ================================================================== TAB 5
with tabs[4]:
    st.subheader("Laporan persiapan data")
    st.caption(f"Wilayah: {config.REGION_LABEL} (REGION={config.REGION})")
    if report.get("region") == "jabodetabek":
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Titik OSM bersih", report.get("osm_destinasi_bersih", 0))
        o2.metric("Cocok dengan Kaggle", report.get("cocok_kaggle_osm", 0))
        o3.metric("Hotel (OSM)", report.get("jumlah_hotel", 0))
        o4.metric("Titik transit (OSM)", report.get("jumlah_titik_transit", 0))
        st.markdown("**Sumber data per destinasi**")
        st.dataframe(pd.Series(report.get("per_sumber", {}), name="jumlah"))
        st.markdown("**Atribut destinasi OSM yang diimputasi dari median Kaggle per kategori**")
        st.dataframe(pd.Series(report.get("imputasi_atribut_osm", {}), name="jumlah diisi"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Destinasi awal", report["baris_awal"])
    c2.metric("Destinasi akhir", report["baris_akhir"])
    c3.metric("Time_Minutes kosong (awal)", report["missing_time_minutes"])
    c4.metric("Duplikat user-place (rating)", report["duplikat_user_place"])
    st.markdown("**Outlier koordinat dibuang** (> 100 km dari median koordinat kotanya)")
    st.dataframe(dropped, hide_index=True)
    st.markdown("**Imputasi Time_Minutes (median per kategori)**")
    imp = pd.DataFrame(report["imputasi_time_minutes"]["per_kategori"]).T
    st.dataframe(imp, width="stretch")
    st.markdown("**Distribusi per kota & kategori**")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.Series(report["per_kota"], name="jumlah"))
    c2.dataframe(pd.Series(report["per_kategori"], name="jumlah"))
    st.markdown("**Statistik deskriptif**")
    st.dataframe(pd.DataFrame(report["statistik"]), width="stretch")

# ================================================================== TAB 6
with tabs[5]:
    st.write(f"Status PostgreSQL: **{db.status}**")
    if db.ok:
        if st.button("Simpan dataset + hasil klaster ke tabel destinations"):
            db.save_destinations(clustered)
            st.success("Tersimpan.")
        st.dataframe(db.recent_logs(), hide_index=True, width="stretch")
    else:
        st.caption("Jalankan `docker compose up -d` dan isi DATABASE_URL di .env untuk mengaktifkan logging.")
