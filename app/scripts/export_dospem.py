"""Ekspor seluruh data yang dipakai & diuji ke CSV untuk diserahkan ke dosen pembimbing.

Output: outputs/bahan_dospem/*.csv (UTF-8 dengan BOM supaya huruf terbaca benar di Excel).
Daftar isi + penjelasan tiap file ada di 00_daftar_file.csv.

Prasyarat (sudah dijalankan sebelumnya): run_experiment, run_blackbox (REGION=lima_kota & jabodetabek),
run_baseline_llm. Script ini TIDAK memanggil Groq/internet, hanya membaca data & hasil yang sudah ada.

Jalankan dari folder app/:  python -m scripts.export_dospem
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from src import accessibility, ahp, config
from src.clustering import EPS_GRID_KM, MAX_CLUSTER_SHARE, MAX_NOISE, cluster_destinations
from src.data_prep import prepare

OUT = config.OUTPUT_DIR / "bahan_dospem"
FILES: list[dict] = []

SKENARIO_DIUJI = {  # id -> (yang diuji, ekspektasi dalam kalimat)
    "LK01": ("Kota + kategori", "Kota Jakarta, kategori Budaya terbaca"),
    "LK02": ("Kategori + penekanan harga", "Kota Bandung, kategori Cagar Alam, bobot kriteria harga naik"),
    "LK03": ("Kota di luar cakupan", "Malang dialihkan ke kota terdekat (Surabaya), kategori Cagar Alam"),
    "LK04": ("Kategori Bahari", "Kota Yogyakarta, kategori Bahari"),
    "LK05": ("Kalimat tanpa kategori eksplisit", "Kota Semarang"),
    "LK06": ("Kategori + fitur hotel", "Kota Surabaya, kategori Pusat Perbelanjaan, daftar hotel terdekat tidak kosong"),
    "LK07": ("Kota di luar cakupan tanpa kategori", "Bali dialihkan ke kota dalam cakupan"),
    "LK08": ("Jumlah destinasi dari prompt", "Tepat 3 destinasi, kota Yogyakarta, kategori Budaya"),
    "LK09": ("Tanpa kota dan kategori", "Sistem tidak error dan tetap memberi rekomendasi"),
    "LK10": ("Kategori + minat spesifik (masjid)", "Kota Semarang, kategori Tempat Ibadah, 2 masjid (semua masjid Semarang di dataset) masuk itinerary"),
    "LK11": ("Input acak", "Sistem tidak error dan tetap memberi rekomendasi"),
    "LK12": ("Durasi (2 hari) menjadi jumlah destinasi", "Tepat 8 destinasi, kota Bandung"),
    "LK13": ("Filter budget", "Kota Jakarta, semua harga tiket <= Rp10.000"),
    "LK14": ("Filter gratis", "Kota Yogyakarta, semua harga tiket Rp0"),
    "LK15": ("Penekanan akses transportasi", "Kota Jakarta, bobot kriteria akses transportasi naik"),
    "LK16": ("Kota di luar cakupan + kategori", "Solo dialihkan ke Yogyakarta, kategori Budaya"),
    "LK17": ("Preferensi waktu (sunset)", "Kota Jakarta, destinasi Bahari di urutan terakhir, selesai setelah 15:00"),
    "LK18": ("Minat spesifik tanpa kategori (kafe)", "Kota Bandung, minimal 2 destinasi yang nama/deskripsinya memuat kafe/kopi"),
    "LK19": ("Durasi seharian", "Kota Yogyakarta, jumlah destinasi ditambah sampai jadwal selesai setelah 15:30"),
    "LK20": ("Minat spesifik + imbuhan (kulineran)", "Kota Bandung, minimal 3 destinasi kuliner"),
    "LK21": ("Prompt kompleks (waktu + beberapa minat)", "Mulai 08:00, ada kafe, selesai setelah 15:30, sunset diganti pantai/alam di akhir atau dilaporkan tidak tersedia"),
    "LK22": ("Jenis tempat yang tidak ada di dataset", "Sistem memberi tahu hiburan malam belum tersedia"),
    "LK23": ("Minat yang tidak ada di kota tujuan", "Kafe tidak ada di data Jakarta, sistem memberi tahu dengan jujur"),
    "LK24": ("Prompt parafrase tanpa kata kunci (semantic retrieval)", "Kota Bandung, minimal 2 destinasi dipilih berdasarkan kemiripan makna"),
    "LK25": ("Prioritas 'paling sesuai'", "Kota Jakarta, minimal 4 dari 5 destinasi dipilih berdasarkan kemiripan makna (rute boleh lebih jauh)"),
}
KODE = {k: f"C{i + 1}" for i, k in enumerate(ahp.CRITERIA_KEYS)}
SUMBER_KRITERIA = {
    "rating": "Kaggle (kolom Rating)", "jumlah_rating": "Kaggle (jumlah baris tourism_rating per destinasi)",
    "kesesuaian_kategori": "Prompt pengguna vs kolom Category Kaggle",
    "kepadatan": "Hasil DBSCAN (jumlah tetangga dalam radius eps)",
    "jarak_pusat": "Hasil DBSCAN (jarak Haversine ke centroid klaster)", "harga": "Kaggle (kolom Price)",
    "durasi": "Kaggle (kolom Time_Minutes, kosong diisi median kategori)",
    "akses_transportasi": "OpenStreetMap (stasiun/halte/terminal terdekat)",
    "akomodasi": "OpenStreetMap (jumlah hotel radius 1 km)",
}


def save(df: pd.DataFrame, name: str, isi: str, sumber: str, bab: str) -> None:
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    FILES.append({"file": name, "jumlah_baris": len(df), "isi": isi, "sumber / cara dihasilkan": sumber,
                  "dipakai di": bab})
    print(f"  {name:45} {len(df):>5} baris")


def _read(name: str) -> pd.DataFrame | None:
    p = config.OUTPUT_DIR / name
    if not p.exists():
        print(f"  (lewati, {name} belum ada)")
        return None
    return pd.read_csv(p)


def norm(s) -> str:
    import re
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    print(f"Ekspor ke {OUT}")

    # ------------------------------------------------------------ 1. data & preprocessing
    prep = prepare(region="lima_kota")
    rep, d = prep.report, prep.destinations
    raw = pd.read_csv(config.DATA_DIR / "tourism_with_id.csv")
    per_kota = pd.DataFrame({
        "kota": config.REGION_CITIES["lima_kota"],
    })
    per_kota["destinasi_mentah"] = per_kota["kota"].map(raw["City"].value_counts()).fillna(0).astype(int)
    per_kota["outlier_koordinat_dibuang"] = per_kota["kota"].map(prep.dropped["City"].value_counts()).fillna(0).astype(int)
    per_kota["destinasi_bersih"] = per_kota["kota"].map(d["City"].value_counts()).fillna(0).astype(int)
    for cat in config.CATEGORIES:
        per_kota[f"kategori: {cat}"] = per_kota["kota"].map(
            d[d["Category"] == cat]["City"].value_counts()).fillna(0).astype(int)
    tot = per_kota.drop(columns="kota").sum()
    per_kota = pd.concat([per_kota, pd.DataFrame([{"kota": "TOTAL", **tot.to_dict()}])], ignore_index=True)
    save(per_kota, "01_dataset_per_kota.csv", "Jumlah destinasi Kaggle per kota sebelum/sesudah pembersihan dan per kategori",
         "tourism_with_id.csv (Kaggle) diolah src/data_prep.py", "BAB IV pengumpulan & preprocessing data")

    langkah = pd.DataFrame([
        {"langkah": "Data awal destinasi", "nilai": rep["baris_awal"]},
        {"langkah": "Data awal rating", "nilai": rep["rating_awal"]},
        {"langkah": "Kolom dibuang", "nilai": ", ".join(rep["kolom_dibuang"])},
        {"langkah": "Time_Minutes kosong (diisi median per kategori)", "nilai": rep["missing_time_minutes"]},
        {"langkah": "Outlier koordinat (> 100 km dari median kota) dibuang", "nilai": len(rep["outlier_koordinat"])},
        {"langkah": "Duplikat rating user-destinasi (dirata-rata)", "nilai": rep["duplikat_user_place"]},
        {"langkah": "Data akhir destinasi", "nilai": rep["baris_akhir"]},
        {"langkah": "Hotel OSM (5 kota)", "nilai": rep.get("jumlah_hotel", 0)},
        {"langkah": "Titik transit OSM (5 kota)", "nilai": rep.get("jumlah_titik_transit", 0)},
    ])
    save(langkah, "02_langkah_preprocessing.csv", "Ringkasan tiap langkah pembersihan data dan jumlah data yang terdampak",
         "src/data_prep.py (laporan prepare())", "BAB IV preprocessing")
    save(prep.dropped.reset_index(drop=True), "03_outlier_koordinat.csv",
         "Destinasi yang dibuang karena koordinatnya jauh di luar kota (> 100 km dari median)",
         "src/data_prep.py detect_geo_outliers", "BAB IV preprocessing")
    stat = d[["Price", "Rating", "Time_Minutes", "Rating_Count", "Dist_Transit_Km", "Hotels_1km"]].describe().T
    stat = stat.round(3).reset_index().rename(columns={"index": "atribut"})
    save(stat, "04_statistik_deskriptif.csv", "Statistik deskriptif atribut numerik destinasi (setelah preprocessing)",
         "pandas describe() atas data bersih", "BAB IV deskripsi data")

    # ------------------------------------------------------------ 2. DBSCAN
    cr = cluster_destinations(d, "per_kota", eps_method="grid")
    sweeps = []
    for unit, sw in cr.sweeps.items():
        sw = sw.copy()
        chosen = cr.metrics.loc[cr.metrics["unit"] == unit, "eps_km"]
        sw.insert(0, "kota", unit)
        sw["memenuhi_syarat"] = ((sw["rasio_noise"] <= MAX_NOISE) & (sw["n_klaster"] >= 2)
                                 & (sw["klaster_terbesar"] <= MAX_CLUSTER_SHARE) & sw["silhouette"].notna())
        sw["dipilih"] = sw["eps_km"].round(3).isin(chosen.round(3))
        relaxed = sw["dipilih"].any() and not sw.loc[sw["dipilih"], "memenuhi_syarat"].any()
        sw["keterangan"] = ""
        if relaxed:
            sw.loc[sw["dipilih"], "keterangan"] = (
                f"tidak ada eps yang membuat klaster terbesar <= {MAX_CLUSTER_SHARE:.0%}, batas ini dilonggarkan "
                "(syarat noise dan >= 2 klaster tetap berlaku)")
        sweeps.append(sw)
    save(pd.concat(sweeps, ignore_index=True), "05_dbscan_pencarian_eps.csv",
         f"Grid search eps {EPS_GRID_KM} km per kota. Syarat: noise <= {MAX_NOISE:.0%}, >= 2 klaster, klaster "
         f"terbesar <= {MAX_CLUSTER_SHARE:.0%}. eps dipilih = Silhouette tertinggi yang memenuhi syarat",
         f"src/clustering.py sweep_eps + select_eps, MinPts = {config.MIN_PTS}", "BAB IV penentuan parameter DBSCAN")
    save(cr.metrics, "06_dbscan_hasil_per_kota.csv",
         "Hasil DBSCAN final per kota: eps, jumlah klaster, noise, Silhouette, Davies-Bouldin, Calinski-Harabasz",
         "src/clustering.py cluster_destinations (eps_method=grid)", "BAB IV hasil clustering")
    cols = ["Place_Id", "Place_Name", "City", "Category", "Price", "Rating", "Rating_Count", "Time_Minutes",
            "Lat", "Long", "Cluster", "Cluster_Id", "Local_Density", "Dist_To_Center_Km",
            "Dist_Transit_Km", "Nearest_Transit", "Hotels_1km"]
    dc = cr.df[[c for c in cols if c in cr.df]].copy()
    save(dc, "07_destinasi_5kota_hasil_klaster.csv",
         "Seluruh destinasi bersih + label klaster DBSCAN (-1 = noise) + fitur kriteria AHP per destinasi",
         "data_prep + clustering + accessibility (OSM)", "BAB IV / lampiran data")
    ek = _read("eksperimen_wilayah.csv")
    if ek is not None:
        save(ek, "08_eksperimen_wilayah.csv",
             "Perbandingan Silhouette/DBI/noise: A) Kaggle 5 kota, B) Kaggle Jakarta, C) Jabodetabek Kaggle+OSM, "
             "untuk metode eps grid, knee, dan HDBSCAN", "scripts/run_experiment.py",
             "BAB IV eksperimen pembanding wilayah & metode")

    # ------------------------------------------------------------ 3. AHP
    keys = ahp.CRITERIA_KEYS
    krit = pd.DataFrame([{"kode": KODE[k], "kriteria": k, "keterangan": lab, "tipe": tipe, "kolom data": col,
                          "sumber data": SUMBER_KRITERIA[k]} for k, lab, tipe, col in ahp.CRITERIA])
    save(krit, "09_ahp_kriteria.csv", "9 kriteria AHP: tipe benefit/cost dan sumber datanya",
         "src/ahp.py CRITERIA", "BAB III/IV kriteria AHP")
    imp = pd.DataFrame([{"preset": p, **{f"{KODE[k]} {k}": v for k, v in zip(keys, vals)}}
                        for p, vals in ahp.PRESET_IMPORTANCE.items()])
    save(imp, "10_ahp_skor_kepentingan_preset.csv",
         "Skor kepentingan 1-9 tiap kriteria per preset (judgement peneliti). Matriks perbandingan berpasangan "
         "diturunkan dari rasio skor ini lalu dibulatkan ke skala Saaty",
         "src/ahp.py PRESET_IMPORTANCE", "BAB IV pembobotan AHP")
    w = ahp.all_presets_table(keys)
    w = w.rename(columns={k: f"{KODE[k]} {k}" for k in keys})
    save(w, "11_ahp_bobot_dan_konsistensi.csv", "Bobot prioritas tiap kriteria, lambda maks, CI, CR per preset",
         "src/ahp.py compute_ahp (Pers. 2.9-2.12)", "BAB IV pembobotan & uji konsistensi AHP")
    mats = []
    for p in ahp.PRESET_IMPORTANCE:
        A = ahp.get_preset(p, keys).matrix
        for i, ki in enumerate(keys):
            mats.append({"preset": p, "baris": f"{KODE[ki]} {ki}",
                         **{KODE[kj]: round(float(A[i, j]), 4) for j, kj in enumerate(keys)}})
    save(pd.DataFrame(mats), "12_ahp_matriks_perbandingan.csv",
         "Matriks perbandingan berpasangan 9x9 tiap preset (nilai a_ij skala Saaty)",
         "src/ahp.py pairwise_from_importance", "BAB IV / lampiran AHP")
    emp = []
    for p in ahp.PRESET_IMPORTANCE:
        base = ahp.get_preset(p, keys)
        for e in [k for k in keys if k != "kesesuaian_kategori"]:
            r = ahp.get_weights(p, keys, [e])
            emp.append({"preset": p, "kriteria_ditekankan": f"{KODE[e]} {e}",
                        "bobot_awal": round(base.weight_of(e), 4), "bobot_setelah": round(r.weight_of(e), 4),
                        "CR_setelah": round(r.cr, 4), "diterima (CR<0,1)": not r.fallback})
    save(pd.DataFrame(emp), "13_ahp_uji_penekanan_kriteria.csv",
         "Uji bobot dinamis: tiap kriteria ditekankan (+3 skor kepentingan) di tiap preset, cek CR tetap < 0,1",
         "src/ahp.py get_weights", "BAB IV pengujian AHP dinamis")

    # ------------------------------------------------------------ 4. OSM aksesibilitas
    hot, tra = prep.hotels, prep.transit
    acc = pd.DataFrame({"kota": config.REGION_CITIES["lima_kota"]})
    acc["hotel_osm"] = acc["kota"].map(hot["kabkota"].value_counts()).fillna(0).astype(int) if len(hot) else 0
    acc["titik_transit_osm"] = acc["kota"].map(tra["kabkota"].value_counts()).fillna(0).astype(int) if len(tra) else 0
    g = d.groupby("City")
    acc["median_jarak_transit_km"] = acc["kota"].map(g["Dist_Transit_Km"].median()).round(2)
    acc["median_hotel_radius_1km"] = acc["kota"].map(g["Hotels_1km"].median())
    acc["destinasi_tanpa_hotel_1km_%"] = acc["kota"].map(g["Hotels_1km"].apply(lambda s: 100 * (s == 0).mean())).round(1)
    save(acc, "14_osm_hotel_transit_per_kota.csv",
         "Data pengayaan OpenStreetMap: jumlah hotel & titik transit (stasiun/terminal/halte BRT) per kota",
         "scripts/fetch_osm.py --region lima_kota (bbox destinasi + 5 km), (c) OpenStreetMap contributors ODbL",
         "BAB IV pengayaan data")

    # ------------------------------------------------------------ 5. black-box
    bb = _read("blackbox_lima_kota.csv")
    if bb is not None:
        sk = pd.DataFrame([{"id": i, "prompt": p, "yang_diuji": SKENARIO_DIUJI.get(i, ("", ""))[0],
                            "ekspektasi": SKENARIO_DIUJI.get(i, ("", ""))[1]} for i, p in zip(bb["id"], bb["prompt"])])
        save(sk, "15_blackbox_skenario.csv", "Daftar skenario black-box: prompt, aspek yang diuji, ekspektasi",
             "scripts/run_blackbox.py SCENARIOS_LIMA_KOTA", "BAB IV pengujian black-box")
        lookup = {(r.City, norm(r.Place_Name)): r.Category for r in dc.itertuples()}

        def sesuai(row):
            cats = [c for c in str(row["kategori"]).split(",") if c and c != "nan"]
            names = [n.strip() for n in str(row["destinasi"]).split("|") if n.strip()]
            if not cats or not names:
                return np.nan
            return round(100 * sum(lookup.get((row["kota"], norm(n))) in cats for n in names) / len(names), 1)

        bb["sesuai_kategori_%"] = bb.apply(sesuai, axis=1)
        keep = ["id", "prompt", "kota_diminta", "kota", "di_luar_cakupan", "kategori", "penekanan", "budget", "n",
                "destinasi", "sesuai_kategori_%", "hotel", "alternatif", "grounded", "nama_kembar", "model",
                "groq_prompt_tok", "groq_completion_tok", "tok_struktur", "tok_naive", "TRR_%", "intent_s",
                "llm_latency_s", "total_s", "hasil", "catatan"]
        save(bb[[c for c in keep if c in bb]], "16_blackbox_hasil.csv",
             "Hasil tiap skenario: hasil parsing intent, destinasi terpilih, % destinasi sesuai kategori yang diminta, "
             "grounding narasi, token aktual Groq, Token Reduction Rate, latency, PASS/FAIL",
             "scripts/run_blackbox.py (model openai/gpt-oss-120b via Groq)", "BAB IV pengujian black-box & token")
    bj = _read("blackbox.csv")
    if bj is not None:
        save(bj, "17_blackbox_jabodetabek_pembanding.csv",
             "Hasil black-box versi Jabodetabek (eksperimen pembanding, bukan versi utama)",
             "scripts/run_blackbox.py dengan REGION=jabodetabek", "BAB IV eksperimen pembanding")

    # ------------------------------------------------------------ 6. baseline LLM langsung
    bl = _read("baseline_llm.csv")
    if bl is not None:
        save(bl, "18_baseline_llm_per_run.csv",
             "Sistem vs LLM langsung (tanpa data) per prompt per run: verifikasi destinasi, jarak, rute, harga, budget",
             "scripts/run_baseline_llm.py, model & temperature sama", "BAB IV perbandingan dengan LLM langsung")
        metrics = ["terverifikasi_dataset_%", "terverifikasi_osm_%", "tidak_terverifikasi_%", "jarak_rata2_km",
                   "rute_km", "akurasi_harga_%", "patuh_budget_%", "konsistensi_jaccard", "prompt_tok"]
        summ = bl.groupby("pendekatan")[[m for m in metrics if m in bl]].mean().round(2).T.reset_index()
        summ = summ.rename(columns={"index": "metrik"})
        save(summ, "19_baseline_llm_ringkasan.csv", "Rata-rata metrik Sistem vs LLM langsung",
             "agregasi 18_baseline_llm_per_run.csv", "BAB IV perbandingan dengan LLM langsung")
    rawp = config.OUTPUT_DIR / "baseline_llm_raw.jsonl"
    if rawp.exists() and bl is not None:
        from scripts.run_baseline_llm import match_dataset

        cache_p = config.OUTPUT_DIR / ".cache_nominatim.json"
        cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
        kota = bl.drop_duplicates("id").set_index("id")["kota"].to_dict()
        rows = []
        for line in rawp.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            city = kota.get(r["id"])
            try:
                data = json.loads(r["raw"][r["raw"].find("{"): r["raw"].rfind("}") + 1])
                prices = {str(x.get("nama")).strip(): x.get("harga_tiket_rp") for x in data.get("destinasi", [])}
            except Exception:
                prices = {}
            for urut, name in enumerate(r["destinasi"], 1):
                m = match_dataset(name, city, d)
                osm = cache.get(f"{name}|{city}", "belum dicek")
                status = ("ada di dataset" if m is not None else "ditemukan di OSM" if osm not in (None, "belum dicek")
                          else "tidak terverifikasi" if osm is None else "belum dicek")
                rows.append({"id": r["id"], "run": r["run"], "prompt": r["prompt"], "kota": city, "urutan": urut,
                             "destinasi_LLM": name, "status": status,
                             "cocok_dengan_dataset": m["Place_Name"] if m is not None else "",
                             "harga_klaim_LLM": prices.get(name), "harga_dataset": m["Price"] if m is not None else "",
                             "review_manual": ""})
        save(pd.DataFrame(rows), "20_baseline_llm_destinasi.csv",
             "Setiap destinasi yang disebut LLM langsung + status verifikasinya (dataset / OSM / tidak terverifikasi) "
             "+ klaim harga LLM vs harga dataset. Kolom review_manual untuk dicek manual: status 'tidak terverifikasi' "
             "bisa berarti halusinasi ATAU tempat nyata yang tidak ditemukan Nominatim", "baseline_llm_raw.jsonl + pencocokan nama + cache Nominatim",
             "BAB IV / lampiran bukti halusinasi")

    idx = pd.DataFrame(FILES)
    idx.to_csv(OUT / "00_daftar_file.csv", index=False, encoding="utf-8-sig")
    print(f"\n{len(FILES)} file + 00_daftar_file.csv tersimpan di {OUT}")


if __name__ == "__main__":
    main()
