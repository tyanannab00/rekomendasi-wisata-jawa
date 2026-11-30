"""Evaluasi batch untuk bahan BAB IV / bimbingan.

Output ke app/outputs/:
- dbscan_metrics.csv       : metrik klaster per kota & global (eps grid dan knee)
- ahp_presets.csv          : bobot, lambda_max, CI, CR tiap preset
- skenario_rekomendasi.csv : 5 kota x 7 preferensi, bandingkan DBSCAN-AHP vs rule-based + token
- ringkasan.md             : ringkasan angka utama

Jalankan dari folder app/:  python -m scripts.run_evaluation
"""
from __future__ import annotations

import pandas as pd

from src import ahp, config
from src.clustering import cluster_destinations
from src.data_prep import prepare
from src.pipeline import recommend


def _table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:  # tabulate belum terinstall
        return "```\n" + df.to_string(index=False) + "\n```"


def main(n: int = 5) -> None:
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    prep = prepare()
    d = prep.destinations

    frames = []
    for mode in ["per_kota", "global"]:
        for method in ["grid", "knee"]:
            r = cluster_destinations(d, mode, eps_method=method)
            frames.append(r.metrics.assign(mode=mode, metode_eps=method))
    dbm = pd.concat(frames, ignore_index=True)
    dbm.to_csv(out / "dbscan_metrics.csv", index=False)

    presets = ahp.all_presets_table()
    presets.to_csv(out / "ahp_presets.csv", index=False)

    clustered = cluster_destinations(d, "per_kota", eps_method="grid").df
    rows = []
    for city in config.CITIES:
        for cat in [None] + config.CATEGORIES:
            rec = recommend(clustered, city, cat, n, use_llm=False)
            if rec.recs.empty:
                continue
            c = rec.comparison
            rows.append({
                "kota": city, "preferensi": cat or "Semua", "preset": rec.preset, "CR": round(rec.ahp_result.cr, 4),
                "klaster": rec.chosen_cluster,
                "kategori_tersedia_di_kota": int((clustered["City"].eq(city) & clustered["Category"].eq(cat)).sum()) if cat else None,
                "kategori_tersedia_di_klaster": int(rec.cluster_scores.set_index("Cluster_Id").loc[rec.chosen_cluster, "kategori_cocok"]) if cat and rec.chosen_cluster != "NOISE" else None,
                "jarak_rata2_usulan_km": c.loc["rata2_jarak_antar_destinasi_km", "DBSCAN-AHP (usulan)"],
                "jarak_rata2_rule_km": c.loc["rata2_jarak_antar_destinasi_km", "Rule-based statis"],
                "itinerary_usulan_km": c.loc["total_jarak_itinerary_km", "DBSCAN-AHP (usulan)"],
                "itinerary_rule_km": c.loc["total_jarak_itinerary_km", "Rule-based statis"],
                "kesesuaian_kategori_usulan_%": c.loc["kesesuaian_kategori_%", "DBSCAN-AHP (usulan)"],
                "kesesuaian_kategori_rule_%": c.loc["kesesuaian_kategori_%", "Rule-based statis"],
                "token_structured": rec.tokens["structured_prompt_tokens"],
                "token_naive": rec.tokens["naive_prompt_tokens"],
                "token_reduction_%": rec.tokens["token_reduction_rate_%"],
            })
    sk = pd.DataFrame(rows)
    sk.to_csv(out / "skenario_rekomendasi.csv", index=False)

    av = sk[sk["kategori_tersedia_di_kota"].fillna(0) > 0]
    pk = dbm[(dbm["mode"] == "per_kota") & (dbm["metode_eps"] == "grid")]
    gl = dbm[(dbm["mode"] == "global") & (dbm["metode_eps"] == "grid")].iloc[0]
    md = [
        "# Ringkasan Evaluasi Awal",
        "",
        f"- Destinasi setelah cleaning: {len(d)} (awal {prep.report['baris_awal']}, "
        f"{len(prep.dropped)} outlier koordinat dibuang)",
        f"- DBSCAN per kota (eps grid): Silhouette rata-rata {pk['silhouette'].mean():.4f}, "
        f"DBI rata-rata {pk['davies_bouldin'].mean():.4f}, noise rata-rata {pk['rasio_noise'].mean():.2%}",
        f"- DBSCAN global: Silhouette {gl['silhouette']:.4f}, DBI {gl['davies_bouldin']:.4f}, "
        f"{int(gl['n_klaster'])} klaster, noise {gl['rasio_noise']:.2%}",
        f"- AHP: {int(presets['konsisten (CR<0,1)'].sum())}/{len(presets)} preset konsisten, CR maks {presets['CR'].max():.4f}",
        f"- Skenario rekomendasi: {len(sk)} (5 kota x 7 preferensi, n={n})",
        f"- Rata-rata jarak antar destinasi: usulan {sk['jarak_rata2_usulan_km'].mean():.2f} km vs "
        f"rule-based {sk['jarak_rata2_rule_km'].mean():.2f} km",
        f"- Rata-rata total jarak itinerary: usulan {sk['itinerary_usulan_km'].mean():.2f} km vs "
        f"rule-based {sk['itinerary_rule_km'].mean():.2f} km",
        f"- Kesesuaian kategori (hanya skenario dengan preferensi & kategori tersedia di kota, {len(av)} skenario): "
        f"usulan {av['kesesuaian_kategori_usulan_%'].mean():.1f}% vs rule-based {av['kesesuaian_kategori_rule_%'].mean():.1f}%",
        f"- Token Reduction Rate rata-rata: {sk['token_reduction_%'].mean():.2f}%",
        "",
        "## DBSCAN per unit",
        "",
        _table(dbm),
    ]
    (out / "ringkasan.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
