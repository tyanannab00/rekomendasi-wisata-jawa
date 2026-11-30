"""Eksperimen wilayah untuk dilaporkan ke dosbing (sebelum update buku).

Skenario:
  A. Kaggle 5 kota (versi awal)
  B. Kaggle Jakarta saja (tanpa OSM), untuk melihat efek penambahan OSM
  C. Jabodetabek: Kaggle Jakarta + OSM Jabodetabek

Jalankan dari folder app/ SETELAH scripts.fetch_osm:
    python -m scripts.run_experiment
Hasil: outputs/eksperimen_wilayah.csv dan outputs/eksperimen_wilayah.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import config
from src.clustering import cluster_destinations
from src.data_prep import prepare


def _table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def run_scenario(name: str, dest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in ["knee", "grid", "hdbscan"]:
        r = cluster_destinations(dest, "per_kota", eps_method=method)
        m = r.metrics.copy()
        m.insert(0, "metode_eps", method)
        m.insert(0, "skenario", name)
        lengkap = dest.groupby("City")["Data_Lengkap"].mean() if "Data_Lengkap" in dest else None
        if lengkap is not None:
            m["data_lengkap_%"] = m["unit"].map(lambda u: round(100 * float(lengkap.get(u, 1.0)), 1))
        rows.append(m)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm-dir", default=str(config.OSM_DIR))
    args = ap.parse_args()
    osm_dir = Path(args.osm_dir)

    a = prepare(region="lima_kota").destinations
    b = a[a["City"] == "Jakarta"].copy()
    frames = [run_scenario("A. Kaggle 5 kota", a), run_scenario("B. Kaggle Jakarta saja", b)]
    prep_c = None
    if (osm_dir / "osm_destinations.csv").exists():
        prep_c = prepare(region="jabodetabek", osm_dir=osm_dir)
        frames.append(run_scenario("C. Jabodetabek (Kaggle + OSM)", prep_c.destinations))
    else:
        print(f"PERINGATAN: {osm_dir}/osm_destinations.csv belum ada, skenario C dilewati. "
              "Jalankan dulu: python -m scripts.fetch_osm")
    res = pd.concat(frames, ignore_index=True)
    cols = ["skenario", "metode_eps", "unit", "n_titik", "eps_km", "n_klaster", "rasio_noise", "silhouette",
            "davies_bouldin", "calinski_harabasz"] + (["data_lengkap_%"] if "data_lengkap_%" in res else [])
    res = res[cols]
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "eksperimen_wilayah.csv", index=False)

    summary = (res.groupby(["skenario", "metode_eps"])
               .agg(total_titik=("n_titik", "sum"), rata2_titik=("n_titik", "mean"),
                    silhouette=("silhouette", "mean"), dbi=("davies_bouldin", "mean"),
                    noise=("rasio_noise", "mean"), unit_gagal=("silhouette", lambda s: int(s.isna().sum())))
               .round(4).reset_index())
    md = ["# Eksperimen Wilayah", "", "## Ringkasan (rata-rata per unit kota/wilayah)", "", _table(summary), "",
          "`unit_gagal` = unit yang hanya membentuk < 2 klaster sehingga Silhouette tidak bisa dihitung.", ""]
    if prep_c is not None:
        r = prep_c.report
        md += ["## Data Jabodetabek", "",
               f"- Titik OSM mentah: {r.get('osm_mentah')}, setelah dibersihkan: {r.get('osm_destinasi_bersih')}",
               f"- Cocok dengan Kaggle (duplikat): {r.get('cocok_kaggle_osm')}",
               f"- Sumber destinasi akhir: {r.get('per_sumber')}",
               f"- Per wilayah: {r.get('per_kota')}",
               f"- Per kategori: {r.get('per_kategori')}",
               f"- Hotel: {r.get('jumlah_hotel')}, titik transit: {r.get('jumlah_titik_transit')}", ""]
    md += ["## Detail per unit", "", _table(res)]
    (out / "eksperimen_wilayah.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))


if __name__ == "__main__":
    main()
