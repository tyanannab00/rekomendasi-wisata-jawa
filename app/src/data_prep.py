"""Tahap persiapan data: load dataset Kaggle, cleaning, imputasi, dan agregasi rating.

Setiap langkah dicatat ke `report` supaya bisa langsung dipakai sebagai tabel di BAB IV.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .geo import haversine_km

GEO_OUTLIER_KM = 100.0  # destinasi > 100 km dari median koordinat kotanya dianggap salah koordinat


@dataclass
class PrepResult:
    destinations: pd.DataFrame
    ratings: pd.DataFrame
    report: dict = field(default_factory=dict)
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)
    hotels: pd.DataFrame = field(default_factory=pd.DataFrame)
    transit: pd.DataFrame = field(default_factory=pd.DataFrame)
    region: str = "lima_kota"


def load_raw(data_dir=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = data_dir or config.DATA_DIR
    dest = pd.read_csv(data_dir / "tourism_with_id.csv")
    ratings = pd.read_csv(data_dir / "tourism_rating.csv")
    return dest, ratings


def detect_geo_outliers(df: pd.DataFrame, threshold_km: float = GEO_OUTLIER_KM) -> pd.Series:
    """True untuk destinasi yang jaraknya > threshold dari median koordinat kotanya."""
    med = df.groupby("City")[["Lat", "Long"]].transform("median")
    dist = haversine_km(df["Lat"].values, df["Long"].values, med["Lat"].values, med["Long"].values)
    return pd.Series(dist > threshold_km, index=df.index)


def impute_time_minutes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Imputasi median per kategori, fallback median global (kategori yang kosong semua)."""
    df = df.copy()
    global_median = float(df["Time_Minutes"].median())
    cat_median = df.groupby("Category")["Time_Minutes"].median()
    used = {}
    for cat in df["Category"].unique():
        m = cat_median.get(cat)
        fill = global_median if pd.isna(m) else float(m)
        used[cat] = {"median_dipakai": fill, "fallback_global": bool(pd.isna(m))}
        mask = (df["Category"] == cat) & df["Time_Minutes"].isna()
        used[cat]["jumlah_diisi"] = int(mask.sum())
        df.loc[mask, "Time_Minutes"] = fill
    return df, {"median_global": global_median, "per_kategori": used}


def _impute_from_kaggle(df: pd.DataFrame, kaggle: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Atribut yang tidak dimiliki OSM diisi median Kaggle per kategori (fallback median global)."""
    df = df.copy()
    df["Data_Lengkap"] = df["Source"] != "osm"
    filled = {}
    for col in ["Price", "Rating", "Time_Minutes", "Rating_Count"]:
        med_cat = kaggle.groupby("Category")[col].median()
        med_all = float(kaggle[col].median())
        mask = df[col].isna()
        filled[col] = int(mask.sum())
        df.loc[mask, col] = df.loc[mask, "Category"].map(med_cat).fillna(med_all)
    report["imputasi_atribut_osm"] = filled
    return df


def prepare(data_dir=None, region: str | None = None, osm_dir=None) -> PrepResult:
    region = region or config.REGION
    osm_dir = osm_dir or config.OSM_DIR
    dest, ratings = load_raw(data_dir)
    report: dict = {"baris_awal": len(dest), "rating_awal": len(ratings)}

    # 1. Drop kolom sampah
    junk = [c for c in dest.columns if c.startswith("Unnamed")]
    dest = dest.drop(columns=junk + ["Coordinate"], errors="ignore")
    report["kolom_dibuang"] = junk + ["Coordinate"]

    # 2. Missing value sebelum imputasi
    report["missing_time_minutes"] = int(dest["Time_Minutes"].isna().sum())

    # 3. Outlier koordinat
    out_mask = detect_geo_outliers(dest)
    dropped = dest.loc[out_mask, ["Place_Id", "Place_Name", "City", "Lat", "Long"]].copy()
    dest = dest.loc[~out_mask].reset_index(drop=True)
    report["outlier_koordinat"] = dropped.to_dict("records")

    # 4. Imputasi Time_Minutes
    dest, imp = impute_time_minutes(dest)
    report["imputasi_time_minutes"] = imp

    # 5. Rating: buang duplikat user-place (ambil rata-rata), lalu agregasi per destinasi
    dup = int(ratings.duplicated(["User_Id", "Place_Id"]).sum())
    ratings_clean = ratings.groupby(["User_Id", "Place_Id"], as_index=False)["Place_Ratings"].mean()
    report["duplikat_user_place"] = dup
    agg = ratings_clean.groupby("Place_Id").agg(
        Rating_Count=("Place_Ratings", "size"), User_Rating_Mean=("Place_Ratings", "mean")
    )
    dest = dest.merge(agg, left_on="Place_Id", right_index=True, how="left")
    dest["Rating_Count"] = dest["Rating_Count"].fillna(0).astype(int)

    hotels = transit = pd.DataFrame()
    if region == "jabodetabek":
        from . import accessibility, osm

        kaggle_all = dest
        kaggle_jkt = dest[dest["City"] == "Jakarta"].copy()
        osm_dest, osm_rep = osm.load_osm_destinations(osm_dir)
        report.update(osm_rep)
        merged, merge_rep = osm.merge_with_kaggle(kaggle_jkt, osm_dest)
        report.update(merge_rep)
        merged = _impute_from_kaggle(merged, kaggle_all, report)
        out2 = detect_geo_outliers(merged)
        if out2.any():
            dropped = pd.concat([dropped, merged.loc[out2, ["Place_Id", "Place_Name", "City", "Lat", "Long"]]])
        dest = merged.loc[~out2].reset_index(drop=True)
        hotels = osm.load_points(osm_dir / "osm_hotels.csv")
        transit = osm.load_points(osm_dir / "osm_transit.csv")
        dest = accessibility.add_features(dest, transit, hotels)
        report["jumlah_hotel"] = int(len(hotels))
        report["jumlah_titik_transit"] = int(len(transit))
        report["per_sumber"] = dest["Source"].value_counts().to_dict()
    else:
        dest["Source"] = "kaggle"
        dest["Data_Lengkap"] = True
        # destinasi tetap 100% Kaggle, OSM hanya dipakai untuk fitur hotel + transit (C8, C9)
        if config.access_ready(region):
            from . import accessibility, osm

            adir = config.access_dir(region)
            hotels = osm.load_points(adir / "osm_hotels.csv")
            transit = osm.load_points(adir / "osm_transit.csv")
            dest = accessibility.add_features(dest, transit, hotels)
            report["jumlah_hotel"] = int(len(hotels))
            report["jumlah_titik_transit"] = int(len(transit))
            report["aksesibilitas_per_kota"] = (
                dest.groupby("City").agg(transit_km_median=("Dist_Transit_Km", "median"),
                                         hotel_1km_median=("Hotels_1km", "median")).round(2).to_dict("index"))

    report["region"] = region
    report["baris_akhir"] = len(dest)
    report["per_kota"] = dest["City"].value_counts().to_dict()
    report["per_kategori"] = dest["Category"].value_counts().to_dict()
    report["statistik"] = (
        dest[["Price", "Rating", "Time_Minutes", "Rating_Count"]].describe().round(3).to_dict()
    )
    return PrepResult(destinations=dest, ratings=ratings_clean, report=report, dropped=dropped,
                      hotels=hotels, transit=transit, region=region)


if __name__ == "__main__":
    r = prepare()
    import json

    print(json.dumps(r.report, indent=2, default=str, ensure_ascii=False))
