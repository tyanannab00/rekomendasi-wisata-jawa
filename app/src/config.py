"""Konfigurasi global aplikasi. Semua nilai bisa di-override lewat file .env."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # dotenv opsional
    load_dotenv = None

APP_DIR = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(APP_DIR / ".env")


def _default_data_dir() -> Path:
    # Default: folder "dataset primer" di root Paper Tugas Akhir (satu level di atas app/)
    candidate = APP_DIR.parent / "dataset primer"
    if candidate.exists():
        return candidate
    return APP_DIR / "data"


DATA_DIR = Path(os.getenv("DATA_DIR", str(_default_data_dir())))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(APP_DIR / "outputs")))

# Database (kosongkan DATABASE_URL untuk mode tanpa DB)
DATABASE_URL = os.getenv("DATABASE_URL", "")

# LLM (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# YouTube Data API v3 (opsional, untuk embed video). 1 pencarian = 100 unit dari kuota 10.000/hari.
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

# DBSCAN
EARTH_RADIUS_KM = 6371.0
DIMENSIONS = 2  # latitude, longitude
MIN_PTS = max(2 * DIMENSIONS, 4)  # Persamaan 2.1: MinPts = max(2d, 4)

# Data OSM (hasil scripts/fetch_osm.py)
OSM_DIR = Path(os.getenv("OSM_DIR", str(APP_DIR.parent / "dataset osm")))

# Hotel + transit OSM untuk 5 kota (hasil: python -m scripts.fetch_osm --region lima_kota)
ACCESS_DIR_LIMA = Path(os.getenv("ACCESS_DIR_LIMA", str(OSM_DIR / "lima_kota")))

# Wilayah penelitian:
#   "lima_kota"   = Kaggle 5 kota sesuai judul (default). Diperkaya hotel + transit OSM kalau ada.
#   "jabodetabek" = eksperimen pembanding: Kaggle Jakarta + destinasi OSM Jabodetabek
#   "auto"        = sama dengan lima_kota (dulu: jabodetabek kalau data OSM ada)
_region = os.getenv("REGION", "lima_kota").lower()
def _has_rows(f: Path) -> bool:
    try:
        with f.open(encoding="utf-8") as fh:
            return sum(1 for _ in zip(range(2), fh)) >= 2
    except OSError:
        return False


def _osm_ready(d: Path) -> bool:
    """Data OSM destinasi siap kalau osm_destinations.csv ada dan berisi minimal 1 baris data."""
    return _has_rows(d / "osm_destinations.csv")


if _region == "auto":
    _region = "lima_kota"
REGION = _region


def access_dir(region: str | None = None) -> Path:
    return OSM_DIR if (region or REGION) == "jabodetabek" else ACCESS_DIR_LIMA


def access_ready(region: str | None = None) -> bool:
    """Data aksesibilitas (hotel + transit OSM) tersedia untuk wilayah ini?"""
    d = access_dir(region)
    return all(_has_rows(d / f) for f in ("osm_hotels.csv", "osm_transit.csv"))

REGION_CITIES = {
    "lima_kota": ["Jakarta", "Bandung", "Semarang", "Yogyakarta", "Surabaya"],
    "jabodetabek": ["Jakarta", "Bogor", "Depok", "Tangerang", "Bekasi"],
}
CITIES = REGION_CITIES[REGION]
REGION_LABEL = {"lima_kota": "5 kota besar Pulau Jawa", "jabodetabek": "Jabodetabek"}[REGION]

# Metode clustering untuk aplikasi: grid (DBSCAN, eps grid search), knee (DBSCAN, Pers. 2.2), hdbscan
CLUSTER_METHOD = os.getenv("CLUSTER_METHOD", "grid").lower()

# Fitur aksesibilitas
HOTEL_RADIUS_KM = 1.0
CATEGORIES = [
    "Taman Hiburan",
    "Budaya",
    "Cagar Alam",
    "Bahari",
    "Tempat Ibadah",
    "Pusat Perbelanjaan",
]
