"""Ekstraksi data OpenStreetMap (ODbL) untuk wilayah Jabodetabek via Overpass API.

Menghasilkan 3 file di folder `dataset osm/` (satu level di atas app/):
- osm_destinations.csv : destinasi wisata (museum, taman, pantai, situs bersejarah, mall, tempat ibadah, dll)
- osm_hotels.csv       : akomodasi (hotel, guest house, hostel, motel)
- osm_transit.csv      : stasiun KRL/MRT/LRT, halte BRT TransJakarta (public_transport=station), terminal bus

Jalankan dari folder app/ (butuh internet, sekitar 5-15 menit):
    python -m scripts.fetch_osm
    python -m scripts.fetch_osm --only "Kota Depok"     # uji satu wilayah dulu

Mode 5 kota (destinasi tetap Kaggle, OSM cuma hotel + transit), output ke `dataset osm/lima_kota/`:
    python -m scripts.fetch_osm --region lima_kota
    python -m scripts.fetch_osm --region lima_kota --only Bandung --only-kind hotels
Area query = bounding box titik destinasi Kaggle tiap kota + 5 km (bukan batas administrasi,
karena destinasi Kaggle "Yogyakarta" tersebar sampai Bantul/Gunungkidul).

Data (c) OpenStreetMap contributors, lisensi ODbL. Wajib dicantumkan di laporan.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
UA = "TA-UPH-RekomendasiWisata/0.2 (penelitian akademik)"

# wilayah -> (admin_level, regex nama area di OSM, bbox cadangan S,W,N,E)
# Urutan penting: kota kecil dulu, kabupaten belakangan. Kalau area tidak ketemu dan bbox dipakai,
# titik yang sudah diambil wilayah sebelumnya tidak diambil ulang (label wilayah tetap yang pertama).
AREAS = {
    "DKI Jakarta": ("4", "Jakarta", (-6.38, 106.68, -6.08, 106.98)),
    "Kota Bogor": ("5", "^(Kota )?Bogor$", (-6.68, 106.72, -6.51, 106.85)),
    "Kota Depok": ("5", "^(Kota )?Depok$", (-6.46, 106.71, -6.33, 106.92)),
    "Kota Tangerang Selatan": ("5", "^(Kota )?Tangerang Selatan$", (-6.37, 106.63, -6.21, 106.77)),
    "Kota Tangerang": ("5", "^(Kota )?Tangerang$", (-6.25, 106.56, -6.12, 106.73)),
    "Kota Bekasi": ("5", "^(Kota )?Bekasi$", (-6.38, 106.90, -6.17, 107.03)),
    "Kabupaten Bogor": ("5", "^(Kabupaten|Kab\\.?) Bogor$", (-6.80, 106.40, -6.25, 107.20)),
    "Kabupaten Tangerang": ("5", "^Kabupaten Tangerang$", (-6.40, 106.35, -5.95, 106.72)),
    "Kabupaten Bekasi": ("5", "^(Kabupaten|Kab\\.?) Bekasi$", (-6.50, 106.95, -5.90, 107.30)),
}

QUERIES = {
    "destinations": """
      nwr["tourism"~"^(attraction|museum|viewpoint|theme_park|zoo|gallery|aquarium)$"]["name"](area.a);
      nwr["leisure"~"^(park|water_park|nature_reserve|garden)$"]["name"](area.a);
      nwr["historic"]["name"](area.a);
      nwr["natural"~"^(beach|peak)$"]["name"](area.a);
      nwr["waterway"="waterfall"]["name"](area.a);
      nwr["amenity"="place_of_worship"]["name"]["tourism"](area.a);
      nwr["amenity"="place_of_worship"]["name"]["wikidata"](area.a);
      nwr["shop"="mall"]["name"](area.a);
    """,
    "hotels": """
      nwr["tourism"~"^(hotel|guest_house|hostel|motel)$"]["name"](area.a);
    """,
    "transit": """
      nwr["railway"~"^(station|halt)$"]["name"](area.a);
      nwr["public_transport"="station"]["name"](area.a);
      nwr["amenity"="bus_station"]["name"](area.a);
    """,
}


LIMA_KOTA_MARGIN_KM = 5.0


def lima_kota_areas(margin_km: float = LIMA_KOTA_MARGIN_KM) -> dict:
    """Bbox per kota dari titik destinasi Kaggle (setelah buang outlier koordinat) + margin."""
    from src.data_prep import detect_geo_outliers, load_raw

    dest, _ = load_raw()
    dest = dest.loc[~detect_geo_outliers(dest)]
    areas = {}
    for city, g in dest.groupby("City"):
        dlat = margin_km / 111.0
        dlon = margin_km / (111.0 * max(0.2, abs(float(np.cos(np.radians(g["Lat"].mean()))))))
        bbox = (round(float(g["Lat"].min() - dlat), 4), round(float(g["Long"].min() - dlon), 4),
                round(float(g["Lat"].max() + dlat), 4), round(float(g["Long"].max() + dlon), 4))
        areas[city] = ("", "", bbox)
    return areas


AREA_FILTER = '["boundary"="administrative"]["admin_level"="{level}"]["name"~"{name_re}"]'


def build_query(level: str, name_re: str, body: str) -> str:
    return (f'[out:json][timeout:240];\n'
            f'area{AREA_FILTER.format(level=level, name_re=name_re)}->.a;\n'
            f'(\n{body}\n);\nout center tags;')


def build_bbox_query(bbox: tuple, body: str) -> str:
    s_, w, n, e = bbox
    return f'[out:json][timeout:240][bbox:{s_},{w},{n},{e}];\n(\n{body.replace("(area.a)", "")}\n);\nout center tags;'


class OverpassRemark(RuntimeError):
    """Overpass menjawab HTTP 200 tapi isinya error (timeout/out of memory), elements kosong."""


RETRIES = 5


def overpass(query: str, retries: int | None = None) -> list[dict]:
    retries = retries or RETRIES
    data = urllib.parse.urlencode({"data": query}).encode()
    last = None
    for attempt in range(retries):
        for ep in ENDPOINTS:
            try:
                req = urllib.request.Request(ep, data=data, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=300) as r:
                    payload = json.loads(r.read().decode("utf-8"))
                remark = payload.get("remark", "")
                if "error" in remark.lower() or "timed out" in remark.lower():
                    raise OverpassRemark(remark)
                return payload.get("elements", [])
            except Exception as e:  # 429 / 504 / timeout / remark -> coba endpoint lain
                last = e
                print(f"    gagal di {ep}: {str(e)[:160]}", file=sys.stderr)
                time.sleep(5)
        wait = 30 * (attempt + 1)
        print(f"    semua endpoint sibuk, tunggu {wait} detik (percobaan {attempt + 1}/{retries})", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError(f"Overpass gagal setelah {retries} percobaan: {last}")


def area_exists(level: str, name_re: str) -> bool:
    q = f'[out:json][timeout:60];area{AREA_FILTER.format(level=level, name_re=name_re)};out ids;'
    try:
        return len(overpass(q)) > 0
    except RuntimeError:
        return False


def fetch(level: str, name_re: str, bbox: tuple, body: str, use_area: bool, cache_dir: Path | None = None,
          tag: str = "") -> list[dict]:
    """Query dipecah per baris (statement) supaya tidak timeout/kehabisan memori di server publik.
    Tiap statement yang sukses disimpan ke cache_dir, jadi kalau script mati, rerun melanjutkan."""
    els = []
    for i, stmt in enumerate([ln.strip() for ln in body.strip().splitlines() if ln.strip()]):
        cache = cache_dir / f"{tag}_{i}.json" if cache_dir else None
        if cache and cache.exists():
            els += json.loads(cache.read_text(encoding="utf-8"))
            continue
        q = build_query(level, name_re, stmt) if use_area else build_bbox_query(bbox, stmt)
        part = overpass(q)
        if cache:
            cache.write_text(json.dumps(part), encoding="utf-8")
        els += part
        time.sleep(2)
    return els


def to_rows(elements: list[dict], wilayah: str) -> list[dict]:
    rows = []
    for el in elements:
        tags = el.get("tags", {})
        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None or not tags.get("name"):
            continue
        rows.append({"osm_id": f"{el['type'][0]}{el['id']}", "name": tags["name"], "lat": lat, "lon": lon,
                     "kabkota": wilayah, "tags": json.dumps(tags, ensure_ascii=False)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="ambil satu wilayah saja, contoh: 'Kota Depok'")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "dataset osm"))
    ap.add_argument("--only-kind", choices=list(QUERIES), help="ambil satu jenis saja (destinations/hotels/transit)")
    ap.add_argument("--retries", type=int, default=5, help="jumlah putaran retry per query (default 5)")
    ap.add_argument("--region", choices=["jabodetabek", "lima_kota"], default="jabodetabek",
                    help="lima_kota = hotel + transit di sekitar destinasi Kaggle 5 kota")
    args = ap.parse_args()
    global RETRIES
    RETRIES = args.retries
    out = Path(args.out)
    if args.region == "lima_kota":
        out = out / "lima_kota"
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / ".cache"
    cache_dir.mkdir(exist_ok=True)
    base = lima_kota_areas() if args.region == "lima_kota" else AREAS
    areas = {k: v for k, v in base.items() if not args.only or k == args.only}
    if not areas:
        sys.exit(f"Wilayah '{args.only}' tidak dikenal. Pilihan: {', '.join(base)}")

    use_area = {}
    if args.region == "lima_kota":
        for wilayah, (_, _, bbox) in areas.items():
            use_area[wilayah] = False
            print(f"    {wilayah}: bbox {bbox}")
    else:
        print("Cek nama area di OSM ...", flush=True)
        area_file = cache_dir / "areas.json"
        known = json.loads(area_file.read_text()) if area_file.exists() else {}
        for wilayah, (level, name_re, _) in areas.items():
            if wilayah not in known:
                known[wilayah] = area_exists(level, name_re)
                area_file.write_text(json.dumps(known, indent=1))
            use_area[wilayah] = known[wilayah]
            print(f"    {wilayah}: {'area OK' if use_area[wilayah] else 'area TIDAK ketemu, pakai bbox cadangan'}")

    if args.region == "lima_kota" and not args.only_kind:
        kinds = {k: v for k, v in QUERIES.items() if k != "destinations"}  # destinasi tetap Kaggle
    else:
        kinds = {k: v for k, v in QUERIES.items() if not args.only_kind or k == args.only_kind}
    for kind, body in kinds.items():
        rows, seen = [], set()
        for wilayah, (level, name_re, bbox) in areas.items():
            print(f"[{kind}] {wilayah} ...", flush=True)
            tag = f"{kind}_{wilayah.replace(' ', '_')}_{'area' if use_area[wilayah] else 'bbox'}"
            els = fetch(level, name_re, bbox, body, use_area[wilayah], cache_dir, tag)
            new = []
            for r in to_rows(els, wilayah):
                if r["osm_id"] not in seen:
                    seen.add(r["osm_id"])
                    new.append(r)
            rows += new
            print(f"    {len(new)} titik", flush=True)
            if not new:
                print(f"    PERINGATAN: 0 titik untuk {wilayah}, cek koneksi/endpoint", file=sys.stderr)
            time.sleep(3)  # sopan ke server publik
        path = out / f"osm_{kind}.csv"
        if args.only and path.exists():  # pertahankan wilayah lain yang sudah pernah diambil
            with path.open(encoding="utf-8") as f:
                old = [r for r in csv.DictReader(f) if r["kabkota"] not in areas and r["osm_id"] not in seen]
            rows = old + rows
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["osm_id", "name", "lat", "lon", "kabkota", "tags"])
            w.writeheader()
            w.writerows(rows)
        print(f"==> {path} ({len(rows)} baris)")
        if not rows:
            print("    GAGAL: file kosong. Jangan lanjut ke run_experiment sebelum ini terisi.", file=sys.stderr)
    (out / "SUMBER.txt").write_text(
        f"Diunduh {time.strftime('%Y-%m-%d %H:%M')} dari Overpass API.\n"
        "Data (c) OpenStreetMap contributors, lisensi ODbL 1.0 (https://www.openstreetmap.org/copyright).\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
