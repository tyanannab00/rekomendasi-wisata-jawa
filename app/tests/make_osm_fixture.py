"""Membuat data OSM SINTETIS untuk keperluan test saja (bukan data penelitian).
Jalankan: python tests/make_osm_fixture.py
"""
import csv, json, random
from pathlib import Path

import pandas as pd

random.seed(42)
OUT = Path(__file__).parent / "fixtures" / "osm"
OUT.mkdir(parents=True, exist_ok=True)
CENTERS = {"DKI Jakarta": (-6.20, 106.83), "Kota Bogor": (-6.595, 106.80), "Kabupaten Bogor": (-6.55, 106.75),
           "Kota Depok": (-6.40, 106.82), "Kota Tangerang": (-6.18, 106.63), "Kota Tangerang Selatan": (-6.29, 106.71),
           "Kota Bekasi": (-6.24, 106.99), "Kabupaten Bekasi": (-6.30, 107.10)}
KINDS = [({"tourism": "museum"}, "Museum"), ({"leisure": "park"}, "Taman"), ({"historic": "monument"}, "Monumen"),
         ({"shop": "mall"}, "Mall"), ({"tourism": "attraction"}, "Wisata"), ({"natural": "peak"}, "Gunung"),
         ({"waterway": "waterfall"}, "Curug"), ({"amenity": "place_of_worship", "tourism": "yes"}, "Masjid"),
         ({"leisure": "park"}, "RPTRA")]

def jitter(c, s):
    return round(c[0] + random.gauss(0, s), 6), round(c[1] + random.gauss(0, s), 6)

def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["osm_id", "name", "lat", "lon", "kabkota", "tags"]); w.writeheader(); w.writerows(rows)

dest, hotels, transit, i = [], [], [], 0
for kab, c in CENTERS.items():
    for k in range(40):
        tags, prefix = random.choice(KINDS)
        lat, lon = jitter(c, 0.03 if k % 3 else 0.008)  # campuran rapat dan menyebar
        nm = f"{prefix} Sintetis {kab.split()[-1]} {k}"
        t = dict(tags, name=nm); t.update({"fee": "no"} if k % 4 == 0 else {})
        dest.append({"osm_id": f"n{i}", "name": nm, "lat": lat, "lon": lon, "kabkota": kab, "tags": json.dumps(t)}); i += 1
    for k in range(10):
        lat, lon = jitter(c, 0.03)
        hotels.append({"osm_id": f"h{i}", "name": f"Hotel Sintetis {kab} {k}", "lat": lat, "lon": lon, "kabkota": kab,
                       "tags": json.dumps({"tourism": "hotel", "stars": str(1 + k % 5)})}); i += 1
    for k in range(5):
        lat, lon = jitter(c, 0.03)
        transit.append({"osm_id": f"t{i}", "name": f"Stasiun Sintetis {kab} {k}", "lat": lat, "lon": lon, "kabkota": kab,
                        "tags": json.dumps({"railway": "station"})}); i += 1
# duplikat sengaja dari Kaggle Jakarta untuk menguji pencocokan
k = pd.read_csv(Path(__file__).resolve().parents[2] / "dataset primer" / "tourism_with_id.csv")
for _, r in k[k.City == "Jakarta"].head(5).iterrows():
    dest.append({"osm_id": f"n{i}", "name": r.Place_Name, "lat": r.Lat + 0.0005, "lon": r.Long, "kabkota": "DKI Jakarta",
                 "tags": json.dumps({"tourism": "attraction", "name": r.Place_Name})}); i += 1
write("osm_destinations.csv", dest); write("osm_hotels.csv", hotels); write("osm_transit.csv", transit)
print(len(dest), len(hotels), len(transit))
