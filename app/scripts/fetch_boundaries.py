"""Ambil batas administrasi kab/kota (admin_level 5) di sekitar Jabodetabek dari OSM.

Dipakai untuk memberi label wilayah yang akurat (point-in-polygon) dan membuang titik yang ternyata di luar
Jabodetabek (misalnya titik Cianjur/Karawang yang ikut terambil lewat bbox cadangan).

Jalankan dari folder app/:  python -m scripts.fetch_boundaries
Hasil: ../dataset osm/osm_boundaries.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.fetch_osm import overpass

BBOX = (-6.90, 106.30, -5.00, 107.40)  # S, W, N, E (termasuk Kepulauan Seribu)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "dataset osm" / "osm_boundaries.json"))
    args = ap.parse_args()
    s, w, n, e = BBOX
    # bbox sebagai filter (bukan global [bbox]) supaya geometri polygon tidak terpotong di tepi bbox
    q = ('[out:json][timeout:600][maxsize:536870912];'
         f'rel["boundary"="administrative"]["admin_level"="5"]({s},{w},{n},{e});out geom;')
    print("Mengambil batas kab/kota (bisa 1-5 menit) ...", flush=True)
    rels = overpass(q)
    out = []
    for r in rels:
        name = r.get("tags", {}).get("name")
        segs = [[[p["lat"], p["lon"]] for p in m["geometry"]]
                for m in r.get("members", []) if m.get("type") == "way" and m.get("geometry")
                and m.get("role") in ("outer", "inner", "")]
        if name and segs:
            out.append({"name": name, "osm_id": r["id"], "ways": segs})
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"==> {args.out}: {len(out)} wilayah")
    for b in sorted(out, key=lambda b: b["name"]):
        print(f"    {b['name']}")


if __name__ == "__main__":
    main()
