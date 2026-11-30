"""Pre-fetch foto untuk semua destinasi ke outputs/media_cache.json (jalankan sekali sebelum demo/UAT).
Sumber: artikel Wikipedia, lalu foto Wikimedia Commons di sekitar koordinat destinasi.

Jalankan dari folder app/:  python -m scripts.fetch_media
"""
from concurrent.futures import ThreadPoolExecutor

from src import media
from src.data_prep import prepare


def main() -> None:
    d = prepare().destinations
    rows = [(int(r.Place_Id), r.Place_Name, r.City, float(r.Lat), float(r.Long)) for r in d.itertuples()]
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(lambda r: media.get_media(*r, timeout=8), rows))
    found = sum(1 for m in res if m.get("image"))
    src = {}
    for m in res:
        if m.get("image"):
            k = str(m.get("source", "")).split(" (")[0]
            src[k] = src.get(k, 0) + 1
    print(f"{found}/{len(rows)} destinasi punya foto {src}. Cache: {media.CACHE_FILE}")


if __name__ == "__main__":
    main()
