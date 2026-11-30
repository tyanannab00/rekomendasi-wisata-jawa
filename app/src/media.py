"""Media destinasi: foto dari Wikipedia/Wikimedia (lisensi terbuka, via API resmi, tanpa key),
link video YouTube (link pencarian, bukan scraping). Hasil di-cache ke outputs/media_cache.json.

YouTube Data API bisa ditambahkan nanti (YOUTUBE_API_KEY) untuk embed video langsung.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import urllib.request

from . import config

CACHE_FILE = config.OUTPUT_DIR / "media_cache.json"
UA = "TA-UPH-RekomendasiWisata/0.1 (penelitian akademik; tyanbayu00@gmail.com)"
_lock = threading.Lock()
_cache: dict | None = None
_offline_until = 0.0  # circuit breaker: kalau jaringan gagal, jangan coba lagi selama 60 detik

GENERIC = {"taman", "museum", "pantai", "wisata", "kota", "pasar", "gereja", "masjid", "the", "dan", "di", "of",
           "kampung", "air", "bukit", "curug", "gunung", "jakarta", "bandung", "semarang", "yogyakarta", "surabaya",
           # kata umum tambahan: supaya artikel umum (mis. "Kebun binatang") tidak dianggap cocok
           "kebun", "binatang", "danau", "hutan", "raya", "alun", "tugu", "monumen", "candi", "goa", "gua", "situ",
           "telaga", "waduk", "pura", "vihara", "klenteng", "istana", "benteng", "galeri", "kawasan", "desa",
           "park", "beach", "zoo", "mall", "plaza", "square", "indonesia", "nasional", "jawa", "barat", "tengah",
           "timur", "jogja", "kebon", "lapangan", "pulau", "agung", "jami", "city", "forest", "path", "garden",
           "museum", "jpg", "jpeg", "img", "dsc", "photo", "foto", "view", "from"}
CACHE_VERSION = 4  # v4: nama dengan 1 kata khas wajib cocok nama lengkap (v3: "Pasar Baru" dapat foto kereta)


def _load() -> dict:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            _cache = {}
    return _cache


def _save() -> None:
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(_cache, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in GENERIC and len(t) > 2}


def _title_matches(place: str, title: str) -> bool:
    """Cegah foto salah: judul artikel harus berbagi kata khas dengan nama destinasi."""
    a, b = _tokens(place), _tokens(title)
    if not a:
        return place.lower() in title.lower()
    hit = a & b
    if len(a) == 1:
        # cuma 1 kata khas (mis. "Pasar Baru" -> "baru"): terlalu lemah, judul harus memuat nama lengkap
        norm = lambda x: " ".join(re.findall(r"[a-z0-9]+", x.lower()))
        return bool(hit) and (norm(place) in norm(title) or norm(title) in norm(place))
    return len(hit) / len(a) >= 0.5 or len(hit) >= 2  # mis. "Babakan Siliwangi" cukup kuat walau nama panjang


def _wiki_lookup(place: str, city: str, lang: str, timeout: float) -> dict | None:
    params = {
        "action": "query", "format": "json", "generator": "search", "gsrsearch": f"{place} {city}",
        "gsrlimit": "5", "prop": "pageimages|info", "piprop": "thumbnail", "pithumbsize": "640", "inprop": "url",
    }
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    for p in pages:
        thumb = (p.get("thumbnail") or {}).get("source")
        if thumb and _title_matches(place, p.get("title", "")):
            return {"image": thumb, "source_url": p.get("fullurl"), "source_title": p.get("title"),
                    "source": f"Wikipedia ({lang})"}
    return None


def youtube_video(place_id: int, place: str, city: str, timeout: float = 5.0) -> str | None:
    """ID video YouTube teratas via YouTube Data API v3 (search.list, 100 unit kuota). Hasil di-cache."""
    if not config.YOUTUBE_API_KEY:
        return None
    key = f"yt:{int(place_id)}"
    cache = _load()
    if key in cache:
        return cache[key]
    params = {"part": "snippet", "type": "video", "maxResults": "1", "q": f"{place} {city} wisata",
              "regionCode": "ID", "relevanceLanguage": "id", "safeSearch": "strict", "videoEmbeddable": "true",
              "key": config.YOUTUBE_API_KEY}
    url = "https://www.googleapis.com/youtube/v3/search?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
            items = json.loads(r.read().decode("utf-8")).get("items", [])
    except Exception:
        return None  # kuota habis / offline: jangan di-cache
    vid = items[0]["id"]["videoId"] if items else None
    with _lock:
        cache[key] = vid
        _save()
    return vid


def youtube_search_url(place: str, city: str) -> str:
    return "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(f"{place} {city} wisata")


def maps_url(lat: float, lon: float, place: str) -> str:
    return "https://www.google.com/maps/search/?api=1&query=" + urllib.parse.quote_plus(f"{place} {lat},{lon}")


def route_url(points: list[tuple[float, float]]) -> str:
    """Seluruh itinerary di Google Maps. Origin sengaja dikosongkan supaya Google Maps memakai lokasi
    pengguna saat ini, dan estimasi waktu mengikuti kondisi lalu lintas nyata."""
    dest = points[-1]
    params = {"api": "1", "destination": f"{dest[0]},{dest[1]}", "travelmode": "driving"}
    if len(points) > 1:
        params["waypoints"] = "|".join(f"{a},{b}" for a, b in points[:-1])
    return "https://www.google.com/maps/dir/?" + urllib.parse.urlencode(params)


def _km(lat1, lon1, lat2, lon2) -> float:
    import math
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(math.sqrt(a))


def _commons_nearby(place: str, lat: float, lon: float, timeout: float) -> dict | None:
    """Foto Wikimedia Commons yang diambil di sekitar koordinat destinasi (geotag).
    Hanya dipakai kalau judul file memuat kata khas nama destinasi (radius 1 km)."""
    params = {"action": "query", "format": "json", "generator": "geosearch", "ggscoord": f"{lat}|{lon}",
              "ggsradius": "1000", "ggsnamespace": "6", "ggslimit": "30", "prop": "imageinfo|coordinates",
              "iiprop": "url", "iiurlwidth": "640"}
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
        pages = (json.loads(r.read().decode("utf-8")).get("query") or {}).get("pages", {}).values()
    cands = []
    for p in pages:
        title = p.get("title", "")
        info = (p.get("imageinfo") or [{}])[0]
        if not re.search(r"\.(jpe?g)$", title, re.I) or not info.get("thumburl"):
            continue
        c = (p.get("coordinates") or [{}])[0]
        cands.append((_km(lat, lon, c.get("lat", lat), c.get("lon", lon)), title, info))
    # Wajib cocok nama: foto geotag di sekitar lokasi tanpa kecocokan nama bisa berupa apa saja (mobil, kucing, dst.)
    named = [x for x in cands if _title_matches(place, x[1].replace("File:", "").rsplit(".", 1)[0])
             and _tokens(place)]
    pick = min(named, key=lambda x: x[0], default=None)
    if not pick:
        return None
    _, title, info = pick
    return {"image": info["thumburl"], "source_url": info.get("descriptionurl"),
            "source_title": title.replace("File:", ""), "source": "Wikimedia Commons (foto di sekitar lokasi)"}


def _youtube_thumb(place_id: int) -> dict | None:
    """Thumbnail video YouTube yang ID-nya sudah ada di cache (tidak memakai kuota API)."""
    vid = _load().get(f"yt:{int(place_id)}")
    if not vid:
        return None
    return {"image": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg", "source_url": f"https://www.youtube.com/watch?v={vid}",
            "source_title": "cuplikan video", "source": "YouTube"}


def _cached_ok(place: str, v) -> bool:
    """Entri versi terbaru dipakai langsung. Entri lama dipakai hanya kalau foto Wikipedia-nya lolos pencocokan
    judul versi terbaru. Foto Commons versi lama selalu diambil ulang."""
    if not isinstance(v, dict):
        return False
    if v.get("v") == CACHE_VERSION:
        return True
    if str(v.get("source", "")).startswith("Wikimedia Commons"):
        return False  # foto Commons versi lama bisa foto acak, ambil ulang
    if v.get("v") == 3:  # foto Wikipedia v3: dicek ulang dengan aturan v4
        return bool(v.get("image")) and _title_matches(place, v.get("source_title", ""))
    return bool(v.get("image")) and str(v.get("source", "")).startswith("Wikipedia") and \
        _title_matches(place, v.get("source_title", ""))


def get_media(place_id: int, place: str, city: str, lat: float | None = None, lon: float | None = None,
              timeout: float = 4.0, online: bool = True) -> dict:
    """Sumber foto berurutan: artikel Wikipedia (id, en) -> Wikimedia Commons di sekitar koordinat ->
    thumbnail video YouTube yang sudah ter-cache -> placeholder kategori di UI."""
    key = str(int(place_id))
    cache = _load()
    if key in cache and _cached_ok(place, cache[key]):
        hit = cache[key]
        return hit if hit.get("image") else (_youtube_thumb(place_id) or hit)
    global _offline_until
    result = {"image": None}
    if not online or time.time() < _offline_until:
        return _youtube_thumb(place_id) or result
    try:
        for lang in ("id", "en"):
            hit = _wiki_lookup(place, city, lang, timeout)
            if hit:
                result = hit
                break
        if not result.get("image") and lat is not None and lon is not None:
            result = _commons_nearby(place, float(lat), float(lon), timeout) or result
    except Exception:
        _offline_until = time.time() + 60
        return _youtube_thumb(place_id) or result  # offline / timeout: jangan di-cache supaya dicoba lagi
    result["v"] = CACHE_VERSION
    with _lock:
        cache[key] = result
        _save()
    return result if result.get("image") else (_youtube_thumb(place_id) or result)
