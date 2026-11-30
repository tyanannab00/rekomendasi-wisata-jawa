"""Intent extraction: menerjemahkan prompt bebas user jadi parameter terstruktur.

Dua jalur:
- keyword parser (deterministik, selalu tersedia)
- Groq LLM (kalau GROQ_API_KEY ada). Output LLM divalidasi ke daftar kota & kategori resmi,
  jadi LLM TIDAK menentukan bobot AHP maupun data destinasi.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import config
from . import interests
from .geo import haversine_km
from .llm import resolve_model

# Gazetteer: nama tempat -> koordinat (dipakai untuk memetakan & mengalihkan kota)
PLACES = {
    "jakarta": (-6.1754, 106.8272), "bandung": (-6.9175, 107.6191), "semarang": (-6.9667, 110.4167),
    "yogyakarta": (-7.7956, 110.3695), "surabaya": (-7.2575, 112.7521),
    "bogor": (-6.5950, 106.8166), "depok": (-6.4025, 106.7942), "tangerang": (-6.1783, 106.6319),
    "bekasi": (-6.2383, 106.9756),
    "malang": (-7.9666, 112.6326), "batu": (-7.8671, 112.5239),
    "serang": (-6.1200, 106.1503), "banten": (-6.1200, 106.1503), "anyer": (-6.0626, 105.8836),
    "cirebon": (-6.7320, 108.5523), "garut": (-7.2279, 107.9087), "tasikmalaya": (-7.3274, 108.2207),
    "sukabumi": (-6.9277, 106.9300), "pangandaran": (-7.6841, 108.6500), "karawang": (-6.3227, 107.3376),
    "purwakarta": (-6.5569, 107.4433), "cianjur": (-6.8168, 107.1425),
    "solo": (-7.5755, 110.8243), "surakarta": (-7.5755, 110.8243), "magelang": (-7.4706, 110.2178),
    "borobudur": (-7.6079, 110.2038), "dieng": (-7.2079, 109.9072), "purwokerto": (-7.4214, 109.2346),
    "pekalongan": (-6.8898, 109.6746), "tegal": (-6.8694, 109.1402), "kudus": (-6.8048, 110.8405),
    "jepara": (-6.5888, 110.6684), "karimunjawa": (-5.8519, 110.4308), "salatiga": (-7.3305, 110.5084),
    "kediri": (-7.8480, 112.0178), "madiun": (-7.6298, 111.5239), "banyuwangi": (-8.2192, 114.3691),
    "probolinggo": (-7.7543, 113.2159), "bromo": (-7.9425, 112.9530), "pasuruan": (-7.6453, 112.9075),
    "sidoarjo": (-7.4478, 112.7183), "gresik": (-7.1566, 112.6555), "mojokerto": (-7.4722, 112.4336),
    "jember": (-8.1845, 113.6681), "blitar": (-8.0955, 112.1609), "madura": (-7.0442, 113.3000),
    "bali": (-8.6500, 115.2167), "denpasar": (-8.6500, 115.2167), "ubud": (-8.5069, 115.2625),
    "lombok": (-8.5833, 116.1167), "labuan bajo": (-8.4964, 119.8877), "medan": (3.5952, 98.6722),
    "makassar": (-5.1477, 119.4327), "palembang": (-2.9761, 104.7754), "padang": (-0.9471, 100.4172),
    "bukittinggi": (-0.3056, 100.3692), "batam": (1.0456, 104.0305), "balikpapan": (-1.2379, 116.8529),
    "manado": (1.4748, 124.8421), "raja ampat": (-0.2346, 130.5079), "lampung": (-5.4500, 105.2667),
    "belitung": (-2.8700, 107.9500), "toba": (2.6845, 98.8756), "pontianak": (-0.0263, 109.3425),
}

# Alias per wilayah penelitian -> unit "kota" di dataset
REGION_ALIAS = {
    "lima_kota": {
        "jakarta": "Jakarta", "jkt": "Jakarta", "dki": "Jakarta", "ancol": "Jakarta",
        "kepulauan seribu": "Jakarta", "pulau seribu": "Jakarta",
        "bandung": "Bandung", "bdg": "Bandung", "lembang": "Bandung", "ciwidey": "Bandung",
        "semarang": "Semarang", "smg": "Semarang", "ungaran": "Semarang",
        "yogyakarta": "Yogyakarta", "jogja": "Yogyakarta", "jogjakarta": "Yogyakarta", "yogya": "Yogyakarta",
        "diy": "Yogyakarta", "sleman": "Yogyakarta", "bantul": "Yogyakarta", "gunungkidul": "Yogyakarta",
        "gunung kidul": "Yogyakarta", "kulon progo": "Yogyakarta", "kaliurang": "Yogyakarta",
        "surabaya": "Surabaya", "sby": "Surabaya", "suroboyo": "Surabaya",
    },
    "jabodetabek": {
        "jakarta": "Jakarta", "jkt": "Jakarta", "dki": "Jakarta", "ancol": "Jakarta", "kota tua": "Jakarta",
        "kepulauan seribu": "Jakarta", "pulau seribu": "Jakarta", "monas": "Jakarta",
        "bogor": "Bogor", "puncak": "Bogor", "cibinong": "Bogor", "sentul": "Bogor", "cisarua": "Bogor",
        "depok": "Depok", "margonda": "Depok",
        "tangerang": "Tangerang", "tangsel": "Tangerang", "tangerang selatan": "Tangerang",
        "bsd": "Tangerang", "serpong": "Tangerang", "alam sutera": "Tangerang", "karawaci": "Tangerang",
        "bekasi": "Bekasi", "cikarang": "Bekasi", "jababeka": "Bekasi",
    },
}

REGION_CENTER = {
    "lima_kota": {c: PLACES[c.lower()] for c in config.REGION_CITIES["lima_kota"]},
    "jabodetabek": {c: PLACES[c.lower()] for c in config.REGION_CITIES["jabodetabek"]},
}


def _tables(region: str | None = None):
    region = region or config.REGION
    alias = REGION_ALIAS[region]
    out = {k: v for k, v in PLACES.items() if k not in alias}
    return REGION_CENTER[region], alias, out


CITY_CENTER, IN_SCOPE_ALIAS, OUT_OF_SCOPE = _tables()

# Kata kunci -> kriteria AHP yang ditekankan (dipakai untuk bobot semi-dinamis)
EMPHASIS_KEYWORDS = {
    "harga": ["murah", "hemat", "irit", "budget tipis", "terjangkau", "gak mahal", "tidak mahal"],
    "akses_transportasi": ["krl", "mrt", "lrt", "transjakarta", "busway", "kereta", "commuter",
                           "transportasi umum", "transportasi publik", "angkutan umum", "dekat stasiun",
                           "tanpa mobil", "tanpa kendaraan", "naik umum"],
    "akomodasi": ["menginap", "nginep", "hotel", "penginapan", "staycation", "bermalam", "inap"],
    "jumlah_rating": ["populer", "terkenal", "hits", "viral", "ramai", "favorit"],
    "rating": ["rating tinggi", "terbaik", "paling bagus", "recommended", "rekomendasi terbaik"],
    "jarak_pusat": ["berdekatan", "gak jauh", "tidak jauh", "satu area", "jalan kaki", "dekat-dekat",
                    "deket-deketan", "nggak jauh"],
    "durasi": ["sebentar", "singkat", "cepat", "gak lama", "tidak lama", "mampir"],
}

# Kata kunci -> kategori dataset
CATEGORY_KEYWORDS = {
    "Bahari": ["pantai", "laut", "bahari", "pulau", "snorkel", "diving", "pesisir", "sunset di pantai", "beach",
               "pelabuhan", "dermaga", "ombak", "pasir"],
    "Cagar Alam": ["alam", "gunung", "hutan", "air terjun", "curug", "danau", "kebun", "bukit", "hiking",
                   "camping", "sejuk", "view", "pemandangan", "goa", "gua", "tebing", "nature", "trekking", "sawah"],
    "Budaya": ["museum", "sejarah", "budaya", "candi", "keraton", "kraton", "heritage", "kota tua", "monumen",
               "galeri", "seni", "tradisional", "batik", "kampung", "bersejarah", "history", "culture"],
    "Taman Hiburan": ["taman", "hiburan", "wahana", "kebun binatang", "theme park", "rekreasi", "anak",
                      "keluarga", "playground", "waterpark", "kolam renang", "strolling", "jalan-jalan",
                      "jalan jalan", "perkotaan", "kota", "city", "alun-alun", "alun alun", "nongkrong", "santai"],
    "Tempat Ibadah": ["masjid", "gereja", "klenteng", "vihara", "pura", "ibadah", "religi", "ziarah", "katedral"],
    "Pusat Perbelanjaan": ["mall", "belanja", "shopping", "pasar", "oleh-oleh", "oleh oleh", "factory outlet",
                           "plaza", "souvenir"],  # kuliner: lewat minat spesifik (nama/deskripsi)
}


# Permintaan yang tidak ada kategorinya di dataset Kaggle -> sistem jujur bilang belum tersedia
# (kafe & kuliner tidak masuk sini: dicari lewat nama/deskripsi destinasi di src/interests.py)
UNSUPPORTED_KEYWORDS = {
    "hiburan malam": ["bar", "club", "kelab malam", "karaoke", "diskotik"],
}
# Kata waktu -> jam selesai yang diinginkan (desimal jam) / preferensi sore (sunset)
SUNSET_WORDS = ["sunset", "sunsetan", "senja", "matahari terbenam", "sorenya", "golden hour"]
END_WORDS = [  # (pola, jam selesai)
    (r"sampai malam|sampe malam|malam hari|malamnya|night", 20.0),
    (r"sampai sore|sampe sore|sore|sorenya|sunset|sunsetan|senja|matahari terbenam", 17.5),
    (r"seharian|sehari penuh|satu hari penuh|full ?day|dari pagi|1 hari|sehari|satu hari", 17.0),
]


@dataclass
class TripIntent:
    raw: str
    city: str | None = None  # kota dataset yang dipakai
    requested_place: str | None = None  # kota yang disebut user (bisa di luar cakupan)
    out_of_scope: bool = False
    distance_to_city_km: float | None = None
    categories: list[str] = field(default_factory=list)
    budget_max: int | None = None
    n: int = 5
    emphasis: list[str] = field(default_factory=list)  # kriteria AHP yang ditekankan user
    source: str = "keyword"
    note: str | None = None
    n_explicit: bool = False  # jumlah destinasi disebut user (angka / "2 hari")
    start_hour: float | None = None  # "mulai jam 10"
    end_hour: float | None = None  # "sampai sore" -> 17.5
    sunset: bool = False  # ingin menutup hari di sore/sunset
    unsupported: list[str] = field(default_factory=list)  # jenis tempat yang diminta tapi tidak ada di dataset
    interests: list[str] = field(default_factory=list)  # minat spesifik (kuliner, kafe, masjid, ...) -> interests.py
    priority: str = "dekat"  # "dekat" = rute pendek (klaster DBSCAN), "sesuai" = paling relevan di seluruh kota
    days: int = 1  # "2 hari" -> jadwal dibagi per hari


def _find_first(text: str, keys, suffix: bool = False) -> tuple[str | None, int]:
    """suffix=True: izinkan akhiran umum (-an, -nya, -in, -kan), mis. 'kulineran', 'pantainya'."""
    best, pos = None, 10 ** 9
    suf = r"(?:an|nya|in|kan)?" if suffix else ""
    for k in keys:
        m = re.search(rf"(?<![a-z]){re.escape(k)}{suf}(?![a-z])", text)
        if m and m.start() < pos:
            best, pos = k, m.start()
    return best, pos


def nearest_city(lat: float, lon: float, region: str | None = None) -> tuple[str, float]:
    centers = _tables(region)[0]
    d = {c: float(haversine_km(lat, lon, *xy)) for c, xy in centers.items()}
    c = min(d, key=d.get)
    return c, d[c]


def _parse_budget(text: str) -> int | None:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(rb|ribu|k|jt|juta)\b", text)
    if m:
        val = float(m.group(1).replace(",", "."))
        mult = 1_000_000 if m.group(2) in ("jt", "juta") else 1_000
        return int(val * mult)
    m = re.search(r"(?:budget|bujet|maks|max|di bawah|dibawah)\s*(?:rp\.?\s*)?(\d[\d.]*)", text)
    if m:
        return int(m.group(1).replace(".", ""))
    if "gratis" in text:
        return 0
    return None  # "murah" tidak memfilter, tapi menaikkan bobot kriteria harga di AHP


def _parse_n(text: str) -> tuple[int, bool]:
    m = re.search(r"(\d+)\s*(tempat|destinasi|spot|lokasi|objek)", text)
    if m:
        return max(2, min(8, int(m.group(1)))), True
    m = re.search(r"(\d+)\s*hari", text)
    if m and int(m.group(1)) > 1:
        return max(3, min(8, 4 * int(m.group(1)))), True
    return 5, False  # "1 hari" / "sehari": jumlah mengikuti jam (lihat END_WORDS)


def parse_time(text: str) -> tuple[float | None, float | None, bool]:
    """(jam mulai, jam selesai, sunset). Contoh: 'mulai jam 10 sampai sore' -> (10, 17.5, True)."""
    start = None
    m = re.search(r"(?:mulai|start|berangkat|dari)\s*(?:jam|pukul)\s*(\d{1,2})(?:[.:](\d{2}))?", text)
    if m and 5 <= int(m.group(1)) <= 16:
        start = int(m.group(1)) + (int(m.group(2) or 0) / 60)
    elif re.search(r"dari pagi|mulai pagi|pagi-pagi|pagi hari|sejak pagi|subuh", text):
        start = 8.0  # user mau mulai pagi: jangan geser jam mulai demi sunset, tambah destinasi saja
    end = None
    for pat, hour in END_WORDS:
        if re.search(rf"(?<![a-z])(?:{pat})(?![a-z])", text):
            end = hour
            break
    sunset = _find_first(text, SUNSET_WORDS)[0] is not None
    return start, end, sunset


def parse_unsupported(text: str) -> list[str]:
    return [label for label, kws in UNSUPPORTED_KEYWORDS.items() if _find_first(text, kws)[0]]


def parse_emphasis(text: str) -> list[str]:
    hits = []
    for key, kws in EMPHASIS_KEYWORDS.items():
        k, pos = _find_first(text, kws, suffix=True)
        if k:
            hits.append((pos, key))
    return [k for _, k in sorted(hits)][:3]


def parse_keywords(prompt: str, region: str | None = None) -> TripIntent:
    text = prompt.lower()
    it = TripIntent(raw=prompt)
    _, in_scope, out_scope = _tables(region)

    alias, pos_in = _find_first(text, in_scope.keys())
    outside, pos_out = _find_first(text, out_scope.keys())
    if outside and (not alias or pos_out < pos_in):
        lat, lon = out_scope[outside]
        city, dist = nearest_city(lat, lon, region)
        it.city, it.requested_place, it.out_of_scope, it.distance_to_city_km = city, outside.title(), True, round(dist)
    elif alias:
        it.city = in_scope[alias]
        it.requested_place = alias.title()

    # kategori: urut sesuai kemunculan di prompt
    hits = []
    for cat, kws in CATEGORY_KEYWORDS.items():
        k, pos = _find_first(text, kws, suffix=True)
        # kata "kota" terlalu umum kalau hanya menempel nama kota, abaikan
        if k == "kota" and not re.search(r"(daerah|suasana|area|pusat|keliling)\s+kota|perkotaan|kota\s*nya", text):
            k = None
        if k:
            hits.append((pos, cat))
    it.categories = [c for _, c in sorted(hits)][:3]
    it.budget_max = _parse_budget(text)
    it.n, it.n_explicit = _parse_n(text)
    m = re.search(r"(\d+)\s*hari", text)
    it.days = max(1, min(3, int(m.group(1)))) if m else 1
    it.emphasis = parse_emphasis(text)
    it.start_hour, it.end_hour, it.sunset = parse_time(text)
    it.unsupported = parse_unsupported(text)
    it.interests = interests.detect(text)
    return it


INTENT_SYSTEM = (
    "Ekstrak niat perjalanan dari pesan user. Balas HANYA JSON dengan kunci: "
    '"tempat" (nama kota/daerah yang disebut user atau null), '
    f'"kategori" (list, pilih dari {config.CATEGORIES}, maksimal 3, urut prioritas, kosongkan kalau user '
    'tidak jelas menyebut jenis wisata itu. Kuliner, kafe, ngopi, sarapan, dan makan BUKAN Pusat Perbelanjaan), '
    '"budget_max_per_destinasi" (angka rupiah atau null), "jumlah_destinasi" (angka 2-8 atau null), '
    '"penekanan" (list kriteria yang ditekankan user, pilih dari ["harga", "akses_transportasi", "akomodasi", '
    '"jumlah_rating", "rating", "jarak_pusat", "durasi"], maksimal 3, kosongkan kalau tidak ada).'
)


def parse_with_llm(prompt: str, api_key: str, model: str | None = None) -> TripIntent | None:
    try:
        from groq import Groq

        resp = Groq(api_key=api_key).chat.completions.create(
            model=resolve_model(api_key, model), temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": INTENT_SYSTEM}, {"role": "user", "content": prompt}],
        )
        data = json.loads(resp.choices[0].message.content)
    except Exception:
        return None
    base = parse_keywords(prompt)  # tempat divalidasi lewat gazetteer, bukan dipercaya mentah
    place = (data.get("tempat") or "").lower().strip()
    if place:
        via = parse_keywords(place)
        if via.city:
            base.city, base.requested_place = via.city, via.requested_place
            base.out_of_scope, base.distance_to_city_km = via.out_of_scope, via.distance_to_city_km
    cats = [c for c in data.get("kategori") or [] if c in config.CATEGORIES]
    if cats:
        base.categories = cats[:3]
    b = data.get("budget_max_per_destinasi")
    if isinstance(b, (int, float)) and b >= 0:
        base.budget_max = int(b)
    n = data.get("jumlah_destinasi")
    # jumlah dari LLM hanya dipakai kalau user benar-benar menyebut jumlah dengan kata ("tiga tempat"),
    # bukan hasil LLM menghitung aktivitas ("sarapan, kafe, sunset" bukan berarti 3 destinasi)
    if isinstance(n, (int, float)) and not base.n_explicit and re.search(
            r"(dua|tiga|empat|lima|enam|tujuh|delapan)\s+(tempat|destinasi|spot|lokasi|objek)", prompt.lower()):
        base.n, base.n_explicit = max(2, min(8, int(n))), True
    emph = [e for e in data.get("penekanan") or [] if e in EMPHASIS_KEYWORDS]
    if emph:
        base.emphasis = emph[:3]
    base.source = "llm"
    return base


def parse(prompt: str, api_key: str | None = None) -> TripIntent:
    key = api_key if api_key is not None else config.GROQ_API_KEY
    if key:
        it = parse_with_llm(prompt, key)
        if it:
            return it
    return parse_keywords(prompt)
