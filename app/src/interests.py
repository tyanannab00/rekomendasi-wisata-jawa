"""Minat spesifik pengguna (content-based keyword matching).

Kategori Kaggle cuma 6 dan terlalu kasar: "masjid" dan "gereja" sama-sama Tempat Ibadah, sementara kuliner atau
kafe tidak punya kategori sama sekali, padahal muncul di nama/deskripsi destinasi. Modul ini:
1. mendeteksi minat spesifik dari prompt (kata dasar + akhiran umum bahasa Indonesia: -an, -nya, -in, -kan),
2. mencocokkan minat itu ke Place_Name + Description tiap destinasi,
3. menghasilkan Keyword_Match (0-1) yang ikut menjadi bagian kriteria C3 (kesesuaian preferensi) di AHP.

Tanpa training model: daftar sinonim eksplisit supaya hasilnya bisa dijelaskan (explainable) dan diuji.
"""
from __future__ import annotations

import re

import pandas as pd

# label -> (kata di prompt user, kata di nama/deskripsi destinasi)
INTEREST_GROUPS: dict[str, tuple[list[str], list[str]]] = {
    "kuliner": (["kuliner", "makan", "makanan", "jajan", "jajanan", "sarapan", "brunch", "food", "foodies",
                 "restoran", "resto", "warung", "street food", "santap"],
                ["kuliner", "makanan", "jajanan", "jajan", "restoran", "resto", "rumah makan", "tempat makan",
                 "food", "warung", "santap", "sarapan", "foodcourt", "food court"]),
    "kafe": (["kafe", "cafe", "coffee", "coffeeshop", "kopi", "ngopi", "ngafe", "kedai kopi"],
             ["kafe", "cafe", "café", "coffee", "kopi"]),
    "sunset": (["sunset", "sunsetan", "senja", "matahari terbenam", "golden hour"],
               ["sunset", "matahari terbenam", "senja"]),
    "masjid": (["masjid", "mesjid"], ["masjid", "mesjid"]),
    "gereja": (["gereja", "katedral", "church"], ["gereja", "katedral", "church"]),
    "klenteng/vihara": (["klenteng", "kelenteng", "vihara", "pagoda", "kuil"],
                        ["klenteng", "kelenteng", "vihara", "pagoda", "kuil"]),
    "museum": (["museum"], ["museum"]),
    "candi": (["candi"], ["candi"]),
    "keraton": (["keraton", "kraton", "istana"], ["keraton", "kraton", "istana"]),
    "pantai": (["pantai", "beach"], ["pantai", "beach"]),
    "air terjun": (["air terjun", "curug", "coban", "grojogan"], ["air terjun", "curug", "coban", "grojogan"]),
    # "situ" sengaja tidak dipakai: bentrok dengan kata "di situ"
    "danau": (["danau", "telaga", "waduk", "ranu"], ["danau", "telaga", "waduk", "ranu"]),
    "gunung/bukit": (["gunung", "bukit", "puncak", "tebing", "hiking", "pendakian"],
                     ["gunung", "bukit", "puncak", "tebing", "pendakian"]),
    "hutan": (["hutan", "forest"], ["hutan", "forest"]),
    "kebun binatang": (["kebun binatang", "zoo", "satwa"], ["kebun binatang", "zoo", "satwa"]),
    "wahana air": (["waterpark", "water park", "kolam renang", "berenang", "renang", "main air", "bermain air",
                    "basah-basahan"],
                   ["waterpark", "water park", "kolam renang", "wahana air"]),
    "mall": (["mall", "mal", "shopping", "factory outlet", "outlet"],
             ["mall", "mal", "shopping", "factory outlet", "outlet", "pusat perbelanjaan"]),
    "pasar": (["pasar"], ["pasar"]),
    "oleh-oleh": (["oleh-oleh", "oleh oleh", "souvenir", "cinderamata", "cendera mata"],
                  ["oleh-oleh", "oleh oleh", "souvenir", "cinderamata", "cendera mata"]),
    "seni/galeri": (["galeri", "seni", "art", "lukisan", "mural", "pameran"],
                    ["galeri", "seni", "art", "lukisan", "mural", "pameran"]),
    "sejarah": (["sejarah", "bersejarah", "heritage", "kolonial", "peninggalan", "kuno"],
                ["sejarah", "bersejarah", "heritage", "kolonial", "peninggalan", "cagar budaya", "kuno"]),
    "batik": (["batik"], ["batik"]),
    "camping": (["camping", "kemah", "berkemah", "glamping"], ["camping", "kemah", "berkemah", "glamping"]),
    "spot foto": (["spot foto", "instagramable", "aesthetic", "estetik", "foto-foto", "foto foto"],
                  ["spot foto", "instagramable", "berfoto", "swafoto", "selfie"]),
}
# minat yang merupakan subjenis kategori Kaggle (dipakai supaya "gereja" tidak diisi masjid, dst.)
INTEREST_CATEGORY = {
    "masjid": "Tempat Ibadah", "gereja": "Tempat Ibadah", "klenteng/vihara": "Tempat Ibadah",
    "pantai": "Bahari", "museum": "Budaya", "candi": "Budaya", "keraton": "Budaya", "batik": "Budaya",
    "air terjun": "Cagar Alam", "danau": "Cagar Alam", "gunung/bukit": "Cagar Alam", "hutan": "Cagar Alam",
    "camping": "Cagar Alam", "kebun binatang": "Taman Hiburan", "wahana air": "Taman Hiburan",
    "mall": "Pusat Perbelanjaan", "pasar": "Pusat Perbelanjaan", "oleh-oleh": "Pusat Perbelanjaan",
}
# subjenis yang saling eksklusif di satu kategori: minta gereja jangan diisi masjid. (Pantai tidak termasuk:
# destinasi Bahari seperti pulau tetap relevan walau namanya tidak memuat kata "pantai".)
EXCLUSIVE_SUBTYPES = {"masjid", "gereja", "klenteng/vihara"}
SUFFIX = r"(?:an|nya|in|kan|lah)?"  # kulineran, pantainya, ngopiin, ...


def _user_pattern(words: list[str]) -> re.Pattern:
    alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![a-z])(?:{alts}){SUFFIX}(?![a-z])")


def _place_pattern(words: list[str]) -> re.Pattern:
    alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![a-zé])(?:{alts})(?![a-zé])", re.I)


_USER = {k: _user_pattern(v[0]) for k, v in INTEREST_GROUPS.items()}
_PLACE = {k: _place_pattern(v[1]) for k, v in INTEREST_GROUPS.items()}


def detect(text: str, limit: int = 4) -> list[str]:
    """Minat spesifik di prompt, urut sesuai kemunculan."""
    t = text.lower()
    hits = []
    for k, pat in _USER.items():
        m = pat.search(t)
        if m:
            hits.append((m.start(), k))
    return [k for _, k in sorted(hits)][:limit]


def match_columns(df: pd.DataFrame, interests: list[str]) -> pd.DataFrame:
    """Kolom bool KW_<minat> (cocok di nama atau deskripsi) + Keyword_Match (proporsi minat yang terpenuhi)."""
    out = pd.DataFrame(index=df.index)
    text = (df["Place_Name"].astype(str) + " . " + df.get("Description", pd.Series("", index=df.index)).astype(str))
    for k in interests:
        out[f"KW_{k}"] = text.str.contains(_PLACE[k])
    out["Keyword_Match"] = out[[f"KW_{k}" for k in interests]].mean(axis=1) if interests else 0.0
    return out


def matched_labels(row: pd.Series, interests: list[str]) -> list[str]:
    return [k for k in interests if bool(row.get(f"KW_{k}", False))]
