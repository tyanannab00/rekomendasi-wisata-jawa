"""Cek kesiapan semua komponen. Jalankan dari folder app/:  python -m scripts.check_setup"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

import pandas as pd

from src import config

OK, WARN, FAIL = "[OK]  ", "[--]  ", "[GAGAL]"


def check_env():
    env = config.APP_DIR / ".env"
    print(f"{OK if env.exists() else FAIL} file .env {'ada' if env.exists() else 'BELUM ADA, jalankan: cp .env.example .env'}")


def check_groq():
    if not config.GROQ_API_KEY:
        print(f"{WARN} GROQ_API_KEY kosong (narasi & intent pakai template/keyword)")
        return
    try:
        from groq import Groq

        from src.llm import chat_models, resolve_model

        avail = chat_models(config.GROQ_API_KEY)
        model = resolve_model(config.GROQ_API_KEY)
        ok_wanted = config.GROQ_MODEL in avail
        print(f"{OK if ok_wanted else WARN} Groq terhubung. GROQ_MODEL={config.GROQ_MODEL} "
              f"{'tersedia' if ok_wanted else 'TIDAK tersedia di akun ini'}, yang dipakai: {model}")
        print(f"       model chat yang tersedia: {', '.join(avail) or '-'}")
        r = Groq(api_key=config.GROQ_API_KEY).chat.completions.create(
            model=model, max_tokens=300, messages=[{"role": "user", "content": "Jawab satu kata saja: halo"}])
        print(f"{OK} tes panggilan Groq ({model}): '{(r.choices[0].message.content or '').strip()[:60]}' "
              f"({r.usage.prompt_tokens} token prompt)")
    except Exception as e:
        print(f"{FAIL} Groq error: {str(e)[:200]}")


def check_youtube():
    if not config.YOUTUBE_API_KEY:
        print(f"{WARN} YOUTUBE_API_KEY kosong (video cuma berupa link pencarian)")
        return
    url = "https://www.googleapis.com/youtube/v3/search?" + urllib.parse.urlencode(
        {"part": "snippet", "type": "video", "maxResults": "1", "q": "Monas Jakarta wisata",
         "key": config.YOUTUBE_API_KEY})
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            items = json.loads(r.read().decode()).get("items", [])
        print(f"{OK} YouTube Data API jalan ({len(items)} video, pakai 100 unit kuota)")
    except Exception as e:
        print(f"{FAIL} YouTube API error: {str(e)[:200]}")


def check_osm():
    for name in ["osm_destinations.csv", "osm_hotels.csv", "osm_transit.csv"]:
        f = config.OSM_DIR / name
        if not f.exists():
            print(f"{FAIL} {name} belum ada, jalankan: python -m scripts.fetch_osm")
            continue
        df = pd.read_csv(f)
        per = df["kabkota"].value_counts().to_dict() if len(df) else {}
        status = OK if len(df) and len(per) >= 5 else FAIL
        print(f"{status} {name}: {len(df)} baris, {len(per)} wilayah {per}")
    adir = config.ACCESS_DIR_LIMA
    for name in ["osm_hotels.csv", "osm_transit.csv"]:
        f = adir / name
        if not f.exists():
            print(f"{WARN} lima_kota/{name} belum ada (AHP 5 kota = 7 kriteria), jalankan: "
                  f"python -m scripts.fetch_osm --region lima_kota")
            continue
        df = pd.read_csv(f)
        per = df["kabkota"].value_counts().to_dict() if len(df) else {}
        print(f"{OK if len(per) >= 5 else FAIL} lima_kota/{name}: {len(df)} baris {per}")
    print(f"       REGION aktif: {config.REGION} ({config.REGION_LABEL}), "
          f"kriteria AHP: {len(__import__('src.ahp', fromlist=['x']).region_keys())}")


def check_db():
    
    if not config.DATABASE_URL:
        print(f"{WARN} DATABASE_URL kosong (logging PostgreSQL nonaktif, app tetap jalan)")
        return
    from src.db import Database

    db = Database()
    print(f"{OK if db.ok else FAIL} PostgreSQL: {db.status}")


if __name__ == "__main__":
    print("== Cek kesiapan aplikasi ==")
    check_env()
    check_osm()
    check_groq()
    check_youtube()
    check_db()
