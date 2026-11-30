"""Perbandingan: Sistem (DBSCAN-AHP-LLM) vs LLM langsung (prompt ke model yang sama TANPA konteks data).

Menjawab pertanyaan "kenapa tidak tanya ChatGPT saja?" dengan angka. Untuk tiap prompt, dua pendekatan
dijalankan 2 kali, lalu diukur:
- terverifikasi_dataset_% : destinasi yang namanya cocok dengan dataset di kota yang diminta
- terverifikasi_osm_%     : sisanya dicek ke OpenStreetMap (Nominatim) di dalam bbox kota
- tidak_terverifikasi_%   : tidak ditemukan di dataset maupun OSM (indikasi halusinasi / nama tidak presisi)
- jarak_rata2_km          : rata-rata jarak antar destinasi dalam satu itinerary (kekompakan)
- rute_km                 : panjang rute mengikuti urutan itinerary
- akurasi_harga_%         : klaim harga LLM yang sesuai harga dataset (selisih <= 20% atau sama-sama gratis)
- patuh_budget_%          : destinasi yang harganya (dataset) <= budget, khusus prompt yang menyebut budget
- konsistensi_jaccard     : kemiripan himpunan destinasi run 1 vs run 2 (1 = identik)

Catatan metodologi: "tidak ada di dataset" BUKAN otomatis halusinasi (tempatnya bisa nyata tapi tidak ada
di Kaggle), karena itu ada lapis verifikasi OSM. Model dan temperature sama dengan sistem.

Jalankan dari folder app/ (butuh GROQ_API_KEY + internet untuk Nominatim, sekitar 5-10 menit):
    python -m scripts.run_baseline_llm
    python -m scripts.run_baseline_llm --no-osm      # tanpa verifikasi Nominatim
Output: outputs/baseline_llm.csv, outputs/baseline_llm.md, outputs/baseline_llm_raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from src import config, intent as intent_mod, llm, trip
from src.clustering import cluster_destinations
from src.data_prep import prepare
from src.geo import haversine_km, mean_pairwise_km
from src.osm import name_similarity

PROMPTS = [  # skenario black-box 5 kota yang kotanya di dalam cakupan
    ("LK01", "Jalan-jalan di Jakarta lihat museum dan sejarah"),
    ("LK02", "Wisata alam di Bandung yang murah"),
    ("LK04", "Pantai di Yogyakarta"),
    ("LK05", "Tempat seru buat keluarga di Semarang"),
    ("LK06", "Belanja di Surabaya sekalian nginep"),
    ("LK08", "3 tempat bersejarah di Yogyakarta"),
    ("LK10", "masjid bersejarah di Semarang"),
    ("LK12", "2 hari di Bandung alam dan belanja"),
    ("LK13", "museum di jakarta budget 10rb"),
    ("LK14", "wisata gratis di Yogyakarta"),
    ("LK15", "jalan-jalan di Jakarta naik KRL"),
]

BASELINE_SYSTEM = (
    "Kamu asisten perencana wisata di Indonesia. Jawab HANYA dengan JSON valid tanpa teks lain, format: "
    '{"kota": "<kota>", "destinasi": [{"nama": "<nama tempat>", "harga_tiket_rp": <angka atau null>, '
    '"alasan": "<1 kalimat>"}]}. Urutkan destinasi sesuai urutan kunjungan yang disarankan.'
)
MATCH_THRESHOLD = 0.8
PRICE_TOL = 0.2
UA = "TA-UPH-RekomendasiWisata/0.3 (penelitian akademik)"


# ---------------------------------------------------------------- LLM langsung
def ask_llm(client, model: str, prompt: str, n: int) -> tuple[dict, dict]:
    msgs = [{"role": "system", "content": BASELINE_SYSTEM},
            {"role": "user", "content": f"{prompt}\nBerikan tepat {n} destinasi."}]
    t0 = time.time()
    try:
        resp = client.chat.completions.create(model=model, temperature=config.LLM_TEMPERATURE, messages=msgs,
                                              response_format={"type": "json_object"})
    except Exception:  # model tidak mendukung json mode
        resp = client.chat.completions.create(model=model, temperature=config.LLM_TEMPERATURE, messages=msgs)
    text = resp.choices[0].message.content or ""
    u = getattr(resp, "usage", None)
    meta = {"latency_s": round(time.time() - t0, 2), "prompt_tok": getattr(u, "prompt_tokens", None),
            "completion_tok": getattr(u, "completion_tokens", None), "raw": text}
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    return data, meta


def _price(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).lower()
    if "gratis" in s or "free" in s:
        return 0.0
    digits = re.sub(r"[^0-9]", "", s.split("-")[0])
    return float(digits) if digits else None


# ---------------------------------------------------------------- verifikasi
def match_dataset(name: str, city: str, dest: pd.DataFrame) -> pd.Series | None:
    cand = dest[dest["City"] == city]
    if cand.empty or not name:
        return None
    sims = cand["Place_Name"].map(lambda x: name_similarity(name, x))
    best = sims.idxmax()
    return cand.loc[best] if sims[best] >= MATCH_THRESHOLD else None


def city_bboxes(dest: pd.DataFrame, margin_km: float = 5.0) -> dict:
    out = {}
    for city, g in dest.groupby("City"):
        dlat = margin_km / 111.0
        dlon = margin_km / (111.0 * np.cos(np.radians(g["Lat"].mean())))
        out[city] = (g["Long"].min() - dlon, g["Lat"].max() + dlat, g["Long"].max() + dlon, g["Lat"].min() - dlat)
    return out


class Nominatim:
    URL = "https://nominatim.openstreetmap.org/search"

    def __init__(self, cache_path, enabled: bool = True):
        self.path, self.enabled = cache_path, enabled
        self.cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        self.failed = 0

    def find(self, name: str, city: str, bbox: tuple) -> tuple[float, float] | None | str:
        """(lat, lon) kalau ketemu, None kalau tidak ketemu, 'unknown' kalau tidak bisa dicek."""
        key = f"{name}|{city}"
        if key in self.cache:
            v = self.cache[key]
            return tuple(v) if v else None
        if not self.enabled or self.failed >= 3:
            return "unknown"
        q = urllib.parse.urlencode({"q": f"{name}, {city}", "format": "json", "limit": 1, "countrycodes": "id",
                                    "viewbox": ",".join(f"{x:.4f}" for x in bbox), "bounded": 1})
        try:
            req = urllib.request.Request(f"{self.URL}?{q}", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=20) as r:
                res = json.loads(r.read().decode("utf-8"))
            time.sleep(1.1)  # kebijakan Nominatim: maks 1 request/detik
        except Exception as e:
            self.failed += 1
            print(f"    Nominatim gagal ({e}), lanjut tanpa verifikasi OSM untuk nama ini")
            return "unknown"
        v = [float(res[0]["lat"]), float(res[0]["lon"])] if res else None
        self.cache[key] = v
        self.path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1), encoding="utf-8")
        return tuple(v) if v else None


# ---------------------------------------------------------------- metrik
def route_km(lat, lon) -> float:
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if len(lat) < 2:
        return 0.0
    return float(np.sum(haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])))


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def jaccard(a: list[str], b: list[str]) -> float:
    A, B = {norm(x) for x in a}, {norm(x) for x in b}
    return round(len(A & B) / len(A | B), 3) if A | B else 1.0


def evaluate_baseline(data: dict, city: str, budget, dest, nomi: Nominatim, bbox) -> tuple[dict, list[str]]:
    items = [d for d in (data.get("destinasi") or []) if isinstance(d, dict) and d.get("nama")]
    names, lats, lons, ds, osm_ok, unk, price_ok, price_n, budget_ok, budget_n = [], [], [], 0, 0, 0, 0, 0, 0, 0
    for it in items:
        name = str(it["nama"]).strip()
        names.append(name)
        row = match_dataset(name, city, dest)
        if row is not None:
            ds += 1
            lats.append(row["Lat"]); lons.append(row["Long"])
            claim = _price(it.get("harga_tiket_rp"))
            if claim is not None:
                price_n += 1
                real = float(row["Price"])
                price_ok += int((real == 0 and claim == 0) or (real > 0 and abs(claim - real) / real <= PRICE_TOL))
            if budget is not None:
                budget_n += 1
                budget_ok += int(float(row["Price"]) <= budget)
            continue
        found = nomi.find(name, city, bbox)
        if found == "unknown":
            unk += 1
        elif found:
            osm_ok += 1
            lats.append(found[0]); lons.append(found[1])
    n = max(len(items), 1)
    return {
        "n_destinasi": len(items),
        "terverifikasi_dataset_%": round(100 * ds / n, 1),
        "terverifikasi_osm_%": round(100 * osm_ok / n, 1),
        "tidak_terverifikasi_%": round(100 * (len(items) - ds - osm_ok - unk) / n, 1),
        "tidak_bisa_dicek_%": round(100 * unk / n, 1),
        "jarak_rata2_km": round(mean_pairwise_km(lats, lons), 2) if len(lats) >= 2 else np.nan,
        "rute_km": round(route_km(lats, lons), 2) if len(lats) >= 2 else np.nan,
        "akurasi_harga_%": round(100 * price_ok / price_n, 1) if price_n else np.nan,
        "patuh_budget_%": round(100 * budget_ok / budget_n, 1) if budget_n else np.nan,
    }, names


def evaluate_system(plan, budget) -> tuple[dict, list[str]]:
    it = plan.items
    return {
        "n_destinasi": len(it),
        "terverifikasi_dataset_%": 100.0,  # by design: hanya memilih dari dataset
        "terverifikasi_osm_%": 0.0,
        "tidak_terverifikasi_%": 0.0,
        "tidak_bisa_dicek_%": 0.0,
        "jarak_rata2_km": round(mean_pairwise_km(it["Lat"].values, it["Long"].values), 2),
        "rute_km": round(route_km(it["Lat"].values, it["Long"].values), 2),
        "akurasi_harga_%": 100.0,  # harga ditampilkan langsung dari dataset
        "patuh_budget_%": round(100 * float((it["Price"] <= budget).mean()), 1) if budget is not None else np.nan,
    }, list(it["Place_Name"])


def _table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--no-osm", action="store_true", help="lewati verifikasi Nominatim")
    ap.add_argument("--sleep", type=float, default=2.0)
    args = ap.parse_args()
    if config.REGION != "lima_kota":
        raise SystemExit("Perbandingan ini untuk REGION=lima_kota (set di .env).")
    key = config.GROQ_API_KEY
    if not key:
        raise SystemExit("GROQ_API_KEY kosong. Baseline LLM butuh Groq.")
    from groq import Groq

    client, model = Groq(api_key=key), llm.resolve_model(key)
    prep = prepare()
    clustered = cluster_destinations(prep.destinations, "per_kota", eps_method=config.CLUSTER_METHOD).df
    dest = prep.destinations
    boxes = city_bboxes(dest)
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    nomi = Nominatim(out / ".cache_nominatim.json", enabled=not args.no_osm)
    raw_log = (out / "baseline_llm_raw.jsonl").open("w", encoding="utf-8")
    print(f"Model {model} | temperature {config.LLM_TEMPERATURE} | {len(PROMPTS)} prompt x {args.runs} run")

    rows, names = [], {}
    for sid, prompt in PROMPTS:
        for run in range(1, args.runs + 1):
            it = intent_mod.parse(prompt, api_key=key)  # intent sistem (juga menentukan n & budget yang adil)
            plan, _ = trip.run(clustered, it, api_key="", hotels=prep.hotels)  # narasi tidak diukur di sini
            m, nm = evaluate_system(plan, it.budget_max)
            rows.append({"id": sid, "prompt": prompt, "run": run, "pendekatan": "Sistem", "kota": plan.city, **m,
                         "latency_s": np.nan, "prompt_tok": plan.tokens.get("structured")})
            names[(sid, "Sistem", run)] = nm

            data, meta = ask_llm(client, model, prompt, it.n)
            m, nm = evaluate_baseline(data, plan.city, it.budget_max, dest, nomi, boxes[plan.city])
            rows.append({"id": sid, "prompt": prompt, "run": run, "pendekatan": "LLM langsung", "kota": plan.city,
                         **m, "latency_s": meta["latency_s"], "prompt_tok": meta["prompt_tok"]})
            names[(sid, "LLM langsung", run)] = nm
            raw_log.write(json.dumps({"id": sid, "run": run, "prompt": prompt, "model": model, **meta,
                                      "destinasi": nm}, ensure_ascii=False) + "\n")
            print(f"{sid} run{run}  sistem {len(plan.items)} | LLM {m['n_destinasi']} destinasi, "
                  f"dataset {m['terverifikasi_dataset_%']}% osm {m['terverifikasi_osm_%']}% "
                  f"tidak terverifikasi {m['tidak_terverifikasi_%']}%  jarak {m['jarak_rata2_km']} km")
            time.sleep(args.sleep)
    raw_log.close()

    df = pd.DataFrame(rows)
    for (sid, ap_, run), nm in names.items():
        if run == 1 and (sid, ap_, 2) in names:
            df.loc[(df["id"] == sid) & (df["pendekatan"] == ap_), "konsistensi_jaccard"] = jaccard(
                nm, names[(sid, ap_, 2)])
    df.to_csv(out / "baseline_llm.csv", index=False)

    metrics = ["terverifikasi_dataset_%", "terverifikasi_osm_%", "tidak_terverifikasi_%", "tidak_bisa_dicek_%",
               "jarak_rata2_km", "rute_km", "akurasi_harga_%", "patuh_budget_%", "konsistensi_jaccard"]
    summ = df.groupby("pendekatan")[[c for c in metrics if c in df]].mean().round(2).T.reset_index()
    summ.columns = ["metrik"] + list(summ.columns[1:])
    per = df[df["run"] == 1].pivot_table(index=["id", "prompt"], columns="pendekatan",
                                         values=["jarak_rata2_km", "tidak_terverifikasi_%"]).round(2)
    per.columns = [f"{a} ({b})" for a, b in per.columns]
    lines = [
        "# Sistem DBSCAN-AHP-LLM vs LLM langsung", "",
        f"- Model: {model} (sama untuk keduanya), temperature {config.LLM_TEMPERATURE}",
        f"- {len(PROMPTS)} prompt x {args.runs} run per pendekatan. Kota & jumlah destinasi mengikuti hasil "
        "parsing intent yang sama.",
        "- LLM langsung: prompt tanpa konteks data. Destinasi dicocokkan ke dataset (similarity nama "
        f">= {MATCH_THRESHOLD}), sisanya dicek ke OSM Nominatim di dalam bbox kota.",
        "- Tidak ada di dataset belum tentu halusinasi, lihat kolom terverifikasi_osm_%.",
        "- Untuk Sistem, terverifikasi_dataset_%, akurasi_harga_% dan patuh_budget_% bernilai 100 by design "
        "(hanya memilih dari dataset dan memfilter budget). Jarak LLM dihitung dari destinasi yang koordinatnya "
        "bisa ditemukan.",
        "", "## Ringkasan (rata-rata)", "", _table(summ),
        "", "## Per prompt (run 1)", "", _table(per.reset_index()),
    ]
    (out / "baseline_llm.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + _table(summ))
    print(f"\nTersimpan: {out / 'baseline_llm.csv'}, baseline_llm.md, baseline_llm_raw.jsonl")


if __name__ == "__main__":
    main()
