"""Black-box testing Mode Wisatawan end-to-end (intent -> DBSCAN/HDBSCAN -> AHP -> LLM) untuk BAB IV.

Tiap skenario: prompt user + ekspektasi. Script mencatat hasil parsing intent, destinasi terpilih,
token aktual Groq, latency, grounding, Token Reduction Rate, lalu PASS/FAIL per ekspektasi.

Set skenario mengikuti REGION di .env (lima_kota = utama, jabodetabek = eksperimen pembanding).
Output: outputs/blackbox_<region>.csv/.md (+ log ke PostgreSQL kalau aktif, source='blackbox').

Jalankan dari folder app/:
    python -m scripts.run_blackbox            # pakai Groq kalau GROQ_API_KEY ada
    python -m scripts.run_blackbox --offline  # tanpa LLM (keyword parser + template)
    REGION=jabodetabek python -m scripts.run_blackbox   # set skenario Jabodetabek
"""
from __future__ import annotations

import argparse
import time
import traceback

import pandas as pd

from src import ahp, config, intent as intent_mod, trip
from src.clustering import cluster_destinations
from src.data_prep import prepare
from src.db import Database

# (id, prompt, ekspektasi). Kunci ekspektasi:
#   city: kota yang diharapkan (str atau set), oos: True kalau harus redirect, cat: kategori wajib ada,
#   n: jumlah destinasi, max_price: harga tiket maksimal, emph: kriteria penekanan, hotels: ada hotel,
#   no_crash: cukup tidak error
SCENARIOS_LIMA_KOTA = [
    ("LK01", "Jalan-jalan di Jakarta lihat museum dan sejarah", {"city": "Jakarta", "cat": "Budaya"}),
    ("LK02", "Wisata alam di Bandung yang murah", {"city": "Bandung", "cat": "Cagar Alam", "emph": {"harga"}}),
    ("LK03", "Liburan ke Malang lihat alam", {"city": "Surabaya", "oos": True, "cat": "Cagar Alam"}),
    ("LK04", "Pantai di Yogyakarta", {"city": "Yogyakarta", "cat": "Bahari"}),
    ("LK05", "Tempat seru buat keluarga di Semarang", {"city": "Semarang"}),
    ("LK06", "Belanja di Surabaya sekalian nginep", {"city": "Surabaya", "cat": "Pusat Perbelanjaan",
                                                     "hotels": True}),
    ("LK07", "Ke Bali dong", {"oos": True}),
    ("LK08", "3 tempat bersejarah di Yogyakarta", {"city": "Yogyakarta", "n": 3, "cat": "Budaya"}),
    ("LK09", "rekomendasi wisata", {"no_crash": True}),
    ("LK10", "masjid bersejarah di Semarang", {"city": "Semarang", "cat": "Tempat Ibadah", "interest": ("masjid", 2)}),
    ("LK11", "asdfgh qwerty 12345", {"no_crash": True}),
    ("LK12", "2 hari di Bandung alam dan belanja", {"city": "Bandung", "n": 8}),
    ("LK13", "museum di jakarta budget 10rb", {"city": "Jakarta", "max_price": 10000}),
    ("LK14", "wisata gratis di Yogyakarta", {"city": "Yogyakarta", "max_price": 0}),
    ("LK15", "jalan-jalan di Jakarta naik KRL", {"city": "Jakarta", "emph": {"akses_transportasi"}}),
    ("LK16", "Solo wisata budaya", {"city": "Yogyakarta", "oos": True, "cat": "Budaya"}),
    ("LK17", "Jalan-jalan di Jakarta kulineran dan belanja, sorenya sunsetan di pantai",
     {"city": "Jakarta", "last_cat": "Bahari", "end_after": "15:00"}),
    ("LK18", "Ngopi di coffee shop Bandung", {"city": "Bandung", "interest": ("kafe", 2)}),
    ("LK19", "Seharian di Jogja sampai sore", {"city": "Yogyakarta", "end_after": "15:30"}),
    ("LK20", "Kulineran di Bandung", {"city": "Bandung", "interest": ("kuliner", 3)}),
    ("LK21", "1 hari di Bandung, dari pagi sampe sore, pagi pengen sarapan di tempat yang unik, siang ke kafe, "
             "sore sunsetan", {"city": "Bandung", "interest": ("kafe", 1), "end_after": "15:30",
                               "start": "08:00", "sunset_handled": True}),
    ("LK22", "Karaoke di Surabaya", {"city": "Surabaya", "unsupported": True}),
    ("LK23", "Ngopi di Jakarta", {"city": "Jakarta", "missing": "kafe"}),
    ("LK24", "Tempat romantis buat pacaran di Bandung", {"city": "Bandung", "semantic_min": 2}),
    ("LK25", "Tempat romantis di Jakarta", {"city": "Jakarta", "priority": "sesuai", "semantic_min": 4}),
]

SCENARIOS_JABODETABEK = [
    ("BB01", "Jalan-jalan di Jakarta lihat museum dan sejarah", {"city": "Jakarta", "cat": "Budaya"}),
    ("BB02", "Weekend ke Bogor wisata alam yang murah dan bisa naik KRL",
     {"city": "Bogor", "cat": "Cagar Alam", "emph": {"harga", "akses_transportasi"}}),
    ("BB03", "Mau ke Bandung lihat alam", {"oos": True, "cat": "Cagar Alam"}),
    ("BB04", "Tempat seru buat keluarga di Tangerang yang gak jauh-jauh", {"city": "Tangerang"}),
    ("BB05", "Belanja di Bekasi sekalian nginep", {"city": "Bekasi", "hotels": True}),
    ("BB06", "Depok wisata gratis", {"city": "Depok", "max_price": 0}),
    ("BB07", "Ke Bali dong", {"oos": True}),
    ("BB08", "3 tempat bersejarah di Jakarta", {"city": "Jakarta", "n": 3, "cat": "Budaya"}),
    ("BB09", "rekomendasi wisata", {"no_crash": True}),
    ("BB10", "pantai di jakarta", {"city": "Jakarta", "cat": "Bahari"}),
    ("BB11", "masjid bersejarah di jakarta", {"city": "Jakarta", "cat": "Tempat Ibadah"}),
    ("BB12", "asdfgh qwerty 12345", {"no_crash": True}),
    ("BB13", "2 hari di Bogor alam dan kuliner", {"city": "Bogor", "n": 8}),
    ("BB14", "museum di jakarta budget 10rb", {"city": "Jakarta", "max_price": 10000}),
    ("BB15", "jalan-jalan di depok naik krl", {"city": "Depok", "emph": {"akses_transportasi"}}),
]

SCENARIOS = {"lima_kota": SCENARIOS_LIMA_KOTA, "jabodetabek": SCENARIOS_JABODETABEK}


def _check(exp: dict, it, plan) -> list[str]:
    """Return daftar ekspektasi yang gagal (kosong = PASS)."""
    fail = []
    if exp.get("no_crash"):
        return fail
    if plan is None:
        return ["tidak ada rencana"]
    if "city" in exp:
        want = exp["city"] if isinstance(exp["city"], set) else {exp["city"]}
        if plan.city not in want:
            fail.append(f"kota {plan.city} != {'/'.join(want)}")
    if exp.get("oos") and not it.out_of_scope:
        fail.append("tidak terdeteksi di luar cakupan")
    if "cat" in exp and exp["cat"] not in it.categories:
        fail.append(f"kategori {exp['cat']} tidak terbaca")
    if "n" in exp and len(plan.items) != exp["n"]:
        fail.append(f"jumlah {len(plan.items)} != {exp['n']}")
    if "max_price" in exp and len(plan.items) and plan.items["Price"].max() > exp["max_price"]:
        fail.append(f"harga max {int(plan.items['Price'].max())} > {exp['max_price']}")
    if "emph" in exp and not exp["emph"] & set(it.emphasis):
        fail.append(f"penekanan {exp['emph']} tidak terbaca")
    if "last_cat" in exp and plan.items["Category"].iloc[-1] != exp["last_cat"]:
        fail.append(f"destinasi terakhir {plan.items['Category'].iloc[-1]} != {exp['last_cat']}")
    if "end_after" in exp and plan.items["End"].iloc[-1] < exp["end_after"]:
        fail.append(f"selesai {plan.items['End'].iloc[-1]} < {exp['end_after']}")
    if "interest" in exp:
        lab, k = exp["interest"]
        got = sum(lab in x for x in plan.items["Interests_Matched"]) if "Interests_Matched" in plan.items else 0
        if got < k:
            fail.append(f"minat {lab}: {got} destinasi < {k}")
    if "semantic_min" in exp:
        from src import semantic, trip as _trip
        if not semantic.available():
            fail.append("model embedding belum di-download (python -m scripts.download_model)")
        else:
            got = sum(_trip.SEMANTIC_LABEL in x for x in plan.items["Interests_Matched"])
            if got < exp["semantic_min"]:
                fail.append(f"destinasi mirip makna {got} < {exp['semantic_min']}")
    if exp.get("sunset_handled") and not (plan.items["Category"].iloc[-1] in ("Bahari", "Cagar Alam")
                                          or "sunset" in plan.missing_interests):
        fail.append("sunset tidak diganti pantai/alam dan tidak dilaporkan tidak tersedia")
    if "last_cat_in" in exp and plan.items["Category"].iloc[-1] not in exp["last_cat_in"]:
        fail.append(f"destinasi terakhir {plan.items['Category'].iloc[-1]} bukan {exp['last_cat_in']}")
    if "start" in exp and plan.items["Start"].iloc[0] != exp["start"]:
        fail.append(f"mulai {plan.items['Start'].iloc[0]} != {exp['start']}")
    if "missing" in exp and exp["missing"] not in plan.missing_interests:
        fail.append(f"minat {exp['missing']} seharusnya dilaporkan tidak tersedia")
    if exp.get("unsupported") and not it.unsupported:
        fail.append("permintaan di luar dataset tidak terdeteksi")
    if exp.get("hotels") and (plan.hotels is None or plan.hotels.empty):
        fail.append("hotel kosong")
    if plan.grounding and not plan.grounding.get("grounded", True):
        fail.append(f"halusinasi: {plan.grounding['destinasi_di_luar_konteks'][:3]}")
    return fail


def _table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="tanpa Groq (keyword parser + template)")
    ap.add_argument("--sleep", type=float, default=2.0, help="jeda antar skenario (rate limit Groq)")
    ap.add_argument("--only", nargs="*", help="jalankan id tertentu, mis. BB01 BB07")
    args = ap.parse_args()

    key = "" if args.offline else config.GROQ_API_KEY
    prep = prepare()
    clustered = cluster_destinations(prep.destinations, "per_kota", eps_method=config.CLUSTER_METHOD).df
    db = Database()
    print(f"Wilayah {config.REGION} | metode {config.CLUSTER_METHOD} | LLM {'groq' if key else 'offline'} "
          f"| DB {db.status}")

    rows = []
    for sid, prompt, exp in SCENARIOS[config.REGION]:
        if args.only and sid not in args.only:
            continue
        t0 = time.time()
        row = {"id": sid, "prompt": prompt}
        try:
            t_int = time.time()
            it = intent_mod.parse(prompt, api_key=key)
            if exp.get("priority"):
                from dataclasses import replace
                it = replace(it, priority=exp["priority"])
            row["intent_s"] = round(time.time() - t_int, 2)
            plan, alts = trip.run(clustered, it, api_key=key, hotels=prep.hotels)
            fail = _check(exp, it, plan)
            nar = plan.narrative if plan else None
            row.update({
                "intent_src": it.source, "kota": plan.city if plan else None,
                "di_luar_cakupan": it.out_of_scope, "kota_diminta": it.requested_place,
                "kategori": ",".join(it.categories), "penekanan": ",".join(it.emphasis),
                "minat": ",".join(it.interests), "prioritas": it.priority,
                "rute_km": round(float(plan.items["Leg_Km"].sum()), 2) if plan else None,
                "minat_terpenuhi": " | ".join(",".join(x) for x in plan.items["Interests_Matched"]) if plan else "",
                "minat_tidak_ada": ",".join(plan.missing_interests) if plan else "",
                "budget": it.budget_max, "n": len(plan.items) if plan else 0,
                "destinasi": " | ".join(plan.items["Place_Name"]) if plan else "",
                "nama_kembar": int(plan.items["Place_Name"].str.lower().duplicated().sum()) if plan else 0,
                "hotel": len(plan.hotels) if plan is not None and plan.hotels is not None else 0,
                "alternatif": ",".join(a.city for a in alts),
                "llm_mode": nar.mode if nar else None, "model": nar.model if nar else None,
                "groq_prompt_tok": nar.prompt_tokens if nar else None,
                "groq_completion_tok": nar.completion_tokens if nar else None,
                "llm_latency_s": nar.latency_s if nar else None,
                "tok_struktur": plan.tokens.get("structured") if plan else None,
                "tok_naive": plan.tokens.get("naive") if plan else None,
                "TRR_%": plan.tokens.get("reduction_%") if plan else None,
                "grounded": plan.grounding.get("grounded") if plan else None,
                "grounded_percobaan_1": plan.grounding.get("grounded_percobaan_pertama") if plan else None,
                "percobaan_llm": plan.grounding.get("percobaan_llm") if plan else None,
                "llm_error": (nar.error or "")[:120] if nar and getattr(nar, "error", None) else "",
                "hasil": "PASS" if not fail else "FAIL", "catatan": "; ".join(fail),
            })
            if plan is not None:
                try:
                    db.log_trip(it, plan, source="blackbox")
                except Exception as e:
                    row["catatan"] += f" (log DB gagal: {e})"
        except Exception as e:
            row.update({"hasil": "ERROR", "catatan": f"{type(e).__name__}: {e}"})
            traceback.print_exc()
        row["total_s"] = round(time.time() - t0, 2)
        rows.append(row)
        print(f"{sid} {row['hasil']:5} {row.get('kota')!s:10} {row['total_s']:>5}s  {prompt}"
              + (f"  -> {row['catatan']}" if row.get("catatan") else ""))
        if key and args.sleep:
            time.sleep(args.sleep)

    df = pd.DataFrame(rows)
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    stem = f"blackbox_{config.REGION}"
    df.to_csv(out / f"{stem}.csv", index=False)

    n_pass = int((df["hasil"] == "PASS").sum())
    groq = df[df.get("llm_mode", pd.Series(dtype=str)) == "groq"] if "llm_mode" in df else df.iloc[0:0]
    lines = [
        "# Black-box testing Mode Wisatawan", "",
        f"- Wilayah: {config.REGION_LABEL} | metode klaster: {config.CLUSTER_METHOD}",
        f"- Kriteria AHP aktif: {len(ahp.active_keys(clustered))} ({', '.join(ahp.active_keys(clustered))})",
        f"- Lulus: **{n_pass}/{len(df)}** skenario ({100 * n_pass / max(len(df), 1):.0f}%)",
    ]
    if len(groq):
        lines += [
            f"- Model LLM: {', '.join(groq['model'].dropna().unique())}",
            f"- Rata-rata token prompt aktual Groq: {groq['groq_prompt_tok'].mean():.0f} | "
            f"completion: {groq['groq_completion_tok'].mean():.0f}",
            f"- Rata-rata latency LLM narasi: {groq['llm_latency_s'].mean():.2f} s | "
            f"total per skenario: {groq['total_s'].mean():.2f} s",
        ]
    if "TRR_%" in df and df["TRR_%"].notna().any():
        lines.append(f"- Rata-rata Token Reduction Rate: {df['TRR_%'].mean():.2f}% "
                     f"(struktur {df['tok_struktur'].mean():.0f} vs naive {df['tok_naive'].mean():.0f} token)")
    if "grounded" in df:
        g = df["grounded"].dropna()
        lines.append(f"- Narasi grounded (tanpa destinasi di luar konteks): {int(g.sum())}/{len(g)}")
        if "grounded_percobaan_1" in df and df["grounded_percobaan_1"].notna().any():
            g1 = df["grounded_percobaan_1"].dropna().astype(bool)
            lines.append(f"- Grounded di percobaan pertama LLM: {int(g1.sum())}/{len(g1)} "
                         f"(sisanya dikoreksi lewat tulis ulang atau fallback template)")
    if "nama_kembar" in df:
        lines.append(f"- Skenario dengan nama destinasi kembar: {int((df['nama_kembar'] > 0).sum())}/{len(df)}")
    cols = [c for c in ["id", "prompt", "kota", "kategori", "penekanan", "n", "groq_prompt_tok",
                        "llm_latency_s", "TRR_%", "grounded", "hasil", "catatan"] if c in df]
    lines += ["", _table(df[cols])]
    (out / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[:9]))
    print(f"\nTersimpan: {out / stem}.csv dan .md")


if __name__ == "__main__":
    main()
