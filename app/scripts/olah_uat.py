"""Olah hasil UAT dari Google Form (Respons > Download .csv) menjadi tabel untuk BAB IV.

Judul pertanyaan di Form harus diawali kode: [R1]..[R7], [T1a]..[T6b], [K1], [F1]..[F16], [P1]..[P4], [S1]..[S10], [O1], [O2].
(Form v3: [R6] peran responden, [R7] perangkat, [F16] niat memakai lagi, [P1]..[P4] khusus praktisi.)
(Form v1: kendala memakai kode [T6] dan belum ada [T6a]/[F12]-[F14], tetap bisa diolah.)

Input : outputs/uat/uat_responses.csv  (atau --input path lain)
Output: outputs/uat/
  uat_01_profil_responden.csv     distribusi usia, frekuensi wisata, kota dikunjungi, sumber info
  uat_02_tugas.csv                tingkat keberhasilan tiap tugas + skor kepuasan tugas
  uat_03_kesesuaian_fungsi.csv    rata-rata, simpangan baku, % setuju, interpretasi F1-F10 dan F12-F14
  uat_04_sus_per_responden.csv    skor SUS tiap responden
  uat_05_sus_ringkasan.csv        rata-rata SUS, grade, acceptability
  uat_06_perbandingan.csv         distribusi F11 (vs Google/ChatGPT)
  uat_07_masukan.csv              jawaban terbuka T6, O1, O2
  uat_ringkasan.md                ringkasan siap salin ke BAB IV

Jalankan dari folder app/:  python -m scripts.olah_uat
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

OUT = config.OUTPUT_DIR / "uat"
TASKS = {"T1": "Cari rekomendasi wisata", "T2": "Cari wisata dengan batas budget",
         "T3": "Cari wisata di kota yang tidak tersedia", "T4": "Lihat detail itinerary",
         "T5": "Pilih rencana di kota lain", "T6": "Minat spesifik dan bahasa bebas"}
SUCCESS = ["Berhasil tanpa bantuan", "Berhasil dengan bantuan", "Tidak berhasil"]
# Sauro & Lewis (2016) curved grading scale untuk SUS
SUS_GRADE = [(84.1, "A+"), (80.8, "A"), (78.9, "A-"), (77.2, "B+"), (74.1, "B"), (72.6, "B-"), (71.1, "C+"),
             (65.0, "C"), (62.7, "C-"), (51.7, "D"), (0, "F")]


def interpret(mean: float) -> str:
    """Interval skala Likert 5 poin (panjang kelas 0,8)."""
    if mean > 4.2:
        return "Sangat Baik"
    if mean > 3.4:
        return "Baik"
    if mean > 2.6:
        return "Cukup"
    if mean > 1.8:
        return "Kurang"
    return "Sangat Kurang"


def sus_grade(score: float) -> str:
    return next(g for lim, g in SUS_GRADE if score >= lim)


def acceptability(score: float) -> str:  # Bangor, Kortum & Miller (2008)
    return "Acceptable" if score >= 70 else "Marginal" if score >= 50 else "Not Acceptable"


def load(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    codes = {}
    for c in df.columns:
        # kolom biasa "[F1] ..." atau kolom grid Google Form "Judul grid [[F1] ...]"
        m = re.search(r"\[([A-Za-z]\d+[ab]?)\]", str(c))
        if m and m.group(1).upper() not in codes:
            codes[m.group(1).upper()] = c
    missing = [f"S{i}" for i in range(1, 11) if f"S{i}" not in codes]
    if missing:
        raise SystemExit(f"Kolom SUS tidak ditemukan: {missing}. Pastikan judul pertanyaan diawali kode [S1] dst.")
    return df, codes


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(r"(\d)")[0], errors="coerce")


def multi_counts(series: pd.Series, n: int) -> pd.DataFrame:
    vals = series.dropna().astype(str).str.split(r",\s*(?![^()]*\))")  # pisah ", " kecuali di dalam kurung
    s = pd.Series([v.strip() for lst in vals for v in lst]).value_counts()
    return pd.DataFrame({"jawaban": s.index, "jumlah": s.values, "persen": (100 * s.values / n).round(1)})


def describe(series: pd.Series) -> dict:
    x = num(series).dropna()
    return {"n": len(x), "rata_rata": round(x.mean(), 2), "simpangan_baku": round(x.std(ddof=1), 2) if len(x) > 1 else 0,
            "setuju_%": round(100 * (x >= 4).mean(), 1), **{f"skor_{k}": int((x == k).sum()) for k in range(1, 6)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(OUT / "uat_responses.csv"))
    args = ap.parse_args()
    df, codes = load(Path(args.input))
    n = len(df)
    OUT.mkdir(parents=True, exist_ok=True)
    w = lambda d, name: d.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    md = ["# Hasil UAT", "", f"- Jumlah responden: **{n}**"]

    # 1. profil
    prof = []
    for code, label in [("R6", "Peran responden"), ("R7", "Perangkat"), ("R2", "Usia"), ("R3", "Frekuensi wisata per tahun"),
                        ("R4", "Kota yang pernah dikunjungi"), ("R5", "Sumber rekomendasi wisata")]:
        if code not in codes:
            continue
        col = df[codes[code]]
        t = multi_counts(col, n) if code in ("R4", "R5") else (
            col.value_counts().rename_axis("jawaban").reset_index(name="jumlah")
            .assign(persen=lambda x: (100 * x["jumlah"] / n).round(1)))
        prof.append(t.assign(pertanyaan=label)[["pertanyaan", "jawaban", "jumlah", "persen"]])
    if prof:
        w(pd.concat(prof, ignore_index=True), "uat_01_profil_responden.csv")

    # 2. tugas
    rows = []
    for t, label in TASKS.items():
        a, b = codes.get(f"{t}A"), codes.get(f"{t}B")
        if not a:
            continue
        vc = df[a].astype(str).str.strip().value_counts()
        ok_alone, ok_help, fail = (int(vc.get(s, 0)) for s in SUCCESS)
        row = {"tugas": t, "deskripsi": label, "berhasil_tanpa_bantuan": ok_alone, "berhasil_dengan_bantuan": ok_help,
               "tidak_berhasil": fail, "tingkat_keberhasilan_%": round(100 * (ok_alone + ok_help) / n, 1),
               "mandiri_%": round(100 * ok_alone / n, 1)}
        if b:
            d = describe(df[b])
            row.update({"kepuasan_rata2": d["rata_rata"], "kepuasan_sd": d["simpangan_baku"],
                        "interpretasi": interpret(d["rata_rata"])})
        rows.append(row)
    tasks = pd.DataFrame(rows)
    w(tasks, "uat_02_tugas.csv")
    if len(tasks):
        md += [f"- Rata-rata tingkat keberhasilan tugas: **{tasks['tingkat_keberhasilan_%'].mean():.1f}%** "
               f"(mandiri {tasks['mandiri_%'].mean():.1f}%)"]

    # 3. kesesuaian fungsi
    rows = []
    for i in [*range(1, 11), 12, 13, 14, 15, 16]:  # F11 = pertanyaan perbandingan (pilihan ganda), diolah terpisah
        c = codes.get(f"F{i}")
        if not c:
            continue
        d = describe(df[c])
        rows.append({"kode": f"F{i}", "pernyataan": re.sub(r"^\s*\[\w+\]\s*", "", c), **d,
                     "interpretasi": interpret(d["rata_rata"])})
    func = pd.DataFrame(rows)
    w(func, "uat_03_kesesuaian_fungsi.csv")
    if len(func):
        m = func["rata_rata"].mean()
        md += [f"- Rata-rata kesesuaian fungsi: **{m:.2f} / 5** ({interpret(m)})"]

    # 4-5. SUS
    S = pd.DataFrame({f"S{i}": num(df[codes[f"S{i}"]]) for i in range(1, 11)})
    contrib = sum((S[f"S{i}"] - 1) if i % 2 else (5 - S[f"S{i}"]) for i in range(1, 11))
    sus = pd.DataFrame({"responden": df[codes["R1"]] if "R1" in codes else [f"R{i + 1}" for i in range(n)],
                        **S.to_dict("series"), "skor_SUS": contrib * 2.5})
    sus["grade"] = sus["skor_SUS"].map(sus_grade)
    w(sus, "uat_04_sus_per_responden.csv")
    mean_sus = float(sus["skor_SUS"].mean())
    summ = pd.DataFrame([{"n": n, "rata_rata_SUS": round(mean_sus, 2), "simpangan_baku": round(sus["skor_SUS"].std(ddof=1), 2),
                          "min": sus["skor_SUS"].min(), "maks": sus["skor_SUS"].max(), "median": sus["skor_SUS"].median(),
                          "grade (Sauro & Lewis)": sus_grade(mean_sus), "acceptability (Bangor dkk.)": acceptability(mean_sus),
                          "di_atas_rata2_68_%": round(100 * (sus["skor_SUS"] >= 68).mean(), 1)}])
    if "R6" in codes:  # SUS per peran (praktisi vs pengguna umum)
        sus["peran"] = df[codes["R6"]].astype(str).str.strip()
        per = sus.groupby("peran")["skor_SUS"].agg(["count", "mean", "std"]).round(2).reset_index()
        per.columns = ["peran", "n", "rata_rata_SUS", "simpangan_baku"]
        w(per, "uat_05b_sus_per_peran.csv")
        md += ["- SUS per peran: " + ", ".join(f"{r.peran} {r.rata_rata_SUS:.1f} (n={r.n})" for r in per.itertuples())]
    w(summ, "uat_05_sus_ringkasan.csv")
    # 5c. penilaian khusus praktisi
    prow = []
    for i in (1, 2, 3):
        c = codes.get(f"P{i}")
        if c:
            d = describe(df[c])
            if d["n"]:
                prow.append({"kode": f"P{i}", "pernyataan": re.sub(r"^\s*\[\w+\]\s*", "", c), **d, "interpretasi": interpret(d["rata_rata"])})
    if prow:
        w(pd.DataFrame(prow), "uat_08_penilaian_praktisi.csv")
        md += [f"- Penilaian praktisi (P1-P3): rata-rata {pd.DataFrame(prow)['rata_rata'].mean():.2f} / 5"]
    md += [f"- Skor SUS: **{mean_sus:.1f}** (grade {sus_grade(mean_sus)}, {acceptability(mean_sus)}), "
           f"{summ['di_atas_rata2_68_%'][0]}% responden di atas rata-rata industri 68"]

    # 6. perbandingan
    if "F11" in codes:
        comp = df[codes["F11"]].value_counts().rename_axis("jawaban").reset_index(name="jumlah")
        comp["persen"] = (100 * comp["jumlah"] / n).round(1)
        w(comp, "uat_06_perbandingan.csv")
        better = comp[comp["jawaban"].str.contains("Lebih|lebih", na=False) & ~comp["jawaban"].str.contains("kurang", case=False)]
        md += [f"- Menilai sistem lebih membantu dibanding Google/ChatGPT: **{better['persen'].sum():.1f}%**"]

    # 7. masukan
    rows = []
    kendala = "K1" if "K1" in codes else "T6"  # form v1 memakai [T6] untuk kendala
    for code, label in [(kendala, "Kendala/error"), ("P4", "Masukan kriteria (praktisi)"), ("O1", "Fitur paling membantu"), ("O2", "Perlu diperbaiki")]:
        if code in codes:
            for who, ans in zip(sus["responden"], df[codes[code]]):
                if isinstance(ans, str) and ans.strip() and ans.strip() not in "-":
                    rows.append({"kategori": label, "responden": who, "jawaban": ans.strip()})
    w(pd.DataFrame(rows, columns=["kategori", "responden", "jawaban"]), "uat_07_masukan.csv")

    def tbl(d):
        try:
            return d.to_markdown(index=False)
        except ImportError:
            return "```\n" + d.to_string(index=False) + "\n```"

    md += ["", "## Tugas", "", tbl(tasks) if len(tasks) else "-", "", "## Kesesuaian fungsi", "",
           tbl(func[["kode", "pernyataan", "rata_rata", "simpangan_baku", "setuju_%", "interpretasi"]]) if len(func) else "-",
           "", "## SUS", "", tbl(summ), "",
           "Interpretasi Likert: 1,00-1,80 Sangat Kurang, 1,81-2,60 Kurang, 2,61-3,40 Cukup, 3,41-4,20 Baik, "
           "4,21-5,00 Sangat Baik. SUS: skor ganjil (x-1), genap (5-x), jumlah x 2,5."]
    (OUT / "uat_ringkasan.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(f"\nTersimpan di {OUT}")


if __name__ == "__main__":
    main()
