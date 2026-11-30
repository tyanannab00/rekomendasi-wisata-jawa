"""Evaluasi metode retrieval (pencocokan keinginan user ke destinasi) untuk BAB IV.

Set uji: data_eval/retrieval_labels.csv, 16 prompt di 5 kota dengan daftar destinasi relevan (anotasi manual,
metode pooling: kandidat dari tiap metode digabung lalu dinilai relevan/tidak). Destinasi di luar daftar dianggap
tidak relevan.

Metode yang dibandingkan (semua hanya meranking destinasi di kota yang diminta):
  M1 kategori       : cocok kategori Kaggle (versi awal sistem)
  M2 kata kunci     : 0,5 kategori + 0,5 kata kunci minat spesifik (interests.py)
  M3 semantik       : cosine similarity embedding multilingual-e5-small (semantic.py)
  M4 hybrid a=...   : a x M2 + (1-a) x M3 (beberapa nilai a)

Metrik: Precision@5, nDCG@5, Recall@10, MRR. Output: outputs/eval_retrieval.csv dan .md

Jalankan dari folder app/ (butuh model embedding: python -m scripts.download_model):
    python -m scripts.eval_retrieval
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, interests as kwi, semantic
from src.data_prep import prepare
from src.intent import parse_keywords

LABELS = config.APP_DIR / "data_eval" / "retrieval_labels.csv"
ALPHAS = [0.3, 0.5, 0.7]


def scores_for(c: pd.DataFrame, prompt: str) -> dict[str, pd.Series]:
    it = parse_keywords(prompt, region="lima_kota")
    tie = 1e-4 * c["Rating"].fillna(0)  # pemecah seri yang sama untuk semua metode
    cat = c["Category"].isin(it.categories).astype(float) if it.categories else pd.Series(0.0, index=c.index)
    kw = kwi.match_columns(c, it.interests)["Keyword_Match"] if it.interests else pd.Series(0.0, index=c.index)
    m2 = 0.5 * cat + 0.5 * kw if it.categories else kw
    out = {"M1 kategori": cat + tie, "M2 kata kunci": m2 + tie}
    sims = semantic.similarity(c, prompt)
    if sims is not None:
        sem = semantic.relevance(sims)
        out["M3 semantik"] = sem + tie
        for a in ALPHAS:
            out[f"M4 hybrid a={a}"] = a * m2 + (1 - a) * sem + tie
    return out


def metrics(ranked: list[int], rel: set[int]) -> dict:
    gains = [1.0 if pid in rel else 0.0 for pid in ranked[:10]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains[:5]))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(5, len(rel))))
    first = next((i for i, pid in enumerate(ranked) if pid in rel), None)
    return {"P@5": sum(gains[:5]) / 5, "nDCG@5": dcg / idcg if idcg else 0.0,
            "R@10": sum(gains[:10]) / len(rel) if rel else 0.0, "MRR": 1 / (first + 1) if first is not None else 0.0}


def itinerary_eval(labels: pd.DataFrame) -> pd.DataFrame:
    """Presisi itinerary end-to-end (DBSCAN + AHP + penjadwalan): proporsi destinasi itinerary yang relevan.
    v1 = kategori saja (versi awal), v2 = + kata kunci minat, v3 = + semantik (hybrid),
    v4 = v3 dengan prioritas "paling sesuai" (tanpa batas klaster, pembanding gaya RAG)."""
    from dataclasses import replace

    from src import trip
    from src.clustering import cluster_destinations

    prep = prepare(region="lima_kota")
    clustered = cluster_destinations(prep.destinations, "per_kota", eps_method=config.CLUSTER_METHOD).df
    real_avail = semantic.available
    rows = []
    for _, q in labels.iterrows():
        rel = {int(x) for x in str(q["relevan_place_id"]).split(";") if x.strip()}
        it = parse_keywords(f"{q['query']} di {q['kota']}", region="lima_kota")
        variants = {"v1 kategori": (replace(it, interests=[]), False), "v2 kata kunci": (it, False),
                    "v3 hybrid": (it, True), "v4 hybrid, prioritas paling sesuai": (replace(it, priority="sesuai"), True)}
        for name, (iv, use_sem) in variants.items():
            semantic.available = real_avail if use_sem else (lambda: False)
            try:
                plan, _ = trip.run(clustered, iv, api_key="", hotels=None)
            finally:
                semantic.available = real_avail
            ids = plan.items["Place_Id"].astype(int).tolist() if plan is not None else []
            rows.append({"qid": q["qid"], "query": q["query"], "versi": name,
                         "presisi_itinerary": round(sum(i in rel for i in ids) / max(len(ids), 1), 3),
                         "relevan_masuk": sum(i in rel for i in ids), "n": len(ids),
                         "rute_km": round(float(plan.items["Leg_Km"].sum()), 2) if plan is not None else None,
                         "itinerary": " | ".join(plan.items["Place_Name"]) if plan is not None else ""})
    return pd.DataFrame(rows)


def main() -> None:
    labels = pd.read_csv(LABELS)
    d = prepare(region="lima_kota").destinations
    rows, tops = [], []
    for _, q in labels.iterrows():
        c = d[d["City"] == q["kota"]]
        rel = {int(x) for x in str(q["relevan_place_id"]).split(";") if x.strip()}
        prompt = f"{q['query']} di {q['kota']}"
        for name, s in scores_for(c, prompt).items():
            ranked = c.loc[s.sort_values(ascending=False).index, "Place_Id"].astype(int).tolist()
            rows.append({"qid": q["qid"], "kota": q["kota"], "query": q["query"], "metode": name,
                         **{k: round(v, 3) for k, v in metrics(ranked, rel).items()}})
            top5 = c.set_index("Place_Id").loc[ranked[:5], "Place_Name"].tolist()
            tops.append({"qid": q["qid"], "metode": name,
                         "top5": " | ".join(f"{'✓' if p in rel else '✗'} {n}" for p, n in zip(ranked[:5], top5))})
    df = pd.DataFrame(rows)
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    df.merge(pd.DataFrame(tops), on=["qid", "metode"]).to_csv(out / "eval_retrieval.csv", index=False,
                                                              encoding="utf-8-sig")
    summ = df.groupby("metode")[["P@5", "nDCG@5", "R@10", "MRR"]].mean().round(3).reset_index()
    per = df.pivot_table(index=["qid", "query"], columns="metode", values="P@5").round(2).reset_index()
    if not semantic.available():
        print("PERINGATAN: model embedding belum ada, M3/M4 dilewati. Jalankan: python -m scripts.download_model")

    def tbl(x):
        try:
            return x.to_markdown(index=False)
        except ImportError:
            return "```\n" + x.to_string(index=False) + "\n```"

    md = ["# Evaluasi retrieval", "", f"- {len(labels)} prompt, 5 kota, label relevansi manual (pooling)",
          "- Destinasi di luar daftar relevan dianggap tidak relevan", "", "## Rata-rata", "", tbl(summ),
          "", "## Precision@5 per prompt", "", tbl(per)]
    itin = itinerary_eval(labels)
    itin.to_csv(out / "eval_itinerary.csv", index=False, encoding="utf-8-sig")
    isum = itin.groupby("versi")[["presisi_itinerary", "rute_km"]].mean().round(3).reset_index()
    md += ["", "## Presisi itinerary end-to-end (proporsi destinasi itinerary yang relevan) dan panjang rute", "", tbl(isum),
           "", tbl(itin.pivot_table(index=["qid", "query"], columns="versi", values="presisi_itinerary").round(2)
                   .reset_index())]
    (out / "eval_retrieval.md").write_text("\n".join(md), encoding="utf-8")
    print(tbl(summ))
    print()
    print(tbl(isum))
    print(f"\nTersimpan: {out / 'eval_retrieval.csv'} dan .md")


if __name__ == "__main__":
    main()
