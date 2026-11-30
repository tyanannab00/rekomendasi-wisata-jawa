"""Orkestrator end-to-end: DBSCAN -> AHP -> Context -> LLM, plus perbandingan baseline."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import ahp, baseline, context_builder as cb, llm
from .geo import mean_pairwise_km


@dataclass
class Recommendation:
    city: str
    category: str | None
    preset: str
    ahp_result: ahp.AHPResult
    candidates: pd.DataFrame  # semua kandidat kota + skor AHP
    cluster_scores: pd.DataFrame
    chosen_cluster: str
    recs: pd.DataFrame  # sudah dalam urutan itinerary
    legs: list[float]
    structured_context: str
    naive_context: str
    llm_result: llm.LLMResult
    tokens: dict = field(default_factory=dict)
    grounding: dict = field(default_factory=dict)
    comparison: pd.DataFrame = field(default_factory=pd.DataFrame)
    rule_recs: pd.DataFrame = field(default_factory=pd.DataFrame)


def rank_clusters(scored: pd.DataFrame, n: int, category: str | None = None) -> pd.DataFrame:
    """Skor klaster = rata-rata top-n skor AHP x faktor cakupan.

    Tanpa preferensi : cakupan = min(ukuran, n) / n
    Dengan preferensi: 0,5 x cakupan + 0,5 x min(jumlah anggota sesuai kategori, n) / n
    supaya klaster yang isinya tidak sesuai preferensi user tidak terpilih.
    """
    rows = []
    for cid, g in scored[scored["Cluster"] != -1].groupby("Cluster_Id"):
        top = g.nlargest(n, "AHP_Score")
        coverage = min(len(g), n) / n
        match = int((g["Category_Match"] == 1).sum())
        factor = coverage if not category else 0.5 * coverage + 0.5 * min(match, n) / n
        rows.append({"Cluster_Id": cid, "ukuran": len(g), "kategori_cocok": match,
                     "rata2_top_n": round(top["AHP_Score"].mean(), 4), "cakupan": round(coverage, 3),
                     "faktor": round(factor, 3), "skor_klaster": round(top["AHP_Score"].mean() * factor, 4)})
    return pd.DataFrame(rows).sort_values("skor_klaster", ascending=False) if rows else pd.DataFrame()


def summarize(recs: pd.DataFrame, category: str | None, scored: pd.DataFrame) -> dict:
    if recs.empty:
        return {}
    ordered, legs = cb.itinerary_order(recs)
    ahp_scores = scored.loc[scored["Place_Id"].isin(recs["Place_Id"]), "AHP_Score"]
    return {
        "jumlah": len(recs),
        "rata2_jarak_antar_destinasi_km": round(mean_pairwise_km(recs["Lat"].values, recs["Long"].values), 2),
        "total_jarak_itinerary_km": round(sum(legs), 2),
        "rata2_skor_ahp": round(float(ahp_scores.mean()), 4),
        "kesesuaian_kategori_%": round(100 * float((recs["Category"] == category).mean()), 1) if category else 100.0,
        "rata2_rating": round(float(recs["Rating"].mean()), 3),
        "total_harga_rp": int(recs["Price"].sum()),
        "total_durasi_menit": int(recs["Time_Minutes"].sum()),
    }


def recommend(clustered: pd.DataFrame, city: str, category: str | None, n: int = 5,
              budget_max: int | None = None, cluster_choice: str = "auto",
              use_llm: bool = True, api_key: str | None = None) -> Recommendation:
    cand = clustered[clustered["City"] == city].copy()
    if budget_max is not None:
        cand = cand[cand["Price"] <= budget_max]
    scored, ahp_res, preset = ahp.score(cand, category)

    cl_rank = rank_clusters(scored, n, category)
    if cluster_choice != "auto" and cluster_choice in set(scored["Cluster_Id"]):
        chosen = cluster_choice
    elif not cl_rank.empty:
        chosen = cl_rank.iloc[0]["Cluster_Id"]
    else:
        chosen = "NOISE"
    pool = scored[scored["Cluster_Id"] == chosen] if chosen != "NOISE" else scored
    recs = pool.nlargest(n, "AHP_Score")
    ordered, legs = cb.itinerary_order(recs)

    cluster_members = scored[scored["Cluster_Id"] == chosen]
    cluster_info = {
        "id": chosen,
        "jumlah_anggota": int(len(cluster_members)),
        "pusat_lat": round(float(cluster_members["Lat"].mean()), 5) if len(cluster_members) else None,
        "pusat_long": round(float(cluster_members["Long"].mean()), 5) if len(cluster_members) else None,
    }
    structured = cb.build_structured_context(city, category, preset, ahp_res.cr, cluster_info, ordered, legs)
    naive = cb.build_naive_context(clustered)

    llm_res = llm.generate(structured, api_key=api_key if use_llm else "")
    t_struct = cb.count_tokens(cb.SYSTEM_PROMPT + cb.build_user_prompt(structured))
    t_naive = cb.count_tokens(cb.SYSTEM_PROMPT + cb.build_user_prompt(naive))
    tokens = {
        "tokenizer": cb.tokenizer_name(),
        "structured_prompt_tokens": t_struct,
        "naive_prompt_tokens": t_naive,
        "token_reduction_rate_%": round(100 * (t_naive - t_struct) / t_naive, 2),
        "groq_prompt_tokens_aktual": llm_res.prompt_tokens,
    }
    grounding = llm.grounding_check(llm_res.text, list(ordered["Place_Name"]), list(clustered["Place_Name"]))

    rule = baseline.rule_based(clustered, city, category, n, budget_max)
    comp = pd.DataFrame({
        "DBSCAN-AHP (usulan)": summarize(ordered, category, scored),
        "Rule-based statis": summarize(rule, category, scored),
    })
    overlap = len(set(ordered["Place_Id"]) & set(rule["Place_Id"]))
    comp.loc["irisan_dengan_rule_based"] = [overlap, overlap]

    return Recommendation(city=city, category=category, preset=preset, ahp_result=ahp_res,
                          candidates=scored, cluster_scores=cl_rank, chosen_cluster=chosen,
                          recs=ordered, legs=legs, structured_context=structured, naive_context=naive,
                          llm_result=llm_res, tokens=tokens, grounding=grounding,
                          comparison=comp, rule_recs=rule)
