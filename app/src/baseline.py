"""Baseline pembanding: sistem rule-based statis (filter kota + kategori, urut rating)."""
from __future__ import annotations

import pandas as pd


def rule_based(df: pd.DataFrame, city: str, category: str | None, n: int,
               budget_max: int | None = None) -> pd.DataFrame:
    cand = df[df["City"] == city]
    if category:
        cand = cand[cand["Category"] == category]
    if budget_max is not None:
        cand = cand[cand["Price"] <= budget_max]
    return cand.sort_values(["Rating", "Rating_Count"], ascending=False).head(n)
