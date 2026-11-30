"""Persistence PostgreSQL (opsional). Kalau DATABASE_URL kosong / DB mati, aplikasi tetap jalan."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from . import config

try:
    from sqlalchemy import create_engine, text
except ImportError:
    create_engine = None

DDL = """
CREATE TABLE IF NOT EXISTS recommendation_logs (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL,
    city TEXT NOT NULL,
    category TEXT,
    n_recs INT,
    dbscan_mode TEXT,
    preset TEXT,
    consistency_ratio DOUBLE PRECISION,
    cluster_id TEXT,
    place_ids JSONB,
    llm_mode TEXT,
    llm_model TEXT,
    structured_tokens INT,
    naive_tokens INT,
    token_reduction_rate DOUBLE PRECISION,
    narrative TEXT
);
ALTER TABLE recommendation_logs ADD COLUMN IF NOT EXISTS prompt TEXT;
ALTER TABLE recommendation_logs ADD COLUMN IF NOT EXISTS region TEXT;
ALTER TABLE recommendation_logs ADD COLUMN IF NOT EXISTS emphasis TEXT;
ALTER TABLE recommendation_logs ADD COLUMN IF NOT EXISTS groq_prompt_tokens INT;
ALTER TABLE recommendation_logs ADD COLUMN IF NOT EXISTS groq_completion_tokens INT;
ALTER TABLE recommendation_logs ADD COLUMN IF NOT EXISTS latency_s DOUBLE PRECISION;
ALTER TABLE recommendation_logs ADD COLUMN IF NOT EXISTS grounded BOOLEAN;
ALTER TABLE recommendation_logs ADD COLUMN IF NOT EXISTS source TEXT;
"""


class Database:
    def __init__(self, url: str | None = None):
        self.url = url if url is not None else config.DATABASE_URL
        self.engine = None
        self.status = "nonaktif (DATABASE_URL kosong)"
        if self.url and create_engine:
            try:
                self.engine = create_engine(self.url, pool_pre_ping=True)
                with self.engine.begin() as conn:
                    conn.execute(text(DDL))
                self.status = "terhubung"
            except Exception as e:
                self.engine = None
                self.status = f"gagal konek: {type(e).__name__}"

    @property
    def ok(self) -> bool:
        return self.engine is not None

    def save_destinations(self, df: pd.DataFrame) -> None:
        """Simpan dataset bersih + hasil klaster (tabel destinations di-replace)."""
        if not self.ok:
            return
        cols = ["Place_Id", "Place_Name", "Category", "City", "Price", "Rating", "Time_Minutes", "Lat", "Long",
                "Rating_Count", "Cluster_Id", "Local_Density", "Dist_To_Center_Km"]
        out = df[[c for c in cols if c in df.columns]].copy()
        out.columns = [c.lower() for c in out.columns]
        out.to_sql("destinations", self.engine, if_exists="replace", index=False)

    def log_recommendation(self, rec, dbscan_mode: str) -> None:
        if not self.ok:
            return
        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO recommendation_logs (created_at, city, category, n_recs, dbscan_mode, preset,
                    consistency_ratio, cluster_id, place_ids, llm_mode, llm_model, structured_tokens,
                    naive_tokens, token_reduction_rate, narrative)
                VALUES (:ts, :city, :cat, :n, :mode, :preset, :cr, :cl, CAST(:ids AS JSONB), :lm, :model,
                    :st, :nt, :trr, :txt)
            """), {
                "ts": datetime.now(timezone.utc), "city": rec.city, "cat": rec.category, "n": len(rec.recs),
                "mode": dbscan_mode, "preset": rec.preset, "cr": float(rec.ahp_result.cr),
                "cl": rec.chosen_cluster, "ids": json.dumps([int(x) for x in rec.recs["Place_Id"]]),
                "lm": rec.llm_result.mode, "model": rec.llm_result.model,
                "st": rec.tokens["structured_prompt_tokens"], "nt": rec.tokens["naive_prompt_tokens"],
                "trr": rec.tokens["token_reduction_rate_%"], "txt": rec.llm_result.text,
            })

    def log_trip(self, intent, plan, source: str = "ui") -> None:
        """Log query Mode Wisatawan (prompt, hasil parsing intent, destinasi terpilih)."""
        if not self.ok:
            return
        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO recommendation_logs (created_at, city, category, n_recs, dbscan_mode, preset,
                    consistency_ratio, cluster_id, place_ids, llm_mode, llm_model, structured_tokens,
                    naive_tokens, token_reduction_rate, narrative, prompt, region, emphasis, groq_prompt_tokens,
                    groq_completion_tokens, latency_s, grounded, source)
                VALUES (:ts, :city, :cat, :n, :mode, :preset, :cr, :cl, CAST(:ids AS JSONB), :lm, :model,
                    :st, :nt, :trr, :txt, :prompt, :region, :emph, :gpt, :gct, :lat, :grd, :src)
            """), {
                "mode": config.CLUSTER_METHOD, "prompt": intent.raw, "region": config.REGION,
                "emph": ",".join(plan.emphasis) or None, "gpt": plan.narrative.prompt_tokens,
                "gct": plan.narrative.completion_tokens, "lat": plan.narrative.latency_s,
                "grd": bool(plan.grounding.get("grounded", True)), "src": source,
                "ts": datetime.now(timezone.utc), "city": plan.city, "cat": ",".join(plan.categories) or None,
                "n": len(plan.items), "preset": json.dumps(plan.presets, ensure_ascii=False),
                "cr": max(v[1] for v in plan.presets.values()), "cl": plan.cluster_id,
                "ids": json.dumps([int(x) for x in plan.items["Place_Id"]]),
                "lm": plan.narrative.mode, "model": plan.narrative.model,
                "st": plan.tokens["structured"], "nt": plan.tokens["naive"], "trr": plan.tokens["reduction_%"],
                "txt": plan.narrative.text,
            })

    def recent_logs(self, limit: int = 20) -> pd.DataFrame:
        if not self.ok:
            return pd.DataFrame()
        return pd.read_sql(text(f"SELECT id, created_at, city, category, preset, cluster_id, llm_mode, "
                                f"structured_tokens, naive_tokens, token_reduction_rate, groq_prompt_tokens, latency_s, source "
                                f"FROM recommendation_logs ORDER BY id DESC LIMIT {int(limit)}"), self.engine)
