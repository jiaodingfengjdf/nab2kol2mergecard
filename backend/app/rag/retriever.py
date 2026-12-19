"""Three-Way Hybrid RAG Engine (SQL Exact Bucket + Fail-Streak Signature + Vector Cosine Top-K).

Generates deterministic 128-dim semantic + numerical state embeddings completely offline
(no external paid embedding call needed, compatible with both SQLite JSON/NumPy and pgvector).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional

import numpy as np

from app.db.database import get_conn
from app.engine.math_core import wald_wolfowitz_runs_test

EMBED_DIM = 128


def streak_to_bin(pre_fail_streak: int) -> str:
    if pre_fail_streak <= 0:
        return "0"
    if pre_fail_streak == 1:
        return "1"
    if pre_fail_streak == 2:
        return "2"
    if pre_fail_streak == 3:
        return "3"
    return "4+"


def encode_event_vector(
    text: str,
    main_rank: int = 2,
    sub_count: int = 1,
    pre_fail_streak: int = 0,
    outcome: Optional[str] = None,
) -> List[float]:
    """Encode structured game state + Chinese/English n-gram semantics into an L2-normalized 128-d vector."""
    vec = np.zeros(EMBED_DIM, dtype=np.float32)

    # First 16 dimensions encode structured OL2 breakthrough state features
    vec[0] = float(main_rank) / 7.0
    vec[1] = float(sub_count) / 31.0
    vec[2] = min(float(pre_fail_streak), 8.0) / 8.0
    if 2 <= main_rank <= 6:
        vec[2 + main_rank] = 1.5
    if pre_fail_streak >= 2:
        vec[10] = 1.2  # Pad window flag
    if outcome == "success":
        vec[11] = 0.6
    elif outcome == "fail":
        vec[12] = 0.6

    # Remaining 112 dimensions: character bigram + keyword feature hashing
    cleaned = re.sub(r"\s+", " ", (text or "").lower().strip())
    tokens = list(cleaned)
    ngrams = tokens + [cleaned[i : i + 2] for i in range(max(0, len(cleaned) - 1))]
    for tok in ngrams:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = 16 + (h % (EMBED_DIM - 16))
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return [round(float(x), 5) for x in vec]


def retrieve_hybrid_evidence(
    bucket: str,
    main_rank: int,
    sub_count: int,
    current_fail_streak: int,
    user_query: str = "",
    top_k: int = 6,
) -> Dict[str, Any]:
    """Execute 3-way Hybrid RAG retrieval before invoking DeepSeek or template explainer."""
    s_bin = streak_to_bin(current_fail_streak)
    query_text = f"{bucket} {main_rank}突+{sub_count}张1突 连黑{current_fail_streak}手 {user_query}"
    q_vec = np.array(
        encode_event_vector(query_text, main_rank=main_rank, sub_count=sub_count, pre_fail_streak=current_fail_streak),
        dtype=np.float32,
    )

    with get_conn() as conn:
        # 1. Exact Bucket Posterior
        post_row = conn.execute(
            "SELECT * FROM bucket_posteriors WHERE bucket = ?",
            (bucket,),
        ).fetchone()

        # 2. Conditional Streak Transition Row
        cond_row = conn.execute(
            "SELECT * FROM streak_transition_stats WHERE bucket = ? AND streak_bin = ?",
            (bucket, s_bin),
        ).fetchone()

        # Global same-streak-bin aggregation across all lucky buckets (useful when single bucket sample is small)
        global_streak_row = conn.execute(
            """
            SELECT SUM(trials_count) AS t_cnt, SUM(success_count) AS s_cnt
            FROM streak_transition_stats
            WHERE streak_bin = ?
            """,
            (s_bin,),
        ).fetchone()

        # 3. Recent global sequence for Runs Test & live streak detection
        recent_rows = conn.execute(
            """
            SELECT event_id, ts, player_name, bucket, main_rank, sub_count, outcome,
                   pre_fail_streak, official_prob, posterior_prob_at_time, card_delta,
                   contract_delta_wan, strategy_id, strategy_feedback, context_note,
                   context_summary, embedding_json
            FROM merge_events
            WHERE is_rolled_back = 0
            ORDER BY ts DESC, created_at DESC
            LIMIT 200
            """
        ).fetchall()

    outcomes_chronological = [r["outcome"] for r in reversed(recent_rows)]
    runs_stats = wald_wolfowitz_runs_test(outcomes_chronological)

    # Exact same-bucket recent events
    same_bucket_events = [r for r in recent_rows if r["bucket"] == bucket]
    same_streak_events = [
        r for r in recent_rows if streak_to_bin(int(r["pre_fail_streak"])) == s_bin
    ]

    # Vector cosine ranking over stored events
    scored_hits: List[Dict[str, Any]] = []
    for r in recent_rows:
        try:
            e_vec = np.array(json.loads(r["embedding_json"]), dtype=np.float32)
            sim = float(np.dot(q_vec, e_vec)) if len(e_vec) == EMBED_DIM else 0.0
        except Exception:
            sim = 0.0
        # Hybrid boost for exact bucket & matching fail-streak state
        if r["bucket"] == bucket:
            sim += 0.25
        if streak_to_bin(int(r["pre_fail_streak"])) == s_bin:
            sim += 0.15

        scored_hits.append(
            {
                "event_id": r["event_id"],
                "ts": r["ts"],
                "player_name": r["player_name"] or "未命名球员",
                "bucket": r["bucket"],
                "outcome": r["outcome"],
                "pre_fail_streak": int(r["pre_fail_streak"]),
                "card_delta": float(r["card_delta"]),
                "contract_delta_wan": float(r["contract_delta_wan"]),
                "strategy_id": r["strategy_id"],
                "context_note": r["context_note"] or "",
                "similarity_score": round(sim, 4),
            }
        )

    scored_hits.sort(key=lambda x: x["similarity_score"], reverse=True)
    top_hits = scored_hits[:top_k]

    bucket_summary = None
    if post_row:
        raw_t = int(post_row["raw_trials"])
        raw_s = int(post_row["raw_successes"])
        bucket_summary = {
            "bucket": bucket,
            "raw_trials": raw_t,
            "raw_successes": raw_s,
            "empirical_win_rate": round(raw_s / raw_t, 4) if raw_t > 0 else None,
            "effective_n": round(float(post_row["effective_n"]), 3),
            "sample_insufficient": float(post_row["effective_n"]) < 5.0,
            "official_p0": round(float(post_row["p0"]), 4),
            "calibrated_p_hat": round(float(post_row["p_hat"]), 4),
            "consecutive_fails_in_bucket": int(post_row["consecutive_fails"]),
            "drift_alert": bool(post_row["drift_alert"]),
        }

    g_trials = int(global_streak_row["t_cnt"] or 0) if global_streak_row else 0
    g_succ = int(global_streak_row["s_cnt"] or 0) if global_streak_row else 0

    conditional_streak_summary = {
        "current_pre_fail_streak": current_fail_streak,
        "streak_bin": s_bin,
        "bucket_streak_trials": int(cond_row["trials_count"]) if cond_row else 0,
        "bucket_streak_successes": int(cond_row["success_count"]) if cond_row else 0,
        "bucket_shrunk_conditional_prob": (
            round(float(cond_row["shrunk_prob"]), 4)
            if cond_row
            else (bucket_summary["official_p0"] if bucket_summary else None)
        ),
        "global_same_streak_trials": g_trials,
        "global_same_streak_win_rate": round(g_succ / g_trials, 4) if g_trials > 0 else None,
    }

    return {
        "total_db_events": len(recent_rows),
        "same_bucket_total_events": len(same_bucket_events),
        "same_streak_total_events": len(same_streak_events),
        "bucket_posterior_summary": bucket_summary,
        "conditional_streak_summary": conditional_streak_summary,
        "runs_test": runs_stats,
        "rag_records": top_hits,
        "notice": (
            "数据库暂无历史实盘样本，所有概率严格锚定官方基准表。"
            if len(recent_rows) == 0
            else f"已从本地实盘库检索 {len(top_hits)} 条最相似战绩（总库近 {len(recent_rows)} 手）。"
        ),
    }
