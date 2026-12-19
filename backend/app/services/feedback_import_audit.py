"""Self-Evolving Bayesian Feedback, Idempotent CSV/JSON Batch Import with Rollback, and RBAC Audit.

Strictly implements PRD V3.0 Sections 6, 7, 8:
- Empirical Bayes Beta-Binomial with forgetting factor gamma=0.99, prior strength n0=20
- Single-step probability shift clamp <= +/-0.5 percentage points (0.005)
- Tail deviation alert when (1 - p0)^consecutive_fails < 0.05 + Page's CUSUM drift monitor
- Strategy reliability update: score * (1 - eta) on logic_suspect, score * (1 + eta) on logic_ok;
  when score < 0.70, ONLY annotate '近期反馈不佳，仅供参照', never reorder or hide strategies!
- CSV/JSON precheck, SHA-256 idempotent deduplication, chronological replay, and 1-click batch rollback
- Field-level RBAC: player role physically strips alpha, beta, exact_w, exact_score from API responses!
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.config import load_rules
from app.engine.next_attempt import compare, timestamp as parse_attempt_time
from app.db.database import all_legal_buckets, get_conn, utc_now_iso
from app.engine.math_core import compute_starred_lucky_prob, equiv_to_card_state, wald_wolfowitz_runs_test, rank_star_to_equiv
from app.rag.retriever import encode_event_vector, streak_to_bin


def compute_idempotent_event_id(
    record_id: Optional[str],
    timestamp: str,
    bucket: str,
    outcome: str,
    strategy_id: Optional[str] = None,
) -> str:
    if record_id and str(record_id).strip():
        return str(record_id).strip()
    raw = f"{timestamp.strip()}|{bucket.strip()}|{outcome.strip()}|{(strategy_id or 'one_shot').strip()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
    return f"evt_{digest}"


def get_current_global_fail_streak(conn) -> Tuple[int, str]:
    rows = conn.execute(
        """
        SELECT outcome FROM merge_events
        WHERE is_rolled_back = 0
        ORDER BY ts DESC, created_at DESC, rowid DESC
        LIMIT 15
        """
    ).fetchall()
    streak = 0
    for r in rows:
        if r["outcome"] == "fail":
            streak += 1
        else:
            break
    seq = "-".join("S" if r["outcome"] == "success" else "F" for r in reversed(rows[:5]))
    return streak, seq


def get_all_prob_lookup(conn=None) -> Dict[str, float]:
    def _read(c) -> Dict[str, float]:
        rows = c.execute("SELECT bucket, p0, p_hat, effective_n FROM bucket_posteriors").fetchall()
        out: Dict[str, float] = {}
        for r in rows:
            # Use p_hat when effective_n >= 5, else anchor near p0 (p_hat already shrunk & clamped)
            out[r["bucket"]] = float(r["p_hat"])
        return out

    if conn is not None:
        return _read(conn)
    with get_conn() as c:
        return _read(c)


def get_reliability_map(conn=None) -> Dict[str, Dict[str, Any]]:
    def _read(c) -> Dict[str, Dict[str, Any]]:
        rows = c.execute("SELECT * FROM strategy_reliability").fetchall()
        return {r["strategy_id"]: dict(r) for r in rows}

    if conn is not None:
        return _read(conn)
    with get_conn() as c:
        return _read(c)




def _parse_starred_label_to_equiv(part: str) -> int:
    s = part.strip()
    m = re.match(r"^([1-6])\s*[突图](?:\s*([0-3])\s*星)?$", s)
    if m:
        return rank_star_to_equiv(int(m.group(1)), int(m.group(2) or 0))
    if s.isdigit():
        return int(s)
    return 0


def _resolve_or_seed_bucket(conn, bucket: str, event_data: Dict[str, Any], rules: Dict[str, Any]) -> Dict[str, Any]:
    legal_buckets = all_legal_buckets(rules)
    if bucket in legal_buckets:
        return legal_buckets[bucket]

    main_eq = int(event_data.get("main_equiv") or 0)
    sub_eq = int(event_data.get("sub_equiv") or 0)
    if (main_eq == 0 or sub_eq == 0) and "+" in str(bucket):
        left, right = str(bucket).split("+", 1)
        main_eq = main_eq or _parse_starred_label_to_equiv(left)
        sub_eq = sub_eq or _parse_starred_label_to_equiv(right)

    if main_eq >= 2 and main_eq < 64 and sub_eq >= 1:
        st = equiv_to_card_state(main_eq)
        gap = st["gap_to_next_rank"]
        if sub_eq < gap:
            if main_eq == rank_star_to_equiv(st["rank"]):
                return legal_buckets[f"{st['rank']}+{sub_eq}"]
            p0 = compute_starred_lucky_prob(main_eq, sub_eq)
            b_key = f"{st['label']}+{equiv_to_card_state(sub_eq)['label']}"
            n0 = float(rules.get("bayesian_defaults", {}).get("n0", 20.0))
            gamma = float(rules.get("bayesian_defaults", {}).get("gamma", 0.99))
            now = utc_now_iso()
            conn.execute(
                """
                INSERT OR IGNORE INTO bucket_posteriors
                (bucket, main_rank, sub_count, rule_version, p0, n0, gamma, alpha, beta,
                 raw_trials, raw_successes, effective_n, shrinkage_w, p_hat,
                 consecutive_fails, cusum_pos, cusum_neg, drift_alert, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0.0, 0.0, ?, 0, 0.0, 0.0, 0, ?)
                """,
                (b_key, st["rank"], sub_eq, rules["version"], p0, n0, gamma, p0 * n0, (1.0 - p0) * n0, p0, now),
            )
            return {
                "bucket": b_key,
                "main_rank": st["rank"],
                "sub_count": sub_eq,
                "target_rank": st["rank"] + 1,
                "gap_equiv": gap,
                "p0": p0,
            }
    raise ValueError(f"非法幸运突破组合桶 '{bucket}'。")


def _apply_single_event_in_tx(
    conn,
    event_data: Dict[str, Any],
    rules: Dict[str, Any],
    replay_context=None,
) -> Dict[str, Any]:
    """Core atomic self-evolution step executed inside a DB transaction."""
    b_meta = _resolve_or_seed_bucket(conn, event_data["bucket"], event_data, rules)
    bucket = b_meta["bucket"]
    event_data["bucket"] = bucket
    main_rank = b_meta["main_rank"]
    sub_count = b_meta["sub_count"]
    target_rank = b_meta["target_rank"]
    p0 = b_meta["p0"]

    outcome = event_data["outcome"]
    y = 1.0 if outcome == "success" else 0.0
    now = utc_now_iso()

    pre_fail_streak, recent_seq = replay_context or get_current_global_fail_streak(conn)

    post = conn.execute(
        "SELECT * FROM bucket_posteriors WHERE bucket = ?",
        (bucket,),
    ).fetchone()

    n0 = float(post["n0"])
    gamma = float(post["gamma"])
    alpha_prev = float(post["alpha"])
    beta_prev = float(post["beta"])
    p_hat_prev = float(post["p_hat"])
    bucket_fail_streak_prev = int(post["consecutive_fails"])

    alpha0 = p0 * n0
    beta0 = (1.0 - p0) * n0

    # Exponential forgetting towards prior + new observation
    alpha_new = gamma * (alpha_prev - alpha0) + alpha0 + y
    beta_new = gamma * (beta_prev - beta0) + beta0 + (1.0 - y)
    eff_n = max(0.0, (alpha_new - alpha0) + (beta_new - beta0))
    w = eff_n / (eff_n + n0) if (eff_n + n0) > 0 else 0.0
    posterior_mean = alpha_new / (alpha_new + beta_new)
    raw_blended = w * posterior_mean + (1.0 - w) * p0

    # Anti-overfitting single-step clamp: max +/- 0.5 percentage points (0.005) per single event!
    clamp_pp = float(rules.get("bayesian_defaults", {}).get("single_step_clamp_pp", 0.005))
    delta = max(-clamp_pp, min(clamp_pp, raw_blended - p_hat_prev))
    p_hat_new = round(max(0.005, min(float(rules["max_lucky_cap"]), p_hat_prev + delta)), 6)

    new_consec_fails = 0 if outcome == "success" else (bucket_fail_streak_prev + 1)

    # Page's CUSUM + 5% consecutive failure tail alert (no auto-retuning of official formula!)
    slack = 0.03
    cusum_pos = max(0.0, float(post["cusum_pos"]) + (p0 - y - slack))
    cusum_neg = max(0.0, float(post["cusum_neg"]) + (y - p0 - slack))
    tail_prob = ((1.0 - p0) ** new_consec_fails) if new_consec_fails > 0 else 1.0
    tail_thresh = float(rules.get("bayesian_defaults", {}).get("tail_alert_prob", 0.05))
    drift_alert = 1 if (tail_prob < tail_thresh or cusum_pos > 2.8) else 0

    conn.execute(
        """
        UPDATE bucket_posteriors
        SET alpha = ?, beta = ?,
            raw_trials = raw_trials + 1,
            raw_successes = raw_successes + ?,
            effective_n = ?, shrinkage_w = ?, p_hat = ?,
            consecutive_fails = ?, cusum_pos = ?, cusum_neg = ?,
            drift_alert = ?, updated_at = ?
        WHERE bucket = ?
        """,
        (
            alpha_new,
            beta_new,
            1 if outcome == "success" else 0,
            eff_n,
            w,
            p_hat_new,
            new_consec_fails,
            cusum_pos,
            cusum_neg,
            drift_alert,
            now,
            bucket,
        ),
    )

    # Update First-Order Conditional Markov Streak Table
    s_bin = streak_to_bin(pre_fail_streak)
    st_row = conn.execute(
        "SELECT * FROM streak_transition_stats WHERE bucket = ? AND streak_bin = ?",
        (bucket, s_bin),
    ).fetchone()
    t_cnt = (int(st_row["trials_count"]) if st_row else 0) + 1
    s_cnt = (int(st_row["success_count"]) if st_row else 0) + (1 if outcome == "success" else 0)
    emp_rate = s_cnt / t_cnt
    # Shrink conditional probability with pseudo-count 6 towards p0
    cond_shrunk = (p0 * 6.0 + s_cnt) / (6.0 + t_cnt)
    conn.execute(
        """
        INSERT INTO streak_transition_stats
        (bucket, streak_bin, trials_count, success_count, empirical_rate, shrunk_prob, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(bucket, streak_bin) DO UPDATE SET
            trials_count = excluded.trials_count,
            success_count = excluded.success_count,
            empirical_rate = excluded.empirical_rate,
            shrunk_prob = excluded.shrunk_prob,
            updated_at = excluded.updated_at
        """,
        (bucket, s_bin, t_cnt, s_cnt, emp_rate, cond_shrunk, now),
    )

    # Update Strategy Reliability if strategy_feedback provided
    strategy_id = event_data.get("strategy_id") or "one_shot"
    s_fb = event_data.get("strategy_feedback")
    if s_fb in ("logic_ok", "logic_suspect", "luck_only"):
        rel = conn.execute(
            "SELECT * FROM strategy_reliability WHERE strategy_id = ?",
            (strategy_id,),
        ).fetchone()
        if rel:
            eta = float(rel["eta"])
            score = float(rel["score"])
            pos_c = int(rel["positive_count"])
            neg_c = int(rel["negative_count"])
            neu_c = int(rel["neutral_count"])
            if s_fb == "logic_suspect":
                score = max(0.20, round(score * (1.0 - eta), 4))
                neg_c += 1
            elif s_fb == "logic_ok":
                score = min(1.50, round(score * (1.0 + eta), 4))
                pos_c += 1
            else:
                neu_c += 1
            conn.execute(
                """
                UPDATE strategy_reliability
                SET score = ?, positive_count = ?, negative_count = ?, neutral_count = ?, updated_at = ?
                WHERE strategy_id = ?
                """,
                (score, pos_c, neg_c, neu_c, now, strategy_id),
            )

    full_need = int(b_meta.get("gap_equiv") or (2 ** (main_rank - 1)))
    card_delta = float(full_need - sub_count) if outcome == "success" else float(-sub_count)
    p1_wan = float(event_data.get("p1_wan") or 0.0)
    spread_wan = float(event_data.get("spread_wan") or 0.0)
    contract_delta = (spread_wan - sub_count * p1_wan) if outcome == "success" else (-sub_count * p1_wan)

    player_name = event_data.get("player_name") or "通用球员卡"
    note = event_data.get("note") or ""
    summary = (
        f"[{event_data['ts']}] {player_name} 组合桶 {bucket} "
        f"({'成了' if outcome == 'success' else '炸了'}) | 前置连黑 {pre_fail_streak} 手 | "
        f"策略 {strategy_id} | 卡数变动 {card_delta:+.0f} 张 | {note}"
    )
    emb = encode_event_vector(
        summary,
        main_rank=main_rank,
        sub_count=sub_count,
        pre_fail_streak=pre_fail_streak,
        outcome=outcome,
    )

    if replay_context is not None:
        conn.execute(
            """UPDATE merge_events SET pre_fail_streak=?, bucket_fail_streak=?,
               recent_window_seq=?, context_summary=?, embedding_json=? WHERE event_id=?""",
            (pre_fail_streak, bucket_fail_streak_prev, recent_seq, summary,
             json.dumps(emb), event_data["event_id"]),
        )
        return {}

    conn.execute(
        """
        INSERT INTO merge_events
        (event_id, ts, card_id, player_name, bucket, main_rank, sub_count, target_rank,
         outcome, pre_fail_streak, bucket_fail_streak, recent_window_seq,
         official_prob, posterior_prob_at_time, card_delta, contract_delta_wan,
         strategy_id, strategy_feedback, rule_version, is_inferred, source, batch_id,
         is_rolled_back, context_note, context_summary, embedding_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
        """,
        (
            event_data["event_id"],
            event_data["ts"],
            event_data.get("card_id"),
            player_name,
            bucket,
            main_rank,
            sub_count,
            target_rank,
            outcome,
            pre_fail_streak,
            bucket_fail_streak_prev,
            recent_seq,
            p0,
            float(event_data.get("prediction") or p_hat_prev),
            card_delta,
            round(contract_delta, 2),
            strategy_id,
            s_fb,
            event_data["rule_version"],
            1 if event_data.get("is_inferred") else 0,
            event_data.get("source") or "manual",
            event_data.get("batch_id"),
            note,
            summary,
            json.dumps(emb),
            now,
        ),
    )

    price = event_data.get("unit_price")
    if price is not None:
        conn.execute("INSERT INTO event_valuations(event_id,unit_price) VALUES (?,?)",
                     (event_data["event_id"], price))

    return {
        "event_id": event_data["event_id"],
        "unit_price": price,
        "net_contract": int(card_delta) * price if price is not None else None,
        "bucket": bucket,
        "outcome": outcome,
        "p0": p0,
        "p_hat_before": round(p_hat_prev, 4),
        "p_hat_after": round(p_hat_new, 4),
        "effective_n": round(eff_n, 3),
        "shrinkage_w": round(w, 4),
        "sample_insufficient": eff_n < 5.0,
        "consecutive_fails": new_consec_fails,
        "drift_alert": bool(drift_alert),
        "drift_message": (
            "近期结果与官方模型偏差较大，可能源于小样本波动或环境漂移，建议维持或降低仓位。"
            if drift_alert
            else None
        ),
    }


def record_single_feedback(payload: Dict[str, Any], actor_role: str = "player") -> Dict[str, Any]:
    rules = load_rules()
    legal = all_legal_buckets(rules)
    bucket = str(payload.get("combination_bucket") or payload.get("bucket") or "").strip()
    has_starred_eq = bool(payload.get("main_equiv") and payload.get("sub_equiv"))
    parts = bucket.split("+")
    has_starred_label = len(parts) == 2 and all(
        re.fullmatch(r"[1-6][突图](?:[0-3]星)?", part.strip()) for part in parts
    )
    if bucket not in legal and not has_starred_eq and not has_starred_label:
        raise ValueError(f"非法幸运突破组合桶 '{bucket}'。")

    outcome = str(payload.get("outcome") or "").strip().lower()
    if outcome not in ("success", "fail"):
        raise ValueError("outcome 必须为 'success' 或 'fail'。")

    ts = payload.get("timestamp") or datetime.now().astimezone().isoformat(timespec="milliseconds")
    parsed = parse_attempt_time(ts)
    if parsed is None:
        raise ValueError("请提供包含日期和时分的合卡时间。")
    ts = parsed.astimezone(timezone.utc).isoformat(timespec="milliseconds")
    event_id = payload.get("record_id") or f"evt_{uuid.uuid4().hex[:16]}"
    rule_ver = payload.get("rule_version") or rules["version"]

    with get_conn() as conn:
        exists = conn.execute(
            "SELECT 1 FROM merge_events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        if exists:
            raise ValueError(f"幂等冲突：记录 {event_id} 已存在，不重复计入。")

        res = _apply_single_event_in_tx(
            conn,
            {
                "event_id": event_id,
                "ts": ts,
                "card_id": payload.get("card_id"),
                "player_name": payload.get("player_name"),
                "bucket": bucket,
                "main_equiv": payload.get("main_equiv"),
                "sub_equiv": payload.get("sub_equiv"),
                "outcome": outcome,
                "strategy_id": payload.get("strategy_id") or "one_shot",
                "strategy_feedback": payload.get("strategy_feedback"),
                "prediction": payload.get("prediction"),
                "rule_version": rule_ver,
                "source": payload.get("source") or "manual",
                "note": payload.get("note") or "",
                "unit_price": payload.get("unit_price"),
                "p1_wan": payload.get("p1_wan") or 0.0,
                "spread_wan": payload.get("spread_wan") or 0.0,
            },
            rules,
        )

        conn.execute(
            """
            INSERT INTO audit_logs (ts, actor_role, action, target, before_json, after_json)
            VALUES (?, ?, 'single_feedback', ?, ?, ?)
            """,
            (
                utc_now_iso(),
                actor_role,
                res["bucket"],
                json.dumps({"p_hat": res["p_hat_before"]}),
                json.dumps(res, ensure_ascii=False),
            ),
        )

    return sanitize_for_role(res, actor_role)


# ---------------------------------------------------------------------------
# Batch CSV / JSON Precheck, Idempotent Commit & One-Click Rollback
# ---------------------------------------------------------------------------

def _normalize_bucket_alias(raw_b: str) -> str:
    b = (raw_b or "").strip()
    # Support PRD example alias '6+5(31)' -> '6+31'
    if "(" in b and ")" in b and "+" in b:
        prefix = b.split("+")[0].strip()
        inside = b.split("(")[1].split(")")[0].strip()
        if prefix.isdigit() and inside.isdigit():
            return f"{prefix}+{inside}"
    return b


def parse_batch_records(raw_content: str, fmt: str = "auto") -> List[Dict[str, Any]]:
    text = (raw_content or "").strip()
    if not text:
        return []
    if fmt == "json" or (fmt == "auto" and text.startswith("[") or text.startswith("{")):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return list(parsed.get("records") or [])
        return list(parsed)

    reader = csv.DictReader(io.StringIO(text))
    return [dict(row) for row in reader]


def precheck_batch_import(
    raw_content: str,
    fmt: str = "auto",
    filename: str = "manual_paste",
) -> Dict[str, Any]:
    rules = load_rules()
    legal = all_legal_buckets(rules)
    rows = parse_batch_records(raw_content, fmt=fmt)

    with get_conn() as conn:
        existing_ids = {
            r["event_id"]
            for r in conn.execute(
                "SELECT event_id FROM merge_events"
            ).fetchall()
        }
        current_posteriors = {
            r["bucket"]: dict(r)
            for r in conn.execute("SELECT * FROM bucket_posteriors").fetchall()
        }

    seen_in_batch = set()
    valid_records: List[Dict[str, Any]] = []
    duplicate_records: List[Dict[str, Any]] = []
    invalid_records: List[Dict[str, Any]] = []
    bucket_delta_counts: Dict[str, int] = {}
    bucket_fail_runs: Dict[str, int] = {}
    rule_ver_dist: Dict[str, int] = {}

    for idx, r in enumerate(rows, start=1):
        ts = str(r.get("timestamp") or "").strip()
        raw_bucket = _normalize_bucket_alias(str(r.get("bucket") or r.get("combination_bucket") or ""))
        outcome = str(r.get("outcome") or "").strip().lower()
        strat_id = str(r.get("strategy_id") or "one_shot").strip() or "one_shot"
        strat_fb = r.get("strategy_feedback")
        if isinstance(strat_fb, str):
            strat_fb = strat_fb.strip() or None
            if strat_fb == "null":
                strat_fb = None

        # Validate timestamp ISO8601
        if not ts:
            invalid_records.append({"row": idx, "reason": "缺少必填 timestamp", "raw": r})
            continue
        try:
            datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except Exception:
            invalid_records.append({"row": idx, "reason": f"timestamp 非合法 ISO8601: {ts}", "raw": r})
            continue

        if raw_bucket not in legal:
            invalid_records.append({"row": idx, "reason": f"非法组合桶 bucket: {raw_bucket}", "raw": r})
            continue

        if outcome not in ("success", "fail"):
            invalid_records.append({"row": idx, "reason": f"非法 outcome: {outcome}", "raw": r})
            continue

        if strat_fb not in (None, "logic_ok", "logic_suspect", "luck_only"):
            invalid_records.append({"row": idx, "reason": f"非法 strategy_feedback: {strat_fb}", "raw": r})
            continue

        eid = compute_idempotent_event_id(r.get("record_id"), ts, raw_bucket, outcome, strat_id)
        if eid in existing_ids or eid in seen_in_batch:
            duplicate_records.append({"row": idx, "event_id": eid, "bucket": raw_bucket})
            continue

        seen_in_batch.add(eid)
        is_inferred = False
        r_ver = str(r.get("rule_version") or "").strip()
        if not r_ver:
            r_ver = f"{rules['version']}(推定)"
            is_inferred = True
        rule_ver_dist[r_ver] = rule_ver_dist.get(r_ver, 0) + 1

        pred_raw = r.get("prediction")
        if pred_raw in (None, "", "null"):
            pred_val = legal[raw_bucket]["p0"]
            is_inferred = True
        else:
            try:
                pred_val = float(pred_raw)
            except Exception:
                pred_val = legal[raw_bucket]["p0"]
                is_inferred = True

        valid_records.append(
            {
                "event_id": eid,
                "ts": ts,
                "bucket": raw_bucket,
                "outcome": outcome,
                "strategy_id": strat_id if strat_id in ("one_shot", "split", "pad_then_main", "bold_all_in") else "one_shot",
                "strategy_feedback": strat_fb,
                "prediction": pred_val,
                "rule_version": r_ver,
                "is_inferred": is_inferred,
                "note": str(r.get("note") or ""),
                "player_name": str(r.get("player_name") or "批量导入记录"),
                "source": "batch_import",
            }
        )
        bucket_delta_counts[raw_bucket] = bucket_delta_counts.get(raw_bucket, 0) + 1

    # Sort valid chronologically for accurate streak & tail detection
    valid_records.sort(key=lambda x: parse_attempt_time(x["ts"]) or datetime.min.replace(tzinfo=timezone.utc))
    will_trigger_drift_buckets: List[str] = []
    for rec in valid_records:
        b = rec["bucket"]
        cur = bucket_fail_runs.get(b, int(current_posteriors[b]["consecutive_fails"]))
        cur = 0 if rec["outcome"] == "success" else (cur + 1)
        bucket_fail_runs[b] = cur
        p0 = legal[b]["p0"]
        if cur > 0 and ((1.0 - p0) ** cur) < 0.05 and b not in will_trigger_drift_buckets:
            will_trigger_drift_buckets.append(b)

    affected_summary = []
    for b, add_n in bucket_delta_counts.items():
        before_n = int(current_posteriors[b]["raw_trials"])
        affected_summary.append(
            {
                "bucket": b,
                "before_trials": before_n,
                "added_trials": add_n,
                "after_trials": before_n + add_n,
            }
        )

    return {
        "filename": filename,
        "total_rows": len(rows),
        "valid_count": len(valid_records),
        "duplicate_count": len(duplicate_records),
        "invalid_count": len(invalid_records),
        "affected_buckets": affected_summary,
        "rule_version_distribution": rule_ver_dist,
        "will_trigger_drift_alert": len(will_trigger_drift_buckets) > 0,
        "drift_buckets": will_trigger_drift_buckets,
        "invalid_details": invalid_records[:20],
        "duplicate_details": duplicate_records[:20],
        "valid_records_ready": valid_records,
        "fixed_notice": "导入只增加统计证据，不改变官方概率公式。",
    }


def commit_batch_import(
    raw_content: str,
    fmt: str = "auto",
    filename: str = "batch_import.csv",
    batch_id: Optional[str] = None,
    actor_role: str = "player",
) -> Dict[str, Any]:
    rules = load_rules()
    pre = precheck_batch_import(raw_content, fmt=fmt, filename=filename)
    valid_records = pre.pop("valid_records_ready")
    b_id = batch_id or f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    now = utc_now_iso()

    with get_conn() as conn:
        # Take full state snapshot BEFORE applying batch for 1-click lossless rollback!
        pre_snapshot = {
            "bucket_posteriors": [
                dict(r) for r in conn.execute("SELECT * FROM bucket_posteriors").fetchall()
            ],
            "streak_transition_stats": [
                dict(r) for r in conn.execute("SELECT * FROM streak_transition_stats").fetchall()
            ],
            "strategy_reliability": [
                dict(r) for r in conn.execute("SELECT * FROM strategy_reliability").fetchall()
            ],
        }

        bucket_changes: Dict[str, Dict[str, Any]] = {}
        drift_triggered: List[str] = []
        for rec in valid_records:
            rec["batch_id"] = b_id
            b = rec["bucket"]
            if b not in bucket_changes:
                row_before = conn.execute(
                    "SELECT raw_trials, shrinkage_w, p_hat FROM bucket_posteriors WHERE bucket = ?",
                    (b,),
                ).fetchone()
                bucket_changes[b] = {
                    "bucket": b,
                    "before_trials": int(row_before["raw_trials"]),
                    "before_w_tier": _w_to_tier(float(row_before["shrinkage_w"])),
                    "before_w": round(float(row_before["shrinkage_w"]), 4),
                    "before_p_hat": round(float(row_before["p_hat"]), 4),
                }

            step_res = _apply_single_event_in_tx(conn, rec, rules)
            bucket_changes[b]["after_trials"] = bucket_changes[b].get("before_trials", 0) + 1
            bucket_changes[b]["after_w_tier"] = _w_to_tier(step_res["shrinkage_w"])
            bucket_changes[b]["after_w"] = step_res["shrinkage_w"]
            bucket_changes[b]["after_p_hat"] = step_res["p_hat_after"]
            if step_res["drift_alert"] and b not in drift_triggered:
                drift_triggered.append(b)

        # Refresh exact final raw_trials for affected buckets
        for b in bucket_changes:
            rf = conn.execute(
                "SELECT raw_trials FROM bucket_posteriors WHERE bucket = ?", (b,)
            ).fetchone()
            bucket_changes[b]["after_trials"] = int(rf["raw_trials"])

        report = {
            "batch_id": b_id,
            "imported_at": now,
            "filename": filename,
            "total_rows": pre["total_rows"],
            "valid_count": pre["valid_count"],
            "duplicate_count": pre["duplicate_count"],
            "invalid_count": pre["invalid_count"],
            "bucket_changes": list(bucket_changes.values()),
            "rule_version_distribution": pre["rule_version_distribution"],
            "drift_alert_triggered": len(drift_triggered) > 0,
            "drift_buckets": drift_triggered,
            "drift_notice": (
                "近期结果与官方模型偏差较大，可能源于小样本波动或环境漂移，建议维持或降低仓位。"
                if drift_triggered
                else None
            ),
            "fixed_notice": "导入只增加统计证据，不改变官方概率公式。",
        }

        conn.execute(
            """
            INSERT INTO import_batches
            (batch_id, ts, filename, total_rows, valid_rows, duplicate_rows, invalid_rows,
             affected_buckets_json, rule_version_dist_json, pre_snapshot_json, report_json, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'applied')
            """,
            (
                b_id,
                now,
                filename,
                pre["total_rows"],
                pre["valid_count"],
                pre["duplicate_count"],
                pre["invalid_count"],
                json.dumps(list(bucket_changes.keys()), ensure_ascii=False),
                json.dumps(pre["rule_version_distribution"], ensure_ascii=False),
                json.dumps(pre_snapshot, ensure_ascii=False),
                json.dumps(report, ensure_ascii=False),
            ),
        )

        conn.execute(
            """
            INSERT INTO audit_logs (ts, actor_role, action, target, before_json, after_json)
            VALUES (?, ?, 'batch_import_commit', ?, ?, ?)
            """,
            (
                now,
                actor_role,
                b_id,
                json.dumps({"valid_rows": pre["valid_count"]}),
                json.dumps(report, ensure_ascii=False),
            ),
        )

    return sanitize_for_role(report, actor_role)


def rebuild_active_stats(conn):
    """Replay in chronological order without overwriting original predictions or monetary deltas."""
    rules = load_rules()
    now = utc_now_iso()
    conn.execute("""UPDATE bucket_posteriors SET alpha=p0*n0, beta=(1-p0)*n0,
        raw_trials=0, raw_successes=0, effective_n=0, shrinkage_w=0, p_hat=p0,
        consecutive_fails=0, cusum_pos=0, cusum_neg=0, drift_alert=0, updated_at=?""", (now,))
    conn.execute("DELETE FROM streak_transition_stats")
    conn.execute("""UPDATE strategy_reliability SET score=?, positive_count=0,
        negative_count=0, neutral_count=0, updated_at=?""",
        (rules.get("strategy_reliability_defaults", {}).get("initial_score", 1.0), now))
    streak, recent = 0, []
    for row in conn.execute("""SELECT * FROM merge_events WHERE is_rolled_back=0
                              ORDER BY ts, created_at, rowid"""):
        event = dict(row)
        event["note"] = event["context_note"]
        _apply_single_event_in_tx(conn, event, rules, (streak, "-".join(recent)))
        won = event["outcome"] == "success"
        streak = 0 if won else min(15, streak + 1)
        recent = (recent + ["S" if won else "F"])[-5:]


def remove_event(event_id):
    with get_conn() as conn:
        updated = conn.execute("""UPDATE merge_events SET is_rolled_back=1
                                  WHERE event_id=? AND is_rolled_back=0""", (event_id,))
        if not updated.rowcount:
            return False
        rebuild_active_stats(conn)
        conn.execute("""INSERT INTO audit_logs(ts, actor_role, action, target, before_json, after_json)
                        VALUES (?, 'player', 'delete_event', ?, '{}', '{"rolled_back":true}')""",
                     (utc_now_iso(), event_id))
        return True


def rollback_import_batch(batch_id: str, actor_role: str = "maintainer") -> Dict[str, Any]:
    now = utc_now_iso()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM import_batches WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        if not row:
            raise ValueError(f"未找到批次 {batch_id}。")
        if row["status"] == "rolled_back":
            raise ValueError(f"批次 {batch_id} 已处于回滚状态。")

        conn.execute("UPDATE merge_events SET is_rolled_back=1 WHERE batch_id=?", (batch_id,))
        rebuild_active_stats(conn)
        conn.execute(
            "UPDATE import_batches SET status = 'rolled_back' WHERE batch_id = ?",
            (batch_id,),
        )
        conn.execute(
            """
            INSERT INTO audit_logs (ts, actor_role, action, target, before_json, after_json)
            VALUES (?, ?, 'batch_rollback', ?, ?, ?)
            """,
            (
                now,
                actor_role,
                batch_id,
                row["report_json"],
                json.dumps({"status": "rolled_back", "ts": now}),
            ),
        )

    return {"batch_id": batch_id, "status": "rolled_back", "rolled_back_at": now}


# ---------------------------------------------------------------------------
# Field-Level Role-Based Access Control (Player vs Maintainer Audit View)
# ---------------------------------------------------------------------------

def _w_to_tier(w: float) -> str:
    if w < 0.20:
        return "低（官方先验主导）"
    if w < 0.50:
        return "中（先验与实盘均衡）"
    return "高（个人实盘主导）"


def sanitize_for_role(data: Any, actor_role: str) -> Any:
    """Physically strip alpha, beta, exact_w, exact_score when actor_role != 'maintainer'."""
    if actor_role == "maintainer":
        return data
    forbidden_keys = {
        "alpha",
        "beta",
        "n0",
        "gamma",
        "shrinkage_w",
        "before_w",
        "after_w",
        "cusum_pos",
        "cusum_neg",
        "exact_score",
        "pre_snapshot_json",
    }
    if isinstance(data, list):
        return [sanitize_for_role(item, actor_role) for item in data]
    if isinstance(data, dict):
        cleaned = {}
        for k, v in data.items():
            if k in forbidden_keys:
                continue
            cleaned[k] = sanitize_for_role(v, actor_role)
        return cleaned
    return data


def valuation_summary(conn, bucket):
    rows = conn.execute("""
        SELECT e.card_id, COUNT(*) AS total, COUNT(v.unit_price) AS priced,
               SUM(MAX(CAST(e.card_delta AS INTEGER),0)*COALESCE(v.unit_price,0)) AS gain,
               SUM(MAX(-CAST(e.card_delta AS INTEGER),0)*COALESCE(v.unit_price,0)) AS loss
        FROM merge_events e LEFT JOIN event_valuations v ON e.event_id=v.event_id
        WHERE e.is_rolled_back=0 AND (? IS NULL OR e.bucket=?)
        GROUP BY e.card_id
    """, (bucket, bucket))
    overall = dict(total=0, priced=0, gain=0, loss=0)
    cards = {}
    for row in rows:
        for field in overall:
            overall[field] += row[field]
        if row["card_id"]:
            cards[row["card_id"]] = dict(row)
    return {"overall": overall, "cards": cards}


def get_audit_overview(
    actor_role: str = "player",
    bucket_filter: Optional[str] = None,
    limit_events: int = 30,
) -> Dict[str, Any]:
    with get_conn() as conn:
        if bucket_filter:
            bp_rows = conn.execute(
                "SELECT * FROM bucket_posteriors WHERE bucket = ? ORDER BY main_rank, sub_count",
                (bucket_filter,),
            ).fetchall()
            ev_rows = conn.execute(
                """
                SELECT * FROM merge_events
                WHERE is_rolled_back = 0 AND bucket = ?
                ORDER BY ts DESC, created_at DESC, rowid DESC LIMIT ?
                """,
                (bucket_filter, limit_events),
            ).fetchall()
        else:
            bp_rows = conn.execute(
                """
                SELECT * FROM bucket_posteriors
                WHERE raw_trials > 0 OR bucket IN ('2+1', '3+1', '3+3', '4+3', '5+8', '6+16', '6+31')
                ORDER BY main_rank, sub_count
                """
            ).fetchall()
            ev_rows = conn.execute(
                """
                SELECT * FROM merge_events
                WHERE is_rolled_back = 0
                ORDER BY ts DESC, created_at DESC, rowid DESC LIMIT ?
                """,
                (limit_events,),
            ).fetchall()

        total = conn.execute(
            "SELECT COUNT(*) FROM merge_events WHERE is_rolled_back = 0 AND (? IS NULL OR bucket = ?)",
            (bucket_filter or None, bucket_filter or None),
        ).fetchone()[0]
        valuation = valuation_summary(conn, bucket_filter or None)
        batch_count = conn.execute("SELECT COUNT(*) FROM import_batches").fetchone()[0]
        strat_rows = conn.execute("SELECT * FROM strategy_reliability").fetchall()
        batch_rows = conn.execute(
            "SELECT batch_id, ts, filename, total_rows, valid_rows, duplicate_rows, invalid_rows, status, report_json FROM import_batches ORDER BY ts DESC LIMIT 20"
        ).fetchall()

    buckets_out = []
    for r in bp_rows:
        eff_n = float(r["effective_n"])
        w = float(r["shrinkage_w"])
        item: Dict[str, Any] = {
            "bucket": r["bucket"],
            "rule_version": r["rule_version"],
            "official_p0": round(float(r["p0"]), 4),
            "calibrated_p_hat": round(float(r["p_hat"]), 4),
            "sample_n": int(r["raw_trials"]),
            "success_count": int(r["raw_successes"]),
            "sample_insufficient": eff_n < 5.0,
            "weight_tier": _w_to_tier(w),
            "consecutive_fails": int(r["consecutive_fails"]),
            "drift_alert": bool(r["drift_alert"]),
            "updated_at": r["updated_at"],
        }
        if actor_role == "maintainer":
            item.update(
                {
                    "alpha": round(float(r["alpha"]), 4),
                    "beta": round(float(r["beta"]), 4),
                    "n0": float(r["n0"]),
                    "gamma": float(r["gamma"]),
                    "effective_n": round(eff_n, 4),
                    "shrinkage_w": round(w, 4),
                    "cusum_pos": round(float(r["cusum_pos"]), 4),
                    "cusum_neg": round(float(r["cusum_neg"]), 4),
                }
            )
        buckets_out.append(item)

    strategies_out = []
    for sr in strat_rows:
        sc = float(sr["score"])
        thresh = float(sr["low_threshold"])
        s_item: Dict[str, Any] = {
            "strategy_id": sr["strategy_id"],
            "label": sr["label"],
            "is_low_reliability": sc < thresh,
            "warning_tag": "近期反馈不佳，仅供参照" if sc < thresh else None,
            "updated_at": sr["updated_at"],
        }
        if actor_role == "maintainer":
            s_item.update(
                {
                    "exact_score": round(sc, 4),
                    "low_threshold": thresh,
                    "positive_count": int(sr["positive_count"]),
                    "negative_count": int(sr["negative_count"]),
                    "neutral_count": int(sr["neutral_count"]),
                }
            )
        strategies_out.append(s_item)

    events_out = []
    for ev in ev_rows:
        e_item = {
            "event_id": ev["event_id"],
            "ts": ev["ts"],
            "player_name": ev["player_name"],
            "bucket": ev["bucket"],
            "outcome": ev["outcome"],
            "pre_fail_streak": int(ev["pre_fail_streak"]),
            "card_delta": float(ev["card_delta"]),
            "strategy_id": ev["strategy_id"],
            "strategy_feedback": ev["strategy_feedback"],
            "rule_version": ev["rule_version"],
            "source": ev["source"],
            "note": ev["context_note"],
        }
        if actor_role == "maintainer":
            e_item["official_prob"] = float(ev["official_prob"])
            e_item["posterior_prob_at_time"] = float(ev["posterior_prob_at_time"])
            e_item["batch_id"] = ev["batch_id"]
        events_out.append(e_item)

    batches_out = []
    for b in batch_rows:
        rep = json.loads(b["report_json"])
        batches_out.append(
            {
                "batch_id": b["batch_id"],
                "ts": b["ts"],
                "filename": b["filename"],
                "total_rows": b["total_rows"],
                "valid_rows": b["valid_rows"],
                "duplicate_rows": b["duplicate_rows"],
                "invalid_rows": b["invalid_rows"],
                "status": b["status"],
                "report": sanitize_for_role(rep, actor_role),
            }
        )

    payload = {
        "actor_role": actor_role,
        "valuation": valuation,
        "summary": {"total_active_events": total, "total_batches": batch_count},
        "runs_test": wald_wolfowitz_runs_test([row["outcome"] for row in reversed(ev_rows)]),
        "role_notice": (
            "维护者内核审计视图：已完整暴露 α/β、精确收缩权重 w、CUSUM 漂移量与批次快照。"
            if actor_role == "maintainer"
            else "α/β 为维护者审计字段，普通视图仅展示校准是否生效。"
        ),
        "buckets": buckets_out,
        "strategies": strategies_out,
        "recent_events": events_out,
        "import_batches": batches_out,
    }
    return sanitize_for_role(payload, actor_role)


def attempt_history(conn, preview=(), recent=None):
    return compare(conn.execute("""
        SELECT bucket, outcome, official_prob, ts, source FROM merge_events
        WHERE is_rolled_back = 0 AND (is_inferred = 0 OR source = 'batch_import')
        ORDER BY CASE WHEN substr(ts, -1)='Z' OR substr(ts, -6, 1) IN ('+', '-')
                      THEN julianday(ts) ELSE julianday(ts, '-8 hours') END,
                 created_at, rowid
    """), preview=preview, recent=recent)


def record_sequence(records, request_id, actor_role, *, unit_price=None, card_id=None, player_name=None):
    """A confirmed chat sequence is atomic. Its internal timing is unknown."""
    rules = load_rules()
    ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM merge_events WHERE event_id=?", (f"chat_{request_id}_0",)).fetchone():
            return {"saved":0, "duplicate":True}
        net = 0
        for index, (bucket, outcome) in enumerate(records):
            if outcome not in ("success","fail"):
                raise ValueError("无效合卡结果")
            result = _apply_single_event_in_tx(conn, dict(unit_price=unit_price, card_id=card_id,
                player_name=player_name, event_id=f"chat_{request_id}_{index}",
                ts=ts, bucket=bucket, outcome=outcome, rule_version=rules["version"],
                source="agent_sequence", note="Agent 确认补记，手间时间未知"), rules)
            net += result["net_contract"] or 0
        conn.execute("""INSERT INTO audit_logs(ts,actor_role,action,target,before_json,after_json)
                        VALUES (?,?,'agent_sequence',?,'{}',?)""",
                     (utc_now_iso(),actor_role,request_id, json.dumps({"count":len(records)})))
    return {"saved":len(records), "duplicate":False, "net_contract": net if unit_price else None}
