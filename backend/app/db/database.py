"""8-Table Dual-Mode Database Layer (SQLite WAL + PostgreSQL/pgvector ready).

Tables implemented per PRD V3.0 Section 7.2:
1. rule_versions           - 版本化官方概率表与93%硬上限配置
2. player_cards            - 球员卡档案（现役/历史/收藏/陈列室）与1~7突市价
3. merge_events            - 全量合卡成功/失败流水主表 + 语义/状态混合向量列
4. bucket_posteriors       - 组合桶带遗忘因子的 Empirical Bayes 后验与 CUSUM 漂移状态
5. streak_transition_stats - 垫卡前置连黑一阶条件马尔可夫转移统计表
6. strategy_reliability    - 策略模板可靠性分数表（仅标注不排序）
7. import_batches          - CSV/JSON 批量导入批次记录与无损回滚前快照
8. calculation_logs        - 每次确定性计算快照签名表
9. audit_logs              - 全链路变更审计日志表
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from app.config import DATA_DIR, load_rules, load_settings

_DB_LOCK = threading.RLock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_sqlite_path() -> Path:
    cfg = load_settings()
    raw = cfg.get("database", {}).get("sqlite_path") or str(DATA_DIR / "ol2_tactical_v3.db")
    p = Path(raw)
    if not p.is_absolute():
        p = (DATA_DIR.parent / raw).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def get_conn() -> Generator[sqlite3.Connection, None, None]:
    db_path = get_sqlite_path()
    with _DB_LOCK:
        conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rule_versions (
    version TEXT PRIMARY KEY,
    probability_table_json TEXT NOT NULL,
    max_lucky_cap REAL NOT NULL DEFAULT 0.93,
    market_tax_rate REAL NOT NULL DEFAULT 0.25,
    effective_date TEXT NOT NULL,
    source TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS player_cards (
    card_id TEXT PRIMARY KEY,
    player_name TEXT NOT NULL,
    card_series TEXT NOT NULL DEFAULT 'historic',
    position TEXT NOT NULL DEFAULT 'PF|C',
    ovr_max INTEGER NOT NULL DEFAULT 105,
    prices_by_rank_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS merge_events (
    event_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    card_id TEXT,
    player_name TEXT,
    bucket TEXT NOT NULL,
    main_rank INTEGER NOT NULL,
    sub_count INTEGER NOT NULL,
    target_rank INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('success', 'fail')),
    pre_fail_streak INTEGER NOT NULL DEFAULT 0,
    bucket_fail_streak INTEGER NOT NULL DEFAULT 0,
    recent_window_seq TEXT NOT NULL DEFAULT '',
    official_prob REAL NOT NULL,
    posterior_prob_at_time REAL NOT NULL,
    card_delta REAL NOT NULL,
    contract_delta_wan REAL NOT NULL DEFAULT 0.0,
    strategy_id TEXT NOT NULL DEFAULT 'one_shot',
    strategy_feedback TEXT,
    rule_version TEXT NOT NULL,
    is_inferred INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'manual',
    batch_id TEXT,
    is_rolled_back INTEGER NOT NULL DEFAULT 0,
    context_note TEXT DEFAULT '',
    context_summary TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS event_valuations (
    event_id TEXT PRIMARY KEY REFERENCES merge_events(event_id),
    unit_price INTEGER NOT NULL CHECK(unit_price BETWEEN 1 AND 1000000000)
);

CREATE INDEX IF NOT EXISTS idx_merge_events_bucket_ts ON merge_events(bucket, is_rolled_back, ts);
CREATE INDEX IF NOT EXISTS idx_merge_events_streak ON merge_events(pre_fail_streak, is_rolled_back);
CREATE INDEX IF NOT EXISTS idx_merge_events_batch ON merge_events(batch_id);

CREATE TABLE IF NOT EXISTS bucket_posteriors (
    bucket TEXT PRIMARY KEY,
    main_rank INTEGER NOT NULL,
    sub_count INTEGER NOT NULL,
    rule_version TEXT NOT NULL,
    p0 REAL NOT NULL,
    n0 REAL NOT NULL DEFAULT 20.0,
    gamma REAL NOT NULL DEFAULT 0.99,
    alpha REAL NOT NULL,
    beta REAL NOT NULL,
    raw_trials INTEGER NOT NULL DEFAULT 0,
    raw_successes INTEGER NOT NULL DEFAULT 0,
    effective_n REAL NOT NULL DEFAULT 0.0,
    shrinkage_w REAL NOT NULL DEFAULT 0.0,
    p_hat REAL NOT NULL,
    consecutive_fails INTEGER NOT NULL DEFAULT 0,
    cusum_pos REAL NOT NULL DEFAULT 0.0,
    cusum_neg REAL NOT NULL DEFAULT 0.0,
    drift_alert INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS streak_transition_stats (
    bucket TEXT NOT NULL,
    streak_bin TEXT NOT NULL,
    trials_count INTEGER NOT NULL DEFAULT 0,
    success_count INTEGER NOT NULL DEFAULT 0,
    empirical_rate REAL NOT NULL DEFAULT 0.0,
    shrunk_prob REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (bucket, streak_bin)
);

CREATE TABLE IF NOT EXISTS strategy_reliability (
    strategy_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 1.0,
    eta REAL NOT NULL DEFAULT 0.05,
    positive_count INTEGER NOT NULL DEFAULT 0,
    negative_count INTEGER NOT NULL DEFAULT 0,
    neutral_count INTEGER NOT NULL DEFAULT 0,
    low_threshold REAL NOT NULL DEFAULT 0.70,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS import_batches (
    batch_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    filename TEXT NOT NULL,
    total_rows INTEGER NOT NULL,
    valid_rows INTEGER NOT NULL,
    duplicate_rows INTEGER NOT NULL,
    invalid_rows INTEGER NOT NULL,
    affected_buckets_json TEXT NOT NULL,
    rule_version_dist_json TEXT NOT NULL,
    pre_snapshot_json TEXT NOT NULL,
    report_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'applied'
);

CREATE TABLE IF NOT EXISTS calculation_logs (
    calc_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    input_json TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    snapshot_sha256 TEXT NOT NULL,
    rule_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    before_json TEXT,
    after_json TEXT
);
"""

POSTGRES_DDL_REFERENCE = """
-- PostgreSQL 16 + pgvector Production DDL Reference (auto-applied via docker-compose)
CREATE EXTENSION IF NOT EXISTS vector;
-- merge_events.embedding_json maps directly to: embedding VECTOR(128)
-- CREATE INDEX ON merge_events USING hnsw (embedding vector_cosine_ops);
"""


def all_legal_buckets(rules: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    rules = rules or load_rules()
    table = rules["lucky_breakthrough_table"]
    buckets: Dict[str, Dict[str, Any]] = {}
    for rank_str, cfg in table.items():
        main_rank = int(rank_str)
        unit_rate = float(cfg["unit_rate"])
        for sub_n in range(int(cfg["min_sub"]), int(cfg["max_sub"]) + 1):
            b_key = f"{main_rank}+{sub_n}"
            p0 = round(min(float(rules["max_lucky_cap"]), unit_rate * sub_n), 6)
            buckets[b_key] = {
                "bucket": b_key,
                "main_rank": main_rank,
                "sub_count": sub_n,
                "target_rank": main_rank + 1,
                "p0": p0,
            }
    return buckets


def init_db() -> None:
    rules = load_rules()
    now = utc_now_iso()
    buckets = all_legal_buckets(rules)
    bayes_cfg = rules.get("bayesian_defaults", {})
    n0 = float(bayes_cfg.get("n0", 20.0))
    gamma = float(bayes_cfg.get("gamma", 0.99))

    with get_conn() as conn:
        conn.executescript(SCHEMA_SQL)

        # 1. Seed rule version
        conn.execute(
            """
            INSERT OR REPLACE INTO rule_versions
            (version, probability_table_json, max_lucky_cap, market_tax_rate, effective_date, source, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rules["version"],
                json.dumps(rules["lucky_breakthrough_table"], ensure_ascii=False),
                float(rules["max_lucky_cap"]),
                float(rules["market_tax_rate"]),
                rules["effective_date"],
                rules["source"],
                rules.get("notes", ""),
            ),
        )

        # 2. Seed all legal buckets (1 + 3 + 7 + 15 + 31 = 57 buckets)
        for b_key, info in buckets.items():
            p0 = info["p0"]
            alpha0 = p0 * n0
            beta0 = (1.0 - p0) * n0
            conn.execute(
                """
                INSERT OR IGNORE INTO bucket_posteriors
                (bucket, main_rank, sub_count, rule_version, p0, n0, gamma, alpha, beta,
                 raw_trials, raw_successes, effective_n, shrinkage_w, p_hat,
                 consecutive_fails, cusum_pos, cusum_neg, drift_alert, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0.0, 0.0, ?, 0, 0.0, 0.0, 0, ?)
                """,
                (
                    b_key,
                    info["main_rank"],
                    info["sub_count"],
                    rules["version"],
                    p0,
                    n0,
                    gamma,
                    alpha0,
                    beta0,
                    p0,
                    now,
                ),
            )

        # 3. Seed strategy reliability templates
        strat_labels = {
            "one_shot": "路径A：一手直接合点 (Bold Play)",
            "split": "路径B：分拆逐手单点 (Early-Stop)",
            "pad_then_main": "路径B：垫卡连黑后冲主卡 (Pad Sequence)",
            "bold_all_in": "极限库存单发搏命 (Max Survival)",
        }
        rel_cfg = rules.get("strategy_reliability_defaults", {})
        for sid, label in strat_labels.items():
            conn.execute(
                """
                INSERT OR IGNORE INTO strategy_reliability
                (strategy_id, label, score, eta, positive_count, negative_count, neutral_count, low_threshold, updated_at)
                VALUES (?, ?, ?, ?, 0, 0, 0, ?, ?)
                """,
                (
                    sid,
                    label,
                    float(rel_cfg.get("initial_score", 1.0)),
                    float(rel_cfg.get("eta", 0.05)),
                    float(rel_cfg.get("low_threshold", 0.70)),
                    now,
                ),
            )

        # 4. Seed representative NBA2KOL2 player presets matching user's roster & market
        presets: List[Dict[str, Any]] = [
            {
                "card_id": "historic_humphries",
                "player_name": "克里斯·亨弗里斯 (历史)",
                "card_series": "historic",
                "position": "PF|C",
                "ovr_max": 98,
                "prices": {"1": 18, "2": 36, "3": 75, "4": 155, "5": 260, "6": 418, "7": 1150},
            },
            {
                "card_id": "historic_debusscher_73",
                "player_name": "达夫·德布斯彻尔 (73版)",
                "card_series": "historic",
                "position": "PF|SF",
                "ovr_max": 106,
                "prices": {"1": 32, "2": 65, "3": 135, "4": 270, "5": 540, "6": 1050, "7": 1951},
            },
            {
                "card_id": "historic_afflalo_12",
                "player_name": "阿隆·阿夫拉罗 (12版)",
                "card_series": "historic",
                "position": "SG|SF",
                "ovr_max": 102,
                "prices": {"1": 24, "2": 48, "3": 98, "4": 210, "5": 430, "6": 850, "7": 1400},
            },
            {
                "card_id": "historic_wilkes_80",
                "player_name": "贾马尔·威尔克斯 (80版)",
                "card_series": "historic",
                "position": "SF|PF",
                "ovr_max": 109,
                "prices": {"1": 85, "2": 170, "3": 350, "4": 710, "5": 1450, "6": 2800, "7": 5300},
            },
            {
                "card_id": "current_jarrett_allen",
                "player_name": "贾瑞特·艾伦 (现役)",
                "card_series": "current",
                "position": "C",
                "ovr_max": 103,
                "prices": {"1": 3.2, "2": 6.5, "3": 13, "4": 26, "5": 52, "6": 102, "7": 200},
            },
            {
                "card_id": "hall_curry_14",
                "player_name": "斯蒂芬·库里 (陈列室)",
                "card_series": "hall",
                "position": "PG|SG",
                "ovr_max": 124,
                "prices": {"1": 320, "2": 640, "3": 1300, "4": 2650, "5": 5400, "6": 10800, "7": 21500},
            },
        ]
        for p in presets:
            conn.execute(
                """
                INSERT OR IGNORE INTO player_cards
                (card_id, player_name, card_series, position, ovr_max, prices_by_rank_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    p["card_id"],
                    p["player_name"],
                    p["card_series"],
                    p["position"],
                    p["ovr_max"],
                    json.dumps(p["prices"], ensure_ascii=False),
                    now,
                ),
            )
