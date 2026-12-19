"""NBA2K Online 2 Complete Stochastic & Operations Research Engine V3.0.

Implements all 8 deterministic algorithm modules defined in PRD V3.0 Section 4:
1. Gatekeeper & Natural Language Input Parser (基础合成 / 升星 / 幸运突破严格分流，严禁96%幻觉)
2. Dual-Metric Single-Hand EV (1突等价卡数 EV + 拍卖行合同费自用/25%税后套现 EV + 盈亏平衡点)
3. Geometric Distribution & Multi-Attempt Tail Risk Curve
4. Absorbing Markov Chain Fundamental Matrix N = (I - Q)^(-1) Exact Solver
5. Bellman Dynamic Programming Global Optimal Breakthrough Tree (1突 → 7突)
6. Bounded Bankroll Gambler's Ruin Survival DP (Bold Play vs Timid Play) & Fractional Kelly
7. Wald-Wolfowitz Runs Test & First-Order Conditional Markov Pad-Card Evaluator
8. Vectorized 10,000-Trial Monte Carlo Distribution & CVaR_95 Tail Risk Simulator
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import load_rules


# ---------------------------------------------------------------------------
# 1. Natural Language & Structured Gatekeeper
# ---------------------------------------------------------------------------

def parse_natural_query(query: str) -> Optional[Dict[str, Any]]:
    """Parse player shorthand like '3突+2张1突', '4+3', '6突冲7突放15张', '4突+3突副卡'."""
    if not query or not query.strip():
        return None
    text = query.strip()

    # Check high-rank sub card pattern first: e.g. '4突+3突' or '5突加4突'
    m_high = re.search(r"([1-6])\s*[突图]\s*[+＋加和]\s*([2-6])\s*[突图](?!\s*卡?\s*当量)", text)
    if m_high:
        return {
            "main_rank": int(m_high.group(1)),
            "sub_rank": int(m_high.group(2)),
            "sub_count": 1,
        }

    # Standard 'X突 + N张1突' or 'X+N'
    m_std = re.search(r"([1-6])\s*(?:[突图])?\s*[+＋加]\s*(\d{1,2})\s*(?:张\s*1\s*[突图]?)?", text)
    if m_std:
        return {
            "main_rank": int(m_std.group(1)),
            "sub_rank": 1,
            "sub_count": int(m_std.group(2)),
        }

    # 'X突冲Y突放N张'
    m_rush = re.search(r"([1-6])\s*[突图].*?(?:放|塞|垫|加|用)\s*(\d{1,2})\s*张", text)
    if m_rush:
        return {
            "main_rank": int(m_rush.group(1)),
            "sub_rank": 1,
            "sub_count": int(m_rush.group(2)),
        }
    return None


def validate_and_route(
    main_rank: int,
    sub_count: int,
    sub_rank: int = 1,
    rules: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Strictly classify into 'base_synthesis', 'star_upgrade', 'high_sub_upgrade', or 'lucky_breakthrough'."""
    rules = rules or load_rules()
    equiv_map = {int(k): int(v) for k, v in rules["equivalent_1_rank_cards"].items()}

    if main_rank < 1 or main_rank >= 7:
        return {
            "valid": False,
            "mode": "invalid",
            "error": "主卡等级必须在 1突 ~ 6突 之间（7突已为满突）。",
        }

    # Case A: 1突 + 1突 -> 2突 基础合成
    if main_rank == 1:
        if sub_rank == 1 and sub_count >= 1:
            return {
                "valid": True,
                "mode": "base_synthesis",
                "mode_label": "基础合成（100% 必成）",
                "bucket": "1+1",
                "main_rank": 1,
                "target_rank": 2,
                "sub_rank": 1,
                "sub_count": 1,
                "official_prob": 1.0,
                "upgrade_full_need": 1,
                "guard_notice": "两张 1突 合 2突 属于基础合成，成功率恒为 100%，无炸卡风险。",
            }
        return {
            "valid": False,
            "mode": "invalid",
            "error": "1突主卡仅支持使用 1张 1突副卡进行 100% 基础合成升至 2突。",
        }

    full_need = equiv_map[main_rank]  # 2^(L-1)

    # Case B: High-rank sub card (>= 2突) -> Gatekeeper blocks lucky formula!
    if sub_rank >= 2:
        sub_equiv_total = equiv_map.get(sub_rank, 1) * max(1, sub_count)
        is_same_rank_full = sub_equiv_total >= full_need
        return {
            "valid": True,
            "mode": "high_sub_upgrade",
            "mode_label": "升星 / 高等级副卡模式（不适用1突幸运系数表）",
            "bucket": f"{main_rank}+({sub_rank}突×{sub_count})",
            "main_rank": main_rank,
            "target_rank": main_rank + 1,
            "sub_rank": sub_rank,
            "sub_count": sub_count,
            "sub_equiv_1_cards": sub_equiv_total,
            "official_prob": 1.0 if is_same_rank_full else None,
            "upgrade_full_need": full_need,
            "guard_notice": (
                f"检测到副卡为 {sub_rank}突（折算 {sub_equiv_total} 张1突当量）。"
                + (
                    f"当量已满 {full_need} 张，属于 100% 稳升（升星）模式，无失败风险！"
                    if is_same_rank_full
                    else f"官方幸运突破概率表（48%/24%/12%/6%/3%）严格要求副卡必须为【1突单卡】，"
                         f"高等级副卡组合属于升星/复合当量通道，严禁套用 1突单卡线性公式。建议改用 {sub_equiv_total} 张 1突单卡测算或补足 {full_need} 当量直冲 100% 升星。"
                )
            ),
        }

    # Case C: Sub cards are 1突, check N >= 2^(L-1) -> 100% 升星
    if sub_count <= 0:
        return {"valid": False, "mode": "invalid", "error": "投入的 1突 副卡张数必须 ≥ 1。"}

    if sub_count >= full_need:
        return {
            "valid": True,
            "mode": "star_upgrade",
            "mode_label": "满额升星（100% 稳升）",
            "bucket": f"{main_rank}+full({full_need})",
            "main_rank": main_rank,
            "target_rank": main_rank + 1,
            "sub_rank": 1,
            "sub_count": full_need,
            "overflow_cards": sub_count - full_need,
            "official_prob": 1.0,
            "upgrade_full_need": full_need,
            "guard_notice": (
                f"投入 {sub_count} 张 1突已达 {main_rank}突→{main_rank+1}突 满额升星阈值（{full_need} 张），"
                f"触发 100% 升星稳升（幸运突破概率上限为 93%，不存在 96% 幸运突破）。"
            ),
        }

    # Case D: Standard Lucky Breakthrough (1 <= N <= 2^(L-1) - 1)
    row = rules["lucky_breakthrough_table"][str(main_rank)]
    unit_rate = float(row["unit_rate"])
    p0 = round(min(float(rules["max_lucky_cap"]), unit_rate * sub_count), 6)

    return {
        "valid": True,
        "mode": "lucky_breakthrough",
        "mode_label": "幸运突破（概率博弈）",
        "bucket": f"{main_rank}+{sub_count}",
        "main_rank": main_rank,
        "target_rank": main_rank + 1,
        "sub_rank": 1,
        "sub_count": sub_count,
        "unit_rate": unit_rate,
        "official_prob": p0,
        "upgrade_full_need": full_need,
        "guard_notice": None,
    }


# ---------------------------------------------------------------------------
# 2. Dual-Metric EV, Break-Even & Tail Risk Curve
# ---------------------------------------------------------------------------

def compute_dual_ev(
    main_rank: int,
    sub_count: int,
    p_use: float,
    p_official: float,
    prices_wan: Dict[int, float],
    tax_rate: float = 0.25,
    fee_wan: float = 0.0,
    remaining_gap: int = 0,
) -> Dict[str, Any]:
    full_need = remaining_gap or (2 ** (main_rank - 1) if main_rank >= 2 else 1)
    win_net_cards = full_need - sub_count
    lose_cards = sub_count

    ev_card_official = round(p_official * win_net_cards - (1.0 - p_official) * lose_cards, 4)
    ev_card_calibrated = round(p_use * win_net_cards - (1.0 - p_use) * lose_cards, 4)

    p1 = float(prices_wan.get(1, 0.0))
    p_main = float(prices_wan.get(main_rank, p1 * full_need))
    p_target = float(prices_wan.get(main_rank + 1, p1 * full_need * 2))
    attempt_cost_wan = sub_count * p1 + fee_wan

    # Self-use contract value EV
    spread_self = p_target - p_main
    ev_wan_official = round(p_official * spread_self - attempt_cost_wan, 2)
    ev_wan_calibrated = round(p_use * spread_self - attempt_cost_wan, 2)

    # After 25% market tax cash-out EV
    spread_after_tax = p_target * (1.0 - tax_rate) - p_main
    ev_wan_after_tax = round(p_use * spread_after_tax - attempt_cost_wan, 2)

    break_even_prob = round(min(1.0, max(0.0, attempt_cost_wan / spread_self)), 4) if spread_self > 0 else 1.0
    break_even_p1_wan = round(max(0.0, (p_use * spread_self - fee_wan) / max(1, sub_count)), 2)

    expected_attempts = round(1.0 / max(1e-6, p_use), 3)
    expected_cards_until_success = round(sub_count / max(1e-6, p_use), 3)
    expected_total_wan_until_success = round(p_main + attempt_cost_wan / max(1e-6, p_use), 2)

    risk_curve = []
    q = 1.0 - p_use
    for k in (1, 2, 3, 5, 8, 10, 15):
        all_fail = q ** k
        risk_curve.append(
            {
                "attempts": k,
                "at_least_one_prob": round(1.0 - all_fail, 4),
                "all_fail_prob": round(all_fail, 4),
                "cards_consumed": k * sub_count,
                "wan_consumed": round(k * attempt_cost_wan, 2),
            }
        )

    # Fractional Kelly criterion when contract spread yields positive edge
    kelly_fraction = 0.0
    if spread_self > attempt_cost_wan and attempt_cost_wan > 0:
        net_win_wan = spread_self - attempt_cost_wan
        b_odds = net_win_wan / attempt_cost_wan
        raw_kelly = (p_use * b_odds - (1.0 - p_use)) / b_odds if b_odds > 0 else 0.0
        kelly_fraction = round(max(0.0, min(1.0, 0.35 * raw_kelly)), 4)  # 0.35x Fractional Kelly

    return {
        "upgrade_full_need_1_cards": full_need,
        "win_net_gain_1_cards": win_net_cards,
        "fail_loss_1_cards": lose_cards,
        "ev_cards_official": ev_card_official,
        "ev_cards_calibrated": ev_card_calibrated,
        "ev_2plus1_benchmark": -0.04,
        "prices_snapshot_wan": {
            "rank_1": p1,
            "main_rank": p_main,
            "target_rank": p_target,
        },
        "attempt_cost_wan": round(attempt_cost_wan, 2),
        "ev_wan_official": ev_wan_official,
        "ev_wan_calibrated": ev_wan_calibrated,
        "ev_wan_after_tax": ev_wan_after_tax,
        "is_contract_positive_ev": ev_wan_calibrated > 0,
        "is_arbitrage_after_tax": ev_wan_after_tax > 0,
        "break_even_prob": break_even_prob,
        "break_even_rank1_price_wan": break_even_p1_wan,
        "expected_attempts_to_upgrade": expected_attempts,
        "expected_1_cards_to_upgrade": expected_cards_until_success,
        "expected_total_wan_to_upgrade": expected_total_wan_until_success,
        "savings_vs_direct_buy_wan": round(p_target - expected_total_wan_until_success, 2),
        "fractional_kelly_ratio": kelly_fraction,
        "risk_curve": risk_curve,
    }


# ---------------------------------------------------------------------------
# 3. Absorbing Markov Chain Exact Solver: N = (I - Q)^(-1)
# ---------------------------------------------------------------------------

def solve_absorbing_markov_chain(
    start_rank: int,
    target_rank: int,
    stage_sub_counts: Dict[int, int],
    prob_lookup: Dict[str, float],
    p1_wan: float,
) -> Dict[str, Any]:
    """Compute exact expected steps, variance, and total 1-rank card cost via fundamental matrix."""
    if target_rank <= start_rank:
        return {"expected_total_steps": 0.0, "expected_total_1_cards": 0.0, "std_1_cards": 0.0}

    states = list(range(start_rank, target_rank))
    m = len(states)
    Q = np.zeros((m, m), dtype=float)
    step_cards = np.zeros(m, dtype=float)

    for idx, rank in enumerate(states):
        if rank == 1:
            p = 1.0
            n_cards = 1
        else:
            full_need = 2 ** (rank - 1)
            n_cards = min(full_need, max(1, int(stage_sub_counts.get(rank, 1))))
            if n_cards >= full_need:
                p = 1.0
            else:
                p = float(prob_lookup.get(f"{rank}+{n_cards}", 0.96 * n_cards / full_need))
        p = max(1e-5, min(1.0, p))
        Q[idx, idx] = 1.0 - p
        if idx + 1 < m:
            Q[idx, idx + 1] = p
        step_cards[idx] = float(n_cards)

    I = np.eye(m)
    N_mat = np.linalg.inv(I - Q)
    ones = np.ones(m)
    expected_steps_vec = N_mat @ ones
    expected_cards_vec = N_mat @ step_cards

    # Variance of absorbing steps & cards across independent geometric stages
    total_card_var = 0.0
    stage_breakdown = []
    for idx, rank in enumerate(states):
        q_stay = Q[idx, idx]
        p_up = 1.0 - q_stay
        n_c = step_cards[idx]
        var_stage_cards = (n_c ** 2) * q_stay / (p_up ** 2)
        total_card_var += var_stage_cards
        stage_breakdown.append(
            {
                "from_rank": rank,
                "to_rank": rank + 1,
                "sub_cards_per_try": int(n_c),
                "transition_prob": round(p_up, 4),
                "expected_tries": round(1.0 / p_up, 3),
                "expected_1_cards": round(n_c / p_up, 3),
            }
        )

    exp_cards = float(expected_cards_vec[0])
    return {
        "start_rank": start_rank,
        "target_rank": target_rank,
        "expected_total_steps": round(float(expected_steps_vec[0]), 3),
        "expected_total_1_cards": round(exp_cards, 3),
        "expected_additional_wan": round(exp_cards * p1_wan, 2),
        "std_1_cards": round(math.sqrt(max(0.0, total_card_var)), 3),
        "stage_breakdown": stage_breakdown,
    }


# ---------------------------------------------------------------------------
# 4. Bellman Dynamic Programming Global Optimal Tree (1突 -> 7突)
# ---------------------------------------------------------------------------

def solve_bellman_optimal_tree(
    prices_wan: Dict[int, float],
    prob_lookup: Dict[str, float],
    target_rank: int = 7,
) -> Dict[str, Any]:
    """Solve V*(L) across Direct Market Buy, Same-Rank 100%, Full-1-Card 100%, and Lucky N."""
    dp_cost: Dict[int, float] = {1: float(prices_wan.get(1, 0.0))}
    dp_action: Dict[int, Dict[str, Any]] = {
        1: {
            "rank": 1,
            "strategy": "market_buy",
            "label": "拍卖行直购 1突底卡",
            "optimal_cost_wan": round(dp_cost[1], 2),
            "market_price_wan": round(dp_cost[1], 2),
        }
    }

    for nxt in range(2, 8):
        prev = nxt - 1
        market_p = float(prices_wan.get(nxt, float("inf")))
        best_cost = market_p
        best_meta: Dict[str, Any] = {
            "rank": nxt,
            "strategy": "market_buy",
            "label": f"拍卖行直购 {nxt}突",
            "prob": 1.0,
        }

        # Option 2: Same-rank 100% synthesis (prev + prev -> nxt)
        same_rank_cost = 2.0 * dp_cost[prev]
        if same_rank_cost < best_cost - 1e-6:
            best_cost = same_rank_cost
            best_meta = {
                "rank": nxt,
                "strategy": "same_rank_100",
                "label": f"{prev}突 + {prev}突 同级 100% 稳合",
                "prob": 1.0,
            }

        # Option 3: Full 1-rank star upgrade (prev + 2^(prev-1) * 1突)
        full_need = 2 ** (prev - 1)
        star_cost = dp_cost[prev] + full_need * dp_cost[1]
        if star_cost < best_cost - 1e-6:
            best_cost = star_cost
            best_meta = {
                "rank": nxt,
                "strategy": "star_100",
                "label": f"{prev}突 + {full_need}张1突 满额 100% 升星",
                "prob": 1.0,
            }

        # Option 4: Lucky breakthrough across all legal N = 1 .. 2^(prev-1)-1
        if prev >= 2:
            for sub_n in range(1, full_need):
                p = float(prob_lookup.get(f"{prev}+{sub_n}", 0.96 * sub_n / full_need))
                lucky_cost = dp_cost[prev] + (sub_n * dp_cost[1]) / max(1e-6, p)
                if lucky_cost < best_cost - 1e-6:
                    best_cost = lucky_cost
                    best_meta = {
                        "rank": nxt,
                        "strategy": "lucky_optimal",
                        "bucket": f"{prev}+{sub_n}",
                        "sub_n": sub_n,
                        "prob": round(p, 4),
                        "label": f"幸运突破 {prev}突 + {sub_n}张1突 ({p*100:.1f}%)",
                    }

        dp_cost[nxt] = best_cost
        best_meta["optimal_cost_wan"] = round(best_cost, 2)
        best_meta["market_price_wan"] = round(market_p, 2)
        best_meta["saved_vs_market_wan"] = round(market_p - best_cost, 2)
        dp_action[nxt] = best_meta

    target_rank = max(2, min(7, target_rank))
    steps = [dp_action[r] for r in range(1, target_rank + 1)]
    return {
        "target_rank": target_rank,
        "optimal_total_wan": round(dp_cost[target_rank], 2),
        "direct_market_wan": round(float(prices_wan.get(target_rank, 0.0)), 2),
        "net_savings_wan": round(float(prices_wan.get(target_rank, 0.0)) - dp_cost[target_rank], 2),
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# 5. Bounded Bankroll Survival DP & Path A vs Path B Strategy Fork
# ---------------------------------------------------------------------------

def solve_bounded_survival_dp(
    start_rank: int,
    target_rank: int,
    bankroll_1_cards: int,
    prob_lookup: Dict[str, float],
    fixed_policy: Optional[str] = None,
    remaining_gap: int = 0,
) -> Tuple[float, int]:
    """Exact probability of reaching target_rank from start_rank before exhausting bankroll_1_cards.

    fixed_policy:
      - None: optimal survival control (maximizes reach probability)
      - 'bold': always bet maximum affordable legal N (or 100% upgrade if affordable)
      - 'timid': always bet N=1 per hand
    Returns (survival_win_prob, recommended_first_hand_N).
    """
    B = max(0, min(256, int(bankroll_1_cards)))
    if start_rank >= target_rank:
        return 1.0, 0
    if B == 0:
        return 0.0, 0

    dp = np.zeros((8, B + 1), dtype=float)
    first_action = np.zeros((8, B + 1), dtype=int)
    for b in range(B + 1):
        dp[target_rank, b] = 1.0

    for rank in range(target_rank - 1, start_rank - 1, -1):
        full_need = 1 if rank == 1 else 2 ** (rank - 1)
        if rank == start_rank and remaining_gap:
            full_need = remaining_gap
        for b in range(1, B + 1):
            if rank == 1:
                dp[rank, b] = dp[2, b - 1]
                first_action[rank, b] = 1
                continue

            max_affordable = min(b, full_need)
            if fixed_policy == "timid":
                candidates = [1]
            elif fixed_policy == "bold":
                candidates = [max_affordable]
            else:
                candidates = list(range(1, max_affordable + 1))

            best_val = -1.0
            best_n = 1
            for n in candidates:
                if n >= full_need:
                    p = 1.0
                else:
                    p = float(prob_lookup.get(f"{rank}+{n}", 0.96 * n / full_need))
                val = p * dp[rank + 1, b - n] + (1.0 - p) * dp[rank, b - n]
                if val > best_val + 1e-12:
                    best_val = val
                    best_n = n

            dp[rank, b] = max(0.0, best_val)
            first_action[rank, b] = best_n

    return round(float(dp[start_rank, B]), 4), int(first_action[start_rank, B])


def build_strategy_fork(
    main_rank: int,
    sub_count: int,
    target_rank: int,
    owned_1_cards: int,
    prob_lookup: Dict[str, float],
    p_current: float,
    reliability_map: Dict[str, Dict[str, Any]],
    pad_cond_prob: Optional[float] = None,
    pre_fail_streak: int = 0,
    remaining_gap: int = 0,
) -> Dict[str, Any]:
    """Build Path A (One-Shot / Bold) vs Path B (Split / Pad-Then-Main) side-by-side comparison.

    Per PRD V3.0 FR-05 & FR-10: fixed A/B order, low reliability only adds warning badge without reordering.
    """
    full_need = remaining_gap or (1 if main_rank == 1 else 2 ** (main_rank - 1))
    p1_single = 1.0 if main_rank == 1 else float(prob_lookup.get(f"{main_rank}+1", 0.96 / full_need))

    # Path A: One-Shot with user's chosen N (or bold max N if N==1 and main_rank>=3)
    n_a = sub_count
    p_a = p_current
    ev_a = round(p_a * (full_need - n_a) - (1.0 - p_a) * n_a, 4)
    surv_a, _ = solve_bounded_survival_dp(main_rank, target_rank, owned_1_cards, prob_lookup, "bold", remaining_gap)
    rel_a = reliability_map.get("one_shot", {"score": 1.0, "low_threshold": 0.7})

    # Path B: If N > 1 -> Split into N independent 1-card taps (Early-Stopping option)
    #         If N == 1 (e.g. 2+1) -> Pad 2~3 low-cost hands / conditional streak path
    if sub_count > 1 and main_rank >= 3:
        k = sub_count
        q1 = 1.0 - p1_single
        cum_win_prob = 1.0 - (q1 ** k)
        # Expected cards spent in at most k 1-card attempts (stopping early upon success!):
        # E[spent] = sum_{i=1..k-1} i * q1^(i-1)*p1 + k * q1^(k-1) = (1 - q1^k) / p1
        exp_spent_b = (1.0 - (q1 ** k)) / max(1e-6, p1_single)
        ev_b = round(cum_win_prob * full_need - exp_spent_b, 4)
        surv_b, _ = solve_bounded_survival_dp(main_rank, target_rank, owned_1_cards, prob_lookup, "timid", remaining_gap)
        rel_b = reliability_map.get("split", {"score": 1.0, "low_threshold": 0.7})
        path_b = {
            "strategy_id": "split",
            "title": f"路径 B · 分拆 {k} 手逐张单点 ({main_rank}+1 × {k}次)",
            "win_prob": round(cum_win_prob, 4),
            "single_step_prob": round(p1_single, 4),
            "expected_cards_consumed": round(exp_spent_b, 3),
            "ev_cards": ev_b,
            "after_fail_state": f"{k} 手全败才亏满 {k} 张；若第 1 手成直接省下 {k-1} 张副卡（早停红利）",
            "bounded_reach_prob": surv_b,
            "low_reliability_tag": (
                "近期反馈不佳，仅供参照"
                if float(rel_b.get("score", 1.0)) < float(rel_b.get("low_threshold", 0.7))
                else None
            ),
        }
    else:
        cond_p = p_a
        ev_b = round(cond_p * (full_need - n_a) - (1.0 - cond_p) * n_a, 4)
        surv_b, _ = solve_bounded_survival_dp(main_rank, target_rank, owned_1_cards, prob_lookup, "timid", remaining_gap)
        rel_b = reliability_map.get("pad_then_main", {"score": 1.0, "low_threshold": 0.7})
        path_b = {
            "strategy_id": "pad_then_main",
            "title": f"路径 B · 观察历史序列，不提高预测胜率 (当前前置连黑 {pre_fail_streak} 手)",
            "win_prob": round(cond_p, 4),
            "single_step_prob": round(cond_p, 4),
            "expected_cards_consumed": float(n_a),
            "ev_cards": ev_b,
            "after_fail_state": (
                "连败后的样本仅供复盘，下一手使用当前组合概率。"
            ),
            "bounded_reach_prob": surv_b,
            "low_reliability_tag": (
                "近期反馈不佳，仅供参照"
                if float(rel_b.get("score", 1.0)) < float(rel_b.get("low_threshold", 0.7))
                else None
            ),
        }

    path_a = {
        "strategy_id": "one_shot",
        "title": f"路径 A · 一手直接冲 ({main_rank}突 + {n_a}张1突)",
        "win_prob": round(p_a, 4),
        "single_step_prob": round(p_a, 4),
        "expected_cards_consumed": float(n_a),
        "ev_cards": ev_a,
        "after_fail_state": f"一旦炸卡当场直接损失 {n_a} 张 1突副卡，主卡维持 {main_rank}突不变",
        "bounded_reach_prob": surv_a,
        "low_reliability_tag": (
            "近期反馈不佳，仅供参照"
            if float(rel_a.get("score", 1.0)) < float(rel_a.get("low_threshold", 0.7))
            else None
        ),
    }

    opt_surv, opt_first_n = solve_bounded_survival_dp(
        main_rank, target_rank, owned_1_cards, prob_lookup, None, remaining_gap
    )

    return {
        "path_a": path_a,
        "path_b": path_b,
        "math_diff": {
            "win_prob_diff_a_minus_b": round(path_a["win_prob"] - path_b["win_prob"], 4),
            "ev_cards_diff_a_minus_b": round(path_a["ev_cards"] - path_b["ev_cards"], 4),
            "survival_diff_a_minus_b": round(path_a["bounded_reach_prob"] - path_b["bounded_reach_prob"], 4),
            "optimal_survival_prob": opt_surv,
            "optimal_first_hand_n": opt_first_n,
            "summary": (
                f"一手直冲单次胜率高出 {(path_a['win_prob'] - path_b['win_prob'])*100:+.1f}%，"
                f"分拆路径早停机制每次平均耗卡 {path_b['expected_cards_consumed']:.2f} 张（EV 差值 {path_a['ev_cards'] - path_b['ev_cards']:+.4f} 张）；"
                f"在你当前 {owned_1_cards} 张库存约束下，最优首手投入 {opt_first_n} 张可达最高登顶胜率 {opt_surv*100:.1f}%。"
            ),
        },
    }


# ---------------------------------------------------------------------------
# 6. Stop-Loss & Gap Panel + Runs Test + Vectorized Monte Carlo (10,000x)
# ---------------------------------------------------------------------------

def compute_stop_loss_panel(
    main_rank: int,
    sub_count: int,
    target_rank: int,
    owned_1_cards: int,
    prob_lookup: Dict[str, float],
    remaining_gap: int = 0,
) -> Dict[str, Any]:
    equiv_needed = max(0, (2 ** (target_rank - 1)) - (2 ** (main_rank - 1)))
    if remaining_gap:
        equiv_needed += remaining_gap - 2 ** (main_rank - 1)
    gap_now = max(0, equiv_needed - owned_1_cards)
    remaining_if_fail = max(0, owned_1_cards - sub_count)
    gap_if_fail = max(0, equiv_needed - remaining_if_fail)
    gap_expansion = gap_if_fail - gap_now

    loss_ratio = sub_count / max(1, owned_1_cards)
    if owned_1_cards < sub_count:
        alert_level = "critical"
        alert_text = f"库存不足警告：当前持卡 {owned_1_cards} 张，低于本手所需 {sub_count} 张！"
    elif loss_ratio >= 0.5 or remaining_if_fail == 0:
        alert_level = "danger"
        alert_text = f"高危重仓线：本手消耗占你剩余库存 {loss_ratio*100:.0f}%，炸卡后仅剩 {remaining_if_fail} 张！"
    elif loss_ratio >= 0.25:
        alert_level = "warning"
        alert_text = f"中度风险区：本手占库存 {loss_ratio*100:.0f}%，炸卡后稳升缺口扩大至 {gap_if_fail} 张。"
    else:
        alert_level = "safe"
        alert_text = f"仓位可控：本手占库存 {loss_ratio*100:.0f}%，炸卡后仍保有 {remaining_if_fail} 张机动筹码。"

    surv_now, _ = solve_bounded_survival_dp(main_rank, target_rank, owned_1_cards, prob_lookup, None, remaining_gap)
    surv_after_fail, _ = solve_bounded_survival_dp(main_rank, target_rank, remaining_if_fail, prob_lookup, None, remaining_gap)

    return {
        "owned_1_cards": owned_1_cards,
        "target_rank": target_rank,
        "full_star_need_to_target": equiv_needed,
        "current_gap_1_cards": gap_now,
        "remaining_1_cards_if_fail": remaining_if_fail,
        "gap_if_fail_1_cards": gap_if_fail,
        "gap_expansion_on_fail": gap_expansion,
        "survival_prob_now": surv_now,
        "survival_prob_if_fail": surv_after_fail,
        "recommended_stop_loss_floor": max(1, owned_1_cards // 3),
        "alert_level": alert_level,
        "alert_text": alert_text,
    }


def wald_wolfowitz_runs_test(outcomes: List[str]) -> Dict[str, Any]:
    """Compute Wald-Wolfowitz Runs Test Z-score & first-order autocorrelation on binary sequence."""
    seq = [1 if x == "success" else 0 for x in outcomes]
    n = len(seq)
    n1 = sum(seq)
    n0 = n - n1
    if n < 10 or n1 < 2 or n0 < 2:
        return {
            "sample_size": n,
            "runs_count": 0,
            "expected_runs": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "regime": "insufficient_data",
            "interpretation": "历史序列不足 10 手或单边结果过少，暂不构成显著游程偏离。",
        }

    runs = 1
    for i in range(1, n):
        if seq[i] != seq[i - 1]:
            runs += 1

    mu = (2.0 * n1 * n0) / n + 1.0
    var = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / ((n ** 2) * (n - 1.0))
    if var <= 1e-9:
        z = 0.0
    else:
        z = (runs - mu) / math.sqrt(var)

    # Two-sided normal p-value via erfc
    p_val = math.erfc(abs(z) / math.sqrt(2.0))

    if z > 1.96:
        regime = "observed_alternation"
        interp = f"游程显著偏多 (Z={z:+.2f}, p={p_val:.3f})：实盘呈现【炸后易成】负自相关特征，样本相关性不能证明垫卡有效。"
    elif z < -1.96:
        regime = "clustering_streak_risk"
        interp = f"游程显著偏少 (Z={z:+.2f}, p={p_val:.3f})：实盘呈现连红/连黑抱团特征，连黑期宜收紧单手仓位。"
    else:
        regime = "iid_neutral"
        interp = f"游程符合独立随机分布 (Z={z:+.2f}, p={p_val:.3f})：近期序列无显著伪随机周期偏置。"

    return {
        "sample_size": n,
        "runs_count": runs,
        "expected_runs": round(mu, 2),
        "z_score": round(z, 3),
        "p_value": round(p_val, 4),
        "regime": regime,
        "interpretation": interp,
    }


def run_vectorized_monte_carlo(
    main_rank: int,
    sub_count: int,
    p_use: float,
    p1_wan: float,
    main_price_wan: float,
    target_price_wan: float,
    trials: int = 10000,
    seed: int = 20261218,
    remaining_gap: int = 0,
) -> Dict[str, Any]:
    """Vectorized 10,000-trial geometric breakthrough simulation with P10/P50/P90/P99 & CVaR_95."""
    rng = np.random.default_rng(seed + main_rank * 100 + sub_count)
    p_clamped = max(0.001, min(1.0, float(p_use)))
    if p_clamped >= 1.0:
        attempts = np.ones(trials, dtype=int)
    else:
        attempts = rng.geometric(p=p_clamped, size=trials)

    cards_spent = attempts * sub_count
    total_wan = main_price_wan + cards_spent * p1_wan

    full_need = remaining_gap or (1 if main_rank == 1 else 2 ** (main_rank - 1))
    cheaper_than_star_rate = float(np.mean(cards_spent <= full_need))
    cheaper_than_market_rate = float(np.mean(total_wan <= target_price_wan)) if target_price_wan > 0 else 0.0

    p10, p50, p75, p90, p95, p99 = np.percentile(cards_spent, [10, 50, 75, 90, 95, 99])
    tail_mask = cards_spent >= p95
    cvar_95_cards = float(np.mean(cards_spent[tail_mask]))
    cvar_95_wan = round(main_price_wan + cvar_95_cards * p1_wan, 2)

    # Compact 10-bin histogram up to P96
    upper = max(int(np.percentile(cards_spent, 96)), sub_count * 2)
    lower = int(np.min(cards_spent))
    edges = np.linspace(lower, upper + sub_count, 11)
    counts, _ = np.histogram(np.clip(cards_spent, lower, upper), bins=edges)
    histogram = [
        {
            "from_cards": int(round(float(edges[i]))),
            "to_cards": int(round(float(edges[i + 1]))),
            "from_wan": round(float(main_price_wan + edges[i] * p1_wan), 1),
            "count": int(counts[i]),
            "ratio": round(float(counts[i]) / trials, 4),
            "exceeds_full_star": bool(edges[i] > full_need),
        }
        for i in range(len(counts))
    ]

    return {
        "trials": int(trials),
        "avg_attempts": round(float(np.mean(attempts)), 3),
        "avg_1_cards": round(float(np.mean(cards_spent)), 2),
        "avg_total_wan": round(float(np.mean(total_wan)), 2),
        "p10_cards": int(round(float(p10))),
        "p50_cards": int(round(float(p50))),
        "p75_cards": int(round(float(p75))),
        "p90_cards": int(round(float(p90))),
        "p99_cards": int(round(float(p99))),
        "p10_wan": round(float(main_price_wan + p10 * p1_wan), 2),
        "p50_wan": round(float(main_price_wan + p50 * p1_wan), 2),
        "p90_wan": round(float(main_price_wan + p90 * p1_wan), 2),
        "cvar_95_cards": round(float(cvar_95_cards), 2),
        "cvar_95_total_wan": round(float(cvar_95_wan), 2),
        "beat_star_upgrade_rate": round(float(cheaper_than_star_rate), 4),
        "beat_market_buy_rate": round(float(cheaper_than_market_rate), 4),
        "histogram": histogram,
    }


def to_pure_python(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_pure_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_pure_python(v) for v in obj]
    return obj


def snapshot_signature(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(
        to_pure_python(payload),
        sort_keys=True,
        ensure_ascii=False,
        default=lambda o: o.item() if hasattr(o, "item") else str(o),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 7. OL2 Complete 7-Rank + Star-Up (X突Y星) Bijection & Dynamic 4-Playbook Planner
# ---------------------------------------------------------------------------

STAR_STEP_BY_RANK = {1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 6: 8, 7: 0}
MAX_STARS_BY_RANK = {1: 0, 2: 1, 3: 1, 4: 3, 5: 3, 6: 3, 7: 0}
BASE_EQUIV_BY_RANK = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16, 6: 32, 7: 64}

# Exact named star milestones in NBA2K Online 2 (no fractional progress residue)
CLEAN_STAR_EQUIVS = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64]


def rank_star_to_equiv(rank: int, stars: int = 0, progress: int = 0) -> int:
    if rank <= 0:
        return 0
    if rank >= 7:
        return 64
    base = BASE_EQUIV_BY_RANK[rank]
    max_s = MAX_STARS_BY_RANK[rank]
    step = STAR_STEP_BY_RANK[rank]
    s_clamped = max(0, min(max_s, int(stars)))
    nxt = BASE_EQUIV_BY_RANK[rank + 1]
    return min(nxt - 1, base + s_clamped * step + max(0, int(progress)))


def equiv_to_card_state(equiv: int) -> Dict[str, Any]:
    e = max(0, min(64, int(equiv)))
    if e == 0:
        return {"equiv": 0, "rank": 0, "stars": 0, "progress": 0, "step": 1, "next_rank_equiv": 1, "gap_to_next_rank": 1, "label": "无主卡(从零合)"}
    if e >= 64:
        return {"equiv": 64, "rank": 7, "stars": 0, "progress": 0, "step": 0, "next_rank_equiv": 64, "gap_to_next_rank": 0, "label": "7突(满突)"}
    if e == 1:
        return {"equiv": 1, "rank": 1, "stars": 0, "progress": 0, "step": 1, "next_rank_equiv": 2, "gap_to_next_rank": 1, "label": "1突"}

    rank = int(math.floor(math.log2(e))) + 1
    base = BASE_EQUIV_BY_RANK[rank]
    nxt = BASE_EQUIV_BY_RANK[rank + 1]
    step = STAR_STEP_BY_RANK[rank]
    max_s = MAX_STARS_BY_RANK[rank]
    offset = e - base
    stars = min(max_s, offset // step) if step > 0 else 0
    prog = offset - stars * step

    lbl = f"{rank}突" + (f"{stars}星" if stars > 0 else "")
    if prog > 0:
        lbl += f"(+{prog}/{step}进度)"
    return {
        "equiv": e,
        "rank": rank,
        "stars": stars,
        "progress": prog,
        "step": step,
        "next_rank_equiv": nxt,
        "gap_to_next_rank": nxt - e,
        "label": lbl,
    }


def largest_clean_star_equiv(budget: int, max_cap: int) -> int:
    limit = min(int(budget), int(max_cap))
    best = 1
    for c in CLEAN_STAR_EQUIVS:
        if c <= limit:
            best = c
    return best


def compute_starred_lucky_prob(main_equiv: int, sub_equiv: int) -> float:
    st = equiv_to_card_state(main_equiv)
    if st["rank"] >= 7:
        return 1.0
    if st["rank"] <= 1:
        return 1.0 if sub_equiv >= 1 else 0.0
    gap = st["gap_to_next_rank"]
    if sub_equiv >= gap:
        return 1.0
    return round(min(0.93, 0.96 * float(sub_equiv) / float(gap)), 6)


from app.engine.next_attempt import next_rate, repeated


def combination_key(main, sub):
    card = equiv_to_card_state(main)
    if main == rank_star_to_equiv(card["rank"]):
        return f"{card['rank']}+{sub}"
    return f"{card['label']}+{equiv_to_card_state(sub)['label']}"


def snowball_probability(main_equiv: int, budget: int, embryo: int, histories=None) -> float:
    from functools import lru_cache
    histories = histories or {}
    main = equiv_to_card_state(main_equiv)
    gap = main["gap_to_next_rank"]
    unit = compute_starred_lucky_prob(main_equiv, 1)
    singles = histories.get(combination_key(main_equiv, 1))

    @lru_cache(maxsize=2048)
    def solve(cards, sub, previous_spend=0, losses=0):
        if cards + sub >= gap:
            return 1.0
        if not sub:
            return repeated(singles, unit, cards) if cards < 3 else solve(cards-2, 2)
        target = 16 if main["rank"] == 6 and cards + sub >= 6 else 8
        st = equiv_to_card_state(sub)
        if not cards or sub >= target or cards + sub < 3 or st["gap_to_next_rank"] <= 1:
            p = next_rate(histories.get(combination_key(main_equiv, sub)),
                          compute_starred_lucky_prob(main_equiv, sub))
            return p + (1-p)*repeated(singles, unit, cards, int(sub == 1))
        spend = min(cards, 3, st["gap_to_next_rank"] - 1)
        k = losses if previous_spend == spend else 0
        prob = next_rate(histories.get(combination_key(sub, spend)),
                         compute_starred_lucky_prob(sub, spend), k)
        return (prob * solve(cards - spend, st["next_rank_equiv"]) +
                (1 - prob) * solve(cards - spend, sub, spend, min(10, k+1)))

    return solve(budget, embryo)


def generate_dynamic_playbooks(
    main_equiv: int,
    owned_1_cards: int,
    sub_embryo_equiv: int = 0,
    global_fail_streak: int = 0,
    histories=None,
) -> Dict[str, Any]:
    """Dynamically synthesize the 4 authentic OL2 step-by-step tactical playbooks for current backpack."""
    histories = histories or {}

    def predict(main, sub):
        return next_rate(histories.get(combination_key(main, sub)), compute_starred_lucky_prob(main, sub))

    def singles(main, count, offset=0):
        return repeated(histories.get(combination_key(main, 1)), compute_starred_lucky_prob(main, 1), count, offset)

    m_info = equiv_to_card_state(main_equiv)
    e_info = equiv_to_card_state(sub_embryo_equiv) if sub_embryo_equiv > 0 else None
    B = max(0, int(owned_1_cards))
    total_pool = B + max(0, int(sub_embryo_equiv))

    # Edge case: already 7突
    if m_info["rank"] >= 7:
        return {
            "main_state": m_info,
            "embryo_state": e_info,
            "owned_1_cards": B,
            "recommended_id": "done",
            "playbooks": [],
            "headline": "当前主卡已达 7突(满突) 毕业状态！",
        }

    # Bootstrap step if user starts from 0 or 1突
    if main_equiv < 2:
        need_for_2 = 2 - main_equiv
        can_make_2 = B >= need_for_2
        return {
            "main_state": m_info,
            "embryo_state": e_info,
            "owned_1_cards": B,
            "recommended_id": "bootstrap_to_2",
            "headline": (
                f"从零起手共有 {B} 张 1突：第一步必须先花 {need_for_2} 张 1突 100% 合成【2突】主卡（1突升2突无幸运突破）！"
                if can_make_2
                else "手头 1突 不足 2 张，无法合成 2突主卡，请先补充至少 2 张 1突底卡。"
            ),
            "playbooks": [
                {
                    "id": "bootstrap_to_2",
                    "name": "起手必走 · 基础合成出 2突主卡",
                    "badge": "100% 必成",
                    "reach_next_rank_prob": 1.0 if can_make_2 else 0.0,
                    "summary": f"先用 {need_for_2} 张 1突 100% 合出 2突主卡，剩余 {max(0, B - need_for_2)} 张随即解锁四大突破流派。",
                    "next_action": {
                        "action_type": "star_up_main",
                        "ui_screen": "基础合成 / 升星突破",
                        "title": f"第 1 步：投入 {need_for_2} 张 1突，合成【2突】主卡",
                        "cost_1_cards": need_for_2,
                        "new_main_equiv": 2,
                        "new_embryo_equiv": sub_embryo_equiv,
                        "prob": 1.0,
                    } if can_make_2 else None,
                    "roadmap": ["1. 基础合成：1突 + 1突 → 2突主卡 (100%)", "2. 自动解锁 2突→满突 四大动态流派"],
                }
            ],
        }

    gap = m_info["gap_to_next_rank"]
    next_rank = m_info["rank"] + 1
    next_rank_equiv = m_info["next_rank_equiv"]
    unit_p = predict(main_equiv, 1)

    playbooks: List[Dict[str, Any]] = []

    # Check if user already has enough total material to 100% Star-Up straight to next full rank!
    if total_pool >= gap:
        spend_from_1 = max(0, gap - sub_embryo_equiv)
        playbooks.append(
            {
                "id": "direct_100_star",
                "name": f"零风险稳升 · 100% 满额升星直达 {next_rank}突",
                "badge": "100% 稳升无损",
                "reach_next_rank_prob": 1.0,
                "summary": f"你手头材料总当量 ({total_pool}张) 已够填满缺口 ({gap}张)！直接走【升星突破】100% 稳上 {next_rank}突，还剩 {B - spend_from_1} 张 1突。",
                "next_action": {
                    "action_type": "star_up_main",
                    "ui_screen": "升星突破 (100%必成)",
                    "title": f"直接喂满 {gap} 当量 → 主卡 100% 稳升【{next_rank}突】",
                    "cost_1_cards": spend_from_1,
                    "consume_embryo": sub_embryo_equiv > 0,
                    "new_main_equiv": next_rank_equiv,
                    "new_embryo_equiv": 0,
                    "prob": 1.0,
                },
                "roadmap": [
                    f"1. 【升星突破】投入 {gap} 张当量，100% 稳升至 {next_rank}突（零炸卡风险）",
                    f"2. 剩余 {B - spend_from_1} 张 1突继续冲击下一阶段",
                ],
            }
        )

    # ------------------------------------------------------------------
    # 流派 1：副卡先 100% 升星合大 → 一发高概率幸运突破
    # ------------------------------------------------------------------
    max_usable_sub = min(total_pool, gap - 1)
    if max_usable_sub >= 1 and sub_embryo_equiv < gap:
        target_sub_eq = max(sub_embryo_equiv, largest_clean_star_equiv(total_pool, gap - 1))
        target_sub_state = equiv_to_card_state(target_sub_eq)
        p_big = predict(main_equiv, target_sub_eq)
        leftover_after_big = max(0, total_pool - target_sub_eq)
        # Remaining cards after first big shot can still be tapped +1
        p_leftover = singles(main_equiv, leftover_after_big, int(target_sub_eq == 1))
        total_win_1 = p_big + (1-p_big)*p_leftover

        if sub_embryo_equiv < target_sub_eq:
            need_1 = target_sub_eq - sub_embryo_equiv
            next_act_1 = {
                "action_type": "star_up_embryo",
                "ui_screen": "升星突破 (先合大副卡 · 100%必成)",
                "title": f"第 1 步：拿 {need_1} 张 1突 在【升星】里 100% 合出 1张【{target_sub_state['label']}】副卡",
                "cost_1_cards": need_1,
                "new_main_equiv": main_equiv,
                "new_embryo_equiv": target_sub_eq,
                "prob": 1.0,
            }
            rd_1 = [
                f"1. 【升星合副卡 · 100%】用 {target_sub_eq} 张 1突 稳合出 1张【{target_sub_state['label']}】({target_sub_eq}当量)，剩 {leftover_after_big} 张 1突",
                f"2. 【幸运突破决战 · {p_big*100:.1f}%】主卡放【{m_info['label']}】+ 副卡放【{target_sub_state['label']}】一发冲 {next_rank}突",
            ]
        else:
            emb_lbl = equiv_to_card_state(sub_embryo_equiv)["label"]
            p_emb = predict(main_equiv, sub_embryo_equiv)
            next_act_1 = {
                "action_type": "lucky_main_with_embryo",
                "ui_screen": "幸运突破 (主卡决战)",
                "bucket": f"{m_info['rank']}+{sub_embryo_equiv}",
                "title": f"决战步：主卡放【{m_info['label']}】+ 副卡放已合好的【{emb_lbl}】点幸运突破 ({p_emb*100:.1f}%)",
                "cost_1_cards": 0,
                "sub_equiv_used": sub_embryo_equiv,
                "win_main_equiv": next_rank_equiv,
                "prob": p_emb,
            }
            rd_1 = [
                f"1. 副卡【{emb_lbl}】已就绪！直接进【幸运突破】喂给主卡【{m_info['label']}】({p_emb*100:.1f}%)",
            ]
        if leftover_after_big > 0:
            rd_1.append(f"3. 【余卡兜底】若炸了，用剩余 {leftover_after_big} 张 1突补点幸运突破")

        playbooks.append(
            {
                "id": "sub_star_then_lucky",
                "name": f"流派 ① 副卡先升星合【{target_sub_state['label']}】→ 一发冲主卡",
                "badge": "合大再冲",
                "reach_next_rank_prob": total_win_1,
                "summary": f"游戏幸运突破每次只能放 1 张副卡：先把 {target_sub_eq} 张 1突 100% 升星成【{target_sub_state['label']}】，一发打出 {p_big*100:.1f}% 概率（含余卡总晋级率 {total_win_1*100:.1f}%）。",
                "next_action": next_act_1,
                "roadmap": rd_1,
            }
        )

    # ------------------------------------------------------------------
    # 流派 2：无限 +1 单点流（每次只塞 1张 1突，搏早停省卡）
    # ------------------------------------------------------------------
    if B >= 1 and gap > 1:
        cum_win_inf = singles(main_equiv, B)
        exp_used_inf = round(sum(1-singles(main_equiv, i) for i in range(B)), 2)
        pad_hint = (
            f"（当前已连黑 {global_fail_streak} 手，连败不改变独立单手概率）"
            if global_fail_streak >= 2
            else ""
        )
        playbooks.append(
            {
                "id": "infinite_plus_one",
                "name": f"流派 ② 无限 +1 流（下一手 1张1突 单点 {unit_p*100:.1f}%）",
                "badge": "早停暴击省卡",
                "reach_next_rank_prob": cum_win_inf,
                "summary": f"绝不提前合副卡！手头 {B} 张可连续单点 {B} 手（累计成率 {cum_win_inf*100:.1f}%，平均仅耗 {exp_used_inf} 张；一旦前几手偷渡成功，剩下的 1突 全是纯赚）{pad_hint}。",
                "next_action": {
                    "action_type": "lucky_main_plus_one",
                    "ui_screen": "幸运突破 (无限 +1 单点)",
                    "bucket": f"{m_info['rank']}+1",
                    "title": f"当前手：主卡放【{m_info['label']}】+ 副卡放【1张 1突】点幸运突破 ({unit_p*100:.1f}%)",
                    "cost_1_cards": 1,
                    "sub_equiv_used": 1,
                    "win_main_equiv": next_rank_equiv,
                    "prob": unit_p,
                },
                "roadmap": [
                    f"1. 进【幸运突破】：主卡【{m_info['label']}】+ 1张【1突】单点 ({unit_p*100:.1f}%)",
                    f"2. 成了立刻停手白省剩余 {max(0, B-1)} 张 1突；炸了继续下一手 +1（最多点 {B} 手）",
                ],
            }
        )

    # ------------------------------------------------------------------
    # 流派 3：副卡滚雪球赌高突胚子（以小博大拆合流，适合 4/5/6突 且底卡偏少）
    # ------------------------------------------------------------------
    if m_info["rank"] >= 4 and total_pool >= 3 and total_pool < gap:
        # Goal for embryo: roll embryo up to at least 4突(8) or 5突(16) before feeding main card
        desired_embryo = 16 if (m_info["rank"] == 6 and total_pool >= 6) else 8
        desired_lbl = equiv_to_card_state(desired_embryo)["label"]
        p_feed_desired = predict(main_equiv, desired_embryo)

        if sub_embryo_equiv == 0:
            sb_next = {
                "action_type": "star_up_embryo",
                "ui_screen": "基础合成 (起手造副卡胚子 · 100%)",
                "title": "第 1 步：先拿 2 张 1突 100% 合成 1张【2突】副卡胚子",
                "cost_1_cards": 2,
                "new_main_equiv": main_equiv,
                "new_embryo_equiv": 2,
                "prob": 1.0,
            }
        elif sub_embryo_equiv >= desired_embryo or B == 0 or e_info["gap_to_next_rank"] <= 1:
            emb_now = equiv_to_card_state(sub_embryo_equiv)
            p_now = predict(main_equiv, sub_embryo_equiv)
            sb_next = {
                "action_type": "lucky_main_with_embryo",
                "ui_screen": "幸运突破 (大胚子喂主卡决战！)",
                "bucket": f"{m_info['rank']}+{sub_embryo_equiv}",
                "title": f"决战步：主卡【{m_info['label']}】+ 滚出来的副卡【{emb_now['label']}】冲 {next_rank}突 ({p_now*100:.1f}%)",
                "cost_1_cards": 0,
                "sub_equiv_used": sub_embryo_equiv,
                "win_main_equiv": next_rank_equiv,
                "prob": p_now,
            }
        else:
            emb_now = equiv_to_card_state(sub_embryo_equiv)
            emb_gap = emb_now["gap_to_next_rank"]
            feed_n = min(B, max(1, min(3, emb_gap - 1)))
            feed_lbl = equiv_to_card_state(feed_n)["label"]
            p_roll = predict(sub_embryo_equiv, feed_n)
            sb_next = {
                "action_type": "lucky_roll_embryo",
                "ui_screen": f"幸运突破 (滚雪球赌副卡胚子 → 冲 {emb_now['rank']+1}突)",
                "bucket": f"{emb_now['rank']}+{feed_n}",
                "title": (
                    f"滚胚子步：拿胚子【{emb_now['label']}】+ "
                    + (f"先用 {feed_n}张1突合出的【{feed_lbl}】" if feed_n > 1 else "【1张 1突】")
                    + f" 点幸运突破 ({p_roll*100:.1f}%) 冲【{emb_now['rank']+1}突】胚子"
                ),
                "cost_1_cards": feed_n,
                "win_embryo_equiv": emb_now["next_rank_equiv"],
                "prob": p_roll,
            }

        playbooks.append(
            {
                "id": "sub_snowball_gamble",
                "name": f"流派 ③ 副卡滚雪球赌【{desired_lbl}】大胚子 → 搏 {p_feed_desired*100:.0f}%",
                "badge": "以小博大拆合流",
                "reach_next_rank_prob": snowball_probability(main_equiv, B, sub_embryo_equiv, histories),
                "summary": f"嫌手头 {total_pool} 张直接喂概率不够刺激？先把 1突在旁边当胚子用 2+1(48%) → 3+2突1星(72%) 滚上【{desired_lbl}】，成了再喂主卡直接打一发 {p_feed_desired*100:.0f}% 大决战！",
                "next_action": sb_next,
                "roadmap": [
                    "1. 【造胚子】2张1突 → 100% 合出 2突胚子",
                    "2. 【滚雪球】2突+1突(48%) 冲 3突胚子 → 再喂 1~3 张冲 4突/5突大胚子",
                    f"3. 【喂主卡】胚子滚到【{desired_lbl}】后放进副卡槽喂给【{m_info['label']}】({p_feed_desired*100:.0f}%)",
                ],
            }
        )

    # ------------------------------------------------------------------
    # 流派 4：主卡先升星锁星级保底 → 余卡再点幸运突破
    # ------------------------------------------------------------------
    step_need = m_info["step"] - m_info["progress"] if m_info["step"] > 0 else 0
    can_add_star = (
        m_info["stars"] < MAX_STARS_BY_RANK[m_info["rank"]]
        and step_need > 0
        and (main_equiv + step_need) < next_rank_equiv
    )
    if can_add_star:
        locked_equiv = main_equiv + step_need
        locked_state = equiv_to_card_state(locked_equiv)
        if B > step_need:
            rem_after_lock = B - step_need
            sub_eq_after = largest_clean_star_equiv(rem_after_lock, next_rank_equiv - locked_equiv - 1)
            p_after_lock = predict(locked_equiv, sub_eq_after)
            playbooks.append(
                {
                    "id": "main_star_lock_then_lucky",
                    "name": f"流派 ④ 主卡先升星锁【{locked_state['label']}】→ 余 {rem_after_lock} 张冲",
                    "badge": "锁死星级保底",
                    "reach_next_rank_prob": p_after_lock + (1-p_after_lock)*singles(locked_equiv, rem_after_lock-sub_eq_after, int(sub_eq_after == 1)),
                    "summary": f"先给主卡喂 {step_need} 张 1突 100% 升至【{locked_state['label']}】（永久锁死保底不掉回 0星，且满突缺口缩小到 {next_rank_equiv - locked_equiv} 张，单卡概率抬升！），再用剩余 {rem_after_lock} 张冲幸运突破。",
                    "next_action": {
                        "action_type": "star_up_main",
                        "ui_screen": "升星突破 (先锁主卡星级保底 · 100%)",
                        "title": f"第 1 步：先给主卡喂 {step_need} 张 1突 100% 升星锁死【{locked_state['label']}】",
                        "cost_1_cards": step_need,
                        "new_main_equiv": locked_equiv,
                        "new_embryo_equiv": sub_embryo_equiv,
                        "prob": 1.0,
                    },
                    "roadmap": [
                        f"1. 【主卡升星 · 100%】喂 {step_need} 张 1突 → 主卡永久升为【{locked_state['label']}】",
                        f"2. 【余卡冲刺】用剩下 {rem_after_lock} 张合【{equiv_to_card_state(sub_eq_after)['label']}】点幸运突破 ({p_after_lock*100:.1f}%)，炸了也保底【{locked_state['label']}】！",
                    ],
                }
            )
        else:
            shortage = step_need - B + 1
            playbooks.append(
                {
                    "id": "main_star_lock_shortage",
                    "name": f"流派 ④ 主卡先升星锁【{locked_state['label']}】（差 {shortage} 张 1突可开启）",
                    "badge": f"需 {step_need} 张锁星",
                    "reach_next_rank_prob": 0.0,
                    "summary": f"【规则提醒】{m_info['label']} 升到【{locked_state['label']}】需要 {step_need} 张 1突（你当前有 {B} 张）。若不想纯赌归零，可再补买 {shortage} 张 1突：先花 {step_need} 张 100% 锁死【{locked_state['label']}】，拿多出的卡去搏幸运突破！",
                    "next_action": None,
                    "roadmap": [
                        f"• 当前 {B} 张不够点亮【{locked_state['label']}】({step_need}张门槛) 后再留余卡点幸运突破",
                        f"• 建议：要么直接选上方流派 ①/②/③ 开冲，要么去拍卖行补 {shortage} 张 1突走锁星保底流",
                    ],
                }
            )

    # Pick recommended playbook
    for plan in playbooks:
        action = plan.get("next_action")
        if not action or not action["action_type"].startswith("lucky"):
            continue
        base = sub_embryo_equiv if action["action_type"] == "lucky_roll_embryo" else main_equiv
        used = action.get("sub_equiv_used", action["cost_1_cards"])
        card = equiv_to_card_state(base)
        action["main_equiv"] = base
        action["sub_equiv_used"] = used
        if base != rank_star_to_equiv(card["rank"]):
            action["bucket"] = f"{card['label']}+{equiv_to_card_state(used)['label']}"

        action["baseline"] = compute_starred_lucky_prob(base, used)
        history = histories.get(action["bucket"])
        action["comparison"] = ({k:v for k,v in history.items() if k not in ("paths", "path")}
                                if history else None)

    executable = [p for p in playbooks if p.get("next_action") is not None]
    rec_id = max(executable, key=lambda p: p["reach_next_rank_prob"])["id"] if executable else (playbooks[0]["id"] if playbooks else "none")

    return {
        "main_state": m_info,
        "embryo_state": e_info,
        "owned_1_cards": B,
        "recommended_id": rec_id,
        "headline": f"当前【{m_info['label']}】+ 手头 {B} 张 1突"
        + (f" + 胚子【{e_info['label']}】" if e_info else "")
        + f"：距 {next_rank}突 满额差 {gap} 张当量，已为你生成 {len(playbooks)} 套动态分步打法。",
        "playbooks": playbooks,
    }
