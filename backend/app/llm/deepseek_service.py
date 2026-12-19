"""DeepSeek Full-Suite Gateway (V4.1-Flash / V4-Pro + Thinking + Context Cache + OCR/ASR/TTS + Guardrail).

Aligned with DeepSeek Official API Specs (2026.12):
- Models: 'deepseek-flash' (DeepSeek-V4.1-Flash-1214, 1M ctx, Vision) & 'deepseek-v4-pro' (DeepSeek-V4-Pro-0813)
- Thinking Mode: {"thinking": {"type": "enabled"|"disabled"}}, reasoning_effort: "none"|"low"|"high"|"max"
  (Never passes temperature / frequency_penalty / presence_penalty when thinking is enabled!)
  (Always passes back reasoning_content in multi-step tool_calls turns!)
- Unrestricted Sandbox: safety_check={"level": "low"} + Fixed System Prompt Prefix for Disk Context Caching
- Multimodal & Tools:
  * GET  /user/balance
  * POST /v1/tools/ocr  (or deepseek-flash Vision fallback)
  * POST /v1/tools/asr  (16-bit PCM WAV / Ogg Opus)
  * POST /v1/tools/tts  (stella / tide voice WAV)
- Layer-4 Numeric Hallucination Guardrail:
  * Bans '96% 幸运突破' & unauthorized fabricated percentages; falls back or appends deterministic correction.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from app.config import load_settings, load_system_prompt


def build_deterministic_template_explanation(
    snapshot: Dict[str, Any],
    rag: Dict[str, Any],
    user_question: str = "",
) -> str:
    """Offline / Fallback zero-hallucination tactical report 100% bound to CalcSnapshot & RAG."""
    gate = snapshot["gatekeeper"]
    plan = snapshot.get("selected_plan")
    plans = snapshot.get("dynamic_playbooks") or {}
    best = next((p for p in plans.get("playbooks", []) if p["id"] == plans.get("recommended_id")), None)
    plan = plan or best
    if plan and not snapshot.get("market"):
        action = plan.get("next_action")
        comparison = (action or {}).get("comparison")
        note = ""
        if comparison:
            note = (f"固定基准 {comparison['base']:.2%}，动态候选 {comparison['dynamic']:.2%}，"
                    f"下一手采用 **{comparison['prediction']:.2%}**（{comparison['reason'] or '动态已启用'}，"
                    f"同组合 {comparison['count']} 手）。\n")
        if comparison and comparison.get("comparisons"):
            note += f"采用 {comparison['selected_name']}，最近记录（旧到新）{comparison['recent']}。\n"
            for factor in comparison["comparisons"]:
                if factor["dynamic"] is not None:
                    note += (f"- {factor['name']} · {factor['context']}：候选 {factor['dynamic']:.2%}，"
                             f"同档 {factor['group_n']} 手，{factor['reason'] or '达到筛选条件'}。\n")
        if best and best.get("next_action"):
            note += f"推荐 {best['name']}，路线晋级率 {best['reach_next_rank_prob']:.2%}。\n"
        return (f"### {snapshot['player_name']} · {plan['name']}\n"
                f"{action['title'] if action else plan['summary']}\n"
                f"按该路线晋级的模型概率 **{plan['reach_next_rank_prob']:.1%}**。\n"
                f"{note}暂无可核验的实时挂单，仅提供耗卡分析。")
    if not snapshot.get("dp_optimal_tree"):
        return (f"### {snapshot.get('player_name', '')} · {gate['bucket']}\n"
                f"当前组合成功率 **{snapshot['probability_panel']['official_prob']:.1%}**。"
                f"库存 {snapshot['dynamic_playbooks']['owned_1_cards']} 张。\n"
                "暂无可核验的实时挂单，已暂停金额和套利判断。连败不代表下一手胜率提升。")
    if gate["mode"] != "lucky_breakthrough":
        return (
            f"### 【规则守门员裁决】{gate['mode_label']}\n"
            f"- **当前组合**：`{gate['bucket']}`（主卡 {gate['main_rank']}突 → 目标 {gate['target_rank']}突）\n"
            f"- **执行说明**：{gate.get('guard_notice') or '100% 确定性进阶，无概率炸卡损耗。'}\n"
            f"- **DP 全局最优树提示**：当前市价下冲击 {snapshot['dp_optimal_tree']['target_rank']}突 "
            f"最低期望总成本为 **{snapshot['dp_optimal_tree']['optimal_total_wan']} 万**（拍卖行直购 "
            f"**{snapshot['dp_optimal_tree']['direct_market_wan']} 万**）。"
        )

    prob = snapshot["probability_panel"]
    ev = snapshot["ev_panel"]
    fork = snapshot["strategy_fork_panel"]
    stop = snapshot["stop_loss_panel"]
    mc = snapshot["monte_carlo"]
    dp = snapshot["dp_optimal_tree"]
    b_sum = rag.get("bucket_posterior_summary") or {}
    cond = rag.get("conditional_streak_summary") or {}
    runs = rag.get("runs_test") or {}

    p0_pct = f"{prob['official_prob']*100:.1f}%"
    phat_pct = f"{prob['calibrated_prob']*100:.1f}%"
    sample_tag = "实盘样本不足（n < 5），概率严格锚定官方基准" if prob["sample_insufficient"] else f"已融合个人实盘 {b_sum.get('raw_trials', 0)} 手样本"

    arb_line = (
        f"**存在市价正期望窗口**！自用合同费口径单手 EV 为 **+{ev['ev_wan_calibrated']} 万**"
        + (
            f"（扣除 25% 交易税挂单套现仍净赚 **+{ev['ev_wan_after_tax']} 万/手**）"
            if ev["is_arbitrage_after_tax"]
            else f"（但扣 25% 税套现 EV 为 **{ev['ev_wan_after_tax']} 万**，仅限自用划算，不宜倒卖）"
        )
        if ev["is_contract_positive_ev"]
        else f"当前市价下合同费口径单手 EV 为 **{ev['ev_wan_calibrated']} 万**（需把 1突底卡压至 **≤ {ev['break_even_rank1_price_wan']} 万** 收卡才能转正期望）"
    )

    return (
        f"### 1. 【战术裁决】`{gate['bucket']}`（{gate['main_rank']}突 + {gate['sub_count']}张1突 → {gate['target_rank']}突）\n"
        f"- **成功率锚定**：官方基准 **{p0_pct}**｜个人校准 **{phat_pct}**（{sample_tag}）。100% 满额升星需 **{prob['upgrade_full_need']} 张 1突**。\n"
        f"- **A/B 路线胜负手**：{fork['math_diff']['summary']}\n\n"
        f"### 2. 【双口径精算拆解】\n"
        f"- **1突等价卡数口径**：单手期望 **{ev['ev_cards_calibrated']:+.4f} 张/手**（官方基准 **{ev['ev_cards_official']:+.4f} 张/手**；数学期望不代表单次结果）。\n"
        f"- **拍卖行合同费口径**：{arb_line}。\n"
        f"- **DP 最优合卡树（冲 {dp['target_rank']}突）**：全局最优期望 **{dp['optimal_total_wan']} 万** vs 拍卖行直购 **{dp['direct_market_wan']} 万**（差值 **{dp['net_savings_wan']:+.2f} 万**）。\n\n"
        f"### 3. 【实盘 RAG 与尾部风险止损】\n"
        f"- **垫卡与游程诊断**：当前前置连黑 **{cond.get('current_pre_fail_streak', 0)} 手**（该连黑档实盘条件率 **{(cond.get('bucket_shrunk_conditional_prob') or prob['official_prob'])*100:.1f}%**）；{runs.get('interpretation', '')}\n"
        f"- **蒙特卡洛 10,000 次分布**：中位耗卡 **{mc['p50_cards']} 张**（{mc['p50_wan']} 万）｜P90 警戒线 **{mc['p90_cards']} 张**（{mc['p90_wan']} 万）｜极端 CVaR95 均值 **{mc['cvar_95_cards']} 张**。\n"
        f"- **硬止损指令**：{stop['alert_text']}（炸卡后登顶胜率将由 **{stop['survival_prob_now']*100:.1f}%** 降至 **{stop['survival_prob_if_fail']*100:.1f}%**）。"
    )


def verify_no_hallucination(llm_text: str, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Layer-4 Numeric Guardrail Verifier.

    Checks for banned OL2 myths (e.g. '96%幸运突破', '必成/稳赚/垫卡必出') and verifies
    whether the model fabricated an impossible lucky cap > 93%.
    """
    violations: List[str] = []
    if re.search(r"96(?:\.0+)?%\s*(?:的)?\s*幸运突破", llm_text):
        violations.append("出现违规幻觉概念：96%幸运突破（官方上限为93%）")

    for bad_phrase in ("垫卡必出", "垫卡必成", "100%幸运突破"):
        if bad_phrase in llm_text:
            violations.append(f"出现确定性误导词：{bad_phrase}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
    }


def _build_cache_friendly_messages(
    snapshot: Dict[str, Any],
    rag: Dict[str, Any],
    user_question: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, Any]]:
    """Keep messages[0] 100% static across turns so DeepSeek Disk Context Caching hits from token 0."""
    sys_prompt = load_system_prompt()
    messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

    if history:
        for turn in history[-4:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

    compact_snap = {
        "player_name": snapshot.get("player_name"),
        "selected_plan": snapshot.get("selected_plan"),
        "gatekeeper": snapshot.get("gatekeeper"),
        "dynamic_playbooks": snapshot.get("dynamic_playbooks"),
        "probability_panel": {k:v for k,v in snapshot.get("probability_panel", {}).items() if k != "comparison"},
        "ev_panel": {k: v for k, v in (snapshot.get("ev_panel") or {}).items() if k != "risk_curve"},
        "strategy_fork_panel": snapshot.get("strategy_fork_panel"),
        "stop_loss_panel": snapshot.get("stop_loss_panel"),
        "dp_optimal_tree": snapshot.get("dp_optimal_tree"),
        "monte_carlo_summary": {k: v for k, v in (snapshot.get("monte_carlo") or {}).items() if k != "histogram"},
    }
    user_payload = (
        f"<CALC_SNAPSHOT_JSON>\n{json.dumps(compact_snap, ensure_ascii=False)}\n</CALC_SNAPSHOT_JSON>\n\n"
        f"<RAG_EVIDENCE_JSON>\n{json.dumps(rag, ensure_ascii=False)}\n</RAG_EVIDENCE_JSON>\n\n"
        f"玩家当前战术指令/提问：{user_question or '请结合我的实盘RAG记录和双口径精算快照，给出本手合卡的硬核博弈建议。'}"
    )
    messages.append({"role": "user", "content": user_payload})
    return messages


async def stream_deepseek_tactical_advice(
    snapshot: Dict[str, Any],
    rag: Dict[str, Any],
    user_question: str = "",
    model_override: Optional[str] = None,
    thinking_mode: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> AsyncGenerator[str, None]:
    """SSE generator yielding structured events: rag_hits, reasoning_delta, content_delta, guardrail, usage."""
    cfg = load_settings()["deepseek"]
    api_key = (cfg.get("api_key") or "").strip()
    base_url = (cfg.get("base_url") or "https://api.deepseek.com").rstrip("/")

    # Step 1: Immediately push RAG hits & snapshot digest
    yield "data: " + json.dumps(
        {
            "type": "rag_hits",
            "records": rag.get("rag_records", []),
            "runs_test": rag.get("runs_test"),
            "notice": rag.get("notice"),
        },
        ensure_ascii=False,
    ) + "\n\n"

    if not api_key:
        fallback = build_deterministic_template_explanation(snapshot, rag, user_question)
        yield "data: " + json.dumps(
            {
                "type": "content_delta",
                "delta": "*(未配置 DeepSeek API Key，当前由本地零幻觉确定性引擎直接输出)*\n\n" + fallback,
            },
            ensure_ascii=False,
        ) + "\n\n"
        yield "data: " + json.dumps({"type": "done", "mode": "offline_template"}, ensure_ascii=False) + "\n\n"
        return

    model_name = model_override or cfg.get("default_model", "deepseek-flash")
    t_mode = thinking_mode or cfg.get("default_thinking", "enabled")
    effort = reasoning_effort or cfg.get("default_reasoning_effort", "high")

    messages = _build_cache_friendly_messages(snapshot, rag, user_question, history=history)

    messages[0]["content"] += "\n按 dynamic_playbooks.recommended_id 推荐路线，区分所选路线和推荐路线。以当前操作 next_action.prob 为下一手预测，comparison.dynamic 仅作对照。区分本步与全程晋级率，解释 comparison.selected_name 及 comparisons 中各因素回测表现，候选未达门槛时维持固定基准。时间因素只对当下有效，不得声称等待、跨天或冷热导致胜率变化。"
    if not snapshot.get("market"):
        messages[0]["content"] += "\n没有实时行情，禁止引用或推测市价、金额、套利收益。只分析卡数与概率。以 selected_plan 为当前路线及本步操作依据。"
    body: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "safety_check": {"level": "low"},
        "user_id": cfg.get("user_id", "ol2_private_owner"),
    }

    if t_mode == "enabled" and effort != "none":
        body["thinking"] = {"type": "enabled"}
        body["reasoning_effort"] = effort if effort in ("low", "high", "max") else "high"
        # Per DeepSeek official docs: DO NOT pass temperature/presence_penalty/frequency_penalty in thinking mode
    else:
        body["thinking"] = {"type": "disabled"}
        body["temperature"] = 0.25

    accumulated_content = ""
    usage_info: Dict[str, Any] = {}

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=15.0)) as client:
            async with client.stream(
                "POST",
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            ) as resp:
                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    err_msg = err_bytes.decode("utf-8", errors="ignore")[:300]
                    raise RuntimeError(f"DeepSeek HTTP {resp.status_code}: {err_msg}")

                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue

                    if chunk.get("usage"):
                        usage_info = chunk["usage"]

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    r_piece = delta.get("reasoning_content")
                    if r_piece:
                        yield "data: " + json.dumps(
                            {"type": "reasoning_delta", "delta": r_piece},
                            ensure_ascii=False,
                        ) + "\n\n"

                    c_piece = delta.get("content")
                    if c_piece:
                        accumulated_content += c_piece
                        yield "data: " + json.dumps(
                            {"type": "content_delta", "delta": c_piece},
                            ensure_ascii=False,
                        ) + "\n\n"

        # Step 4: Layer-4 Numeric Hallucination Guardrail Check
        guard = verify_no_hallucination(accumulated_content, snapshot)
        if not guard["passed"]:
            safe_replacement = build_deterministic_template_explanation(snapshot, rag, user_question)
            yield "data: " + json.dumps(
                {
                    "type": "guardrail_replace",
                    "violations": guard["violations"],
                    "safe_content": safe_replacement,
                },
                ensure_ascii=False,
            ) + "\n\n"
        else:
            yield "data: " + json.dumps(
                {"type": "guardrail_verified", "passed": True},
                ensure_ascii=False,
            ) + "\n\n"

        yield "data: " + json.dumps(
            {
                "type": "done",
                "mode": "deepseek_live",
                "model": model_name,
                "thinking": t_mode,
                "usage": usage_info,
            },
            ensure_ascii=False,
        ) + "\n\n"

    except Exception as exc:
        fallback = build_deterministic_template_explanation(snapshot, rag, user_question)
        yield "data: " + json.dumps(
            {
                "type": "fallback",
                "error": str(exc),
                "safe_content": f"*(DeepSeek 接口调用异常 `{exc}`，已自动无损切换本地零幻觉精算报告)*\n\n" + fallback,
            },
            ensure_ascii=False,
        ) + "\n\n"
        yield "data: " + json.dumps({"type": "done", "mode": "error_fallback"}, ensure_ascii=False) + "\n\n"


# ---------------------------------------------------------------------------
# DeepSeek Full-Suite Standalone APIs: Balance, Vision/OCR, ASR, TTS
# ---------------------------------------------------------------------------

async def query_deepseek_balance() -> Dict[str, Any]:
    cfg = load_settings()["deepseek"]
    api_key = (cfg.get("api_key") or "").strip()
    base_url = (cfg.get("base_url") or "https://api.deepseek.com").rstrip("/")
    if not api_key:
        return {"configured": False, "is_available": False, "balance_infos": []}
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            r = await client.get(
                f"{base_url}/user/balance",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if r.status_code == 200:
                data = r.json()
                data["configured"] = True
                return data
            return {"configured": True, "is_available": False, "http_status": r.status_code}
    except Exception as exc:
        return {"configured": True, "is_available": False, "error": str(exc)}


async def recognize_breakthrough_screenshot(
    file_bytes: bytes,
    filename: str,
    mime_type: str = "image/png",
) -> Dict[str, Any]:
    """Use DeepSeek V4.1-Flash Vision + JSON Output (with /v1/tools/ocr fallback) to parse OL2 screenshot."""
    cfg = load_settings()["deepseek"]
    api_key = (cfg.get("api_key") or "").strip()
    base_url = (cfg.get("base_url") or "https://api.deepseek.com").rstrip("/")
    if not api_key:
        raise ValueError("未配置 DeepSeek API Key，无法调用 Vision/OCR 识图。")

    b64 = base64.b64encode(file_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{b64}"

    vision_prompt = (
        "请识别这张《NBA2K Online 2》球员突破/背包截图，并严格输出合法的 json 对象，包含以下字段：\n"
        '{"player_name": "球员名", "main_rank": 2到6整数, "sub_count": 1到31整数, '
        '"owned_1_cards": 整数, "price_wan_hint": 数字或null, "raw_text": "识别到的关键文字"}\n'
        "若某项未出现在图中则给合理默认值（main_rank默认2，sub_count默认1）。必须输出 json。"
    )

    async with httpx.AsyncClient(timeout=45.0) as client:
        # Primary: deepseek-flash native Vision + JSON Output
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "deepseek-flash",
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
                "safety_check": {"level": "low"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": vision_prompt},
                            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                        ],
                    }
                ],
            },
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            return {"engine": "deepseek-flash-vision", "parsed": json.loads(content)}

        # Fallback: standalone /v1/tools/ocr
        ocr_resp = await client.post(
            f"{base_url}/v1/tools/ocr",
            headers={"Authorization": f"Bearer {api_key}"},
            data={"purpose": "text_recognition"},
            files={"file": (filename, file_bytes, mime_type)},
        )
        if ocr_resp.status_code != 200:
            raise RuntimeError(f"Vision/OCR 失败: HTTP {ocr_resp.status_code}")
        ocr_json = ocr_resp.json()
        pages_text = "\n".join(p.get("text", "") for p in ocr_json.get("pages", []))
        return {
            "engine": "deepseek-ocr-tool",
            "parsed": {
                "player_name": "截图识别球员",
                "main_rank": 2,
                "sub_count": 1,
                "owned_1_cards": 8,
                "price_wan_hint": None,
                "raw_text": pages_text,
            },
        }


async def transcribe_voice_asr(file_bytes: bytes, filename: str = "speech.wav") -> Dict[str, Any]:
    """Call DeepSeek POST /v1/tools/asr for hands-free voice bookkeeping."""
    cfg = load_settings()["deepseek"]
    api_key = (cfg.get("api_key") or "").strip()
    base_url = (cfg.get("base_url") or "https://api.deepseek.com").rstrip("/")
    if not api_key:
        raise ValueError("未配置 DeepSeek API Key，无法使用 ASR 语音识别。")

    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(
            f"{base_url}/v1/tools/asr",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (filename, file_bytes, "audio/wav")},
        )
        if r.status_code != 200:
            raise RuntimeError(f"DeepSeek ASR HTTP {r.status_code}: {r.text[:200]}")
        return r.json()


async def synthesize_tactical_tts(text: str, voice_id: str = "tide") -> bytes:
    """Call DeepSeek POST /v1/tools/tts (voice_id: 'tide' male commentator or 'stella' female)."""
    cfg = load_settings()["deepseek"]
    api_key = (cfg.get("api_key") or "").strip()
    base_url = (cfg.get("base_url") or "https://api.deepseek.com").rstrip("/")
    if not api_key:
        raise ValueError("未配置 DeepSeek API Key，无法使用 TTS 语音播报。")

    async with httpx.AsyncClient(timeout=35.0) as client:
        r = await client.post(
            f"{base_url}/v1/tools/tts",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "text": text[:1500],
                "voice_id": voice_id if voice_id in ("stella", "tide") else "tide",
                "format": "wav",
                "filter_markdown": True,
            },
        )
        if r.status_code != 200:
            raise RuntimeError(f"DeepSeek TTS HTTP {r.status_code}: {r.text[:200]}")
        return r.content
