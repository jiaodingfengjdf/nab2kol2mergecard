"""FastAPI Main Application for NBA2K Online 2 Tactical Breakthrough Agent V4.0."""

from __future__ import annotations

import base64
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    FRONTEND_DIST_DIR,
    LEGACY_FRONTEND_DIR,
    load_rules,
    load_settings,
    save_runtime_deepseek_config,
)
from app.db.database import get_conn, init_db, utc_now_iso
from app.engine.math_core import (
    build_strategy_fork,
    compute_dual_ev,
    compute_stop_loss_panel,
    equiv_to_card_state,
    generate_dynamic_playbooks,
    parse_natural_query,
    rank_star_to_equiv,
    run_vectorized_monte_carlo,
    snapshot_signature,
    solve_absorbing_markov_chain,
    solve_bellman_optimal_tree,
    to_pure_python,
    validate_and_route,
)
from app.llm.deepseek_service import (
    build_deterministic_template_explanation,
    query_deepseek_balance,
    recognize_breakthrough_screenshot,
    stream_deepseek_tactical_advice,
    synthesize_tactical_tts,
    transcribe_voice_asr,
)
from app.rag.retriever import retrieve_hybrid_evidence, streak_to_bin
from app.services import market, agent_coach
from app.services.feedback_import_audit import (
    commit_batch_import,
    get_all_prob_lookup,
    get_audit_overview,
    get_current_global_fail_streak,
    get_reliability_map,
    precheck_batch_import,
    record_single_feedback,
    record_sequence,
    rollback_import_batch,
    remove_event,
    attempt_history,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="NBA2K Online 2 · 幸运突破实时计算与 RAG 自进化 Agent V4.0",
    version="4.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8008", "http://localhost:8008"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    resp = await call_next(request)
    if request.url.path in ("/", "/index.html") or request.url.path.startswith(("/js/", "/css/")):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


def resolve_role(x_actor_role: Optional[str], x_admin_token: Optional[str]) -> str:
    if (x_actor_role or "").lower() == "maintainer":
        expected = load_settings().get("auth", {}).get("maintainer_token", "ol2-maintainer-2026")
        if expected and x_admin_token == expected:
            return "maintainer"
    return "player"


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class CalculateRequest(BaseModel):
    main_rank: int = Field(2, ge=0, le=6)
    main_stars: int = Field(0, ge=0, le=3)
    main_equiv: Optional[int] = Field(default=None, ge=0, le=63)
    selected_plan: Optional[str] = None
    sub_embryo_equiv: int = Field(0, ge=0, le=63)
    sub_count: int = Field(1, ge=1, le=64)
    sub_rank: int = Field(1, ge=1, le=6)
    target_rank: int = Field(7, ge=2, le=7)
    owned_1_cards: int = Field(16, ge=0, le=500)
    natural_query: Optional[str] = None
    card_id: Optional[str] = None
    player_name: str = "克里斯·亨弗里斯 (历史)"
    card_series: str = "historic"
    tax_rate: float = Field(0.25, ge=0.0, le=0.6)


class AgentStreamRequest(BaseModel):
    calc_id: Optional[str] = None
    snapshot: Optional[Dict[str, Any]] = None
    question: str = ""
    owned_1_cards: Optional[int] = Field(None, ge=0, le=500)
    model: Optional[str] = None
    thinking_mode: Optional[str] = "enabled"
    reasoning_effort: Optional[str] = "high"
    history: List[Dict[str, str]] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    unit_price: int | None = Field(default=None, strict=True, ge=1, le=1000000000)
    bucket: str
    main_equiv: Optional[int] = None
    sub_equiv: Optional[int] = None
    outcome: str
    strategy_id: str = "one_shot"
    strategy_feedback: Optional[str] = None
    prediction: Optional[float] = None
    player_name: Optional[str] = None
    card_id: Optional[str] = None
    note: str = ""
    p1_wan: float = 0.0
    spread_wan: float = 0.0
    timestamp: Optional[str] = None


class BatchImportRequest(BaseModel):
    content: str
    format: str = "auto"
    filename: str = "batch_records.csv"
    batch_id: Optional[str] = None


class DeepSeekConfigUpdate(BaseModel):
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    default_model: Optional[str] = None
    default_thinking: Optional[str] = None
    default_reasoning_effort: Optional[str] = None


class PlayerCardUpsert(BaseModel):
    card_id: Optional[str] = None
    player_name: str
    card_series: str = "historic"
    position: str = "PF|C"
    ovr_max: int = 105
    player_id: Optional[str] = None


class TTSRequest(BaseModel):
    text: str
    voice_id: str = "tide"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v3/players")
def player_catalog():
    return market.CATALOG


@app.get("/api/v3/meta")
async def get_system_meta():
    rules = load_rules()
    cfg = load_settings()
    ds = cfg["deepseek"]
    with get_conn() as conn:
        cards = [
            {
                "card_id": r["card_id"],
                "player_name": r["player_name"],
                "card_series": r["card_series"],
                "position": r["position"],
                "ovr_max": r["ovr_max"],
                "player_id": market.player_id(r["card_id"]),
            }
            for r in conn.execute("SELECT * FROM player_cards ORDER BY updated_at DESC").fetchall()
        ]
        ev_count = conn.execute(
            "SELECT COUNT(*) AS c FROM merge_events WHERE is_rolled_back = 0"
        ).fetchone()["c"]
        fail_streak, seq = get_current_global_fail_streak(conn)

    return {
        "version": "4.0.0",
        "rule_version": rules["version"],
        "rules": rules,
        "player_cards": cards,
        "db_stats": {
            "mode": cfg["database"]["mode"],
            "total_active_events": ev_count,
            "current_global_fail_streak": fail_streak,
            "recent_sequence": seq,
        },
        "deepseek": {
            "configured": bool(ds.get("api_key")),
            "masked_key": (ds["api_key"][:7] + "..." + ds["api_key"][-4:]) if ds.get("api_key") else "",
            "base_url": ds.get("base_url"),
            "default_model": ds.get("default_model"),
            "pro_model": ds.get("pro_model"),
            "default_thinking": ds.get("default_thinking"),
            "default_reasoning_effort": ds.get("default_reasoning_effort"),
        },
    }


@app.get("/api/v3/deepseek/balance")
async def get_balance():
    return await query_deepseek_balance()


@app.post("/api/v3/deepseek/config")
async def update_deepseek_cfg(req: DeepSeekConfigUpdate, x_admin_token: Optional[str] = Header(None)):
    if resolve_role("maintainer", x_admin_token) != "maintainer":
        raise HTTPException(403, "需要维护者令牌")
    cfg = save_runtime_deepseek_config(req.model_dump(exclude_none=True))
    ds = cfg["deepseek"]
    return {
        "configured": bool(ds.get("api_key")),
        "masked_key": (ds["api_key"][:7] + "..." + ds["api_key"][-4:]) if ds.get("api_key") else "",
        "base_url": ds.get("base_url"),
        "default_model": ds.get("default_model"),
        "default_thinking": ds.get("default_thinking"),
        "default_reasoning_effort": ds.get("default_reasoning_effort"),
    }


@app.post("/api/v3/cards")
async def upsert_player_card(req: PlayerCardUpsert):
    cid = req.card_id or f"card_{uuid.uuid4().hex[:10]}"
    if req.player_id:
        player = market.CATALOG.get(req.player_id)
        if not player:
            raise HTTPException(422, "未知球星版本")
        cid = next((k for k, v in market.PRESETS.items() if v == req.player_id), "ol2_" + req.player_id)
        kind = {"1": "现役", "2": "复刻", "3": "历史", "6": "收藏"}.get(player["ct"], "其他")
        version = player.get("series") or kind
        req.card_series = "showcase" if version == "陈列室" else {"1":"current", "2":"replica", "6":"collection"}.get(player["ct"], "historic")
        req.player_name = player["name"].replace(".", "·") + " · " + version
        if player["cv"] != "0":
            req.player_name += " " + player["cv"]
        req.position = player["pos"]
        req.ovr_max = player["ovr"] or 0
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO player_cards (card_id, player_name, card_series, position, ovr_max, prices_by_rank_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(card_id) DO UPDATE SET
                player_name = excluded.player_name,
                card_series = excluded.card_series,
                position = excluded.position,
                ovr_max = excluded.ovr_max,
                prices_by_rank_json = excluded.prices_by_rank_json,
                updated_at = excluded.updated_at
            """,
            (
                cid,
                req.player_name,
                req.card_series,
                req.position,
                req.ovr_max,
                "{}",
                now,
            ),
        )
    return {"card_id": cid, "updated_at": now}


@app.get("/api/v3/playbooks")
async def arena_playbooks(main: int = Query(ge=0, le=64), cards: int = Query(ge=0, le=500),
                          embryo: int = Query(0, ge=0, le=63)):
    with get_conn() as conn:
        histories = attempt_history(conn)
    result = generate_dynamic_playbooks(main, cards, embryo, histories=histories)
    result["refresh_at"] = min((h["refresh_at"] for h in histories.values()), default=None)
    return result


@app.post("/api/v3/calculate")
async def calculate_tactical_snapshot(req: CalculateRequest):
    rules = load_rules()
    main_rank = req.main_rank
    sub_count = req.sub_count
    sub_rank = req.sub_rank

    if req.natural_query:
        parsed = parse_natural_query(req.natural_query)
        if parsed:
            main_rank = parsed["main_rank"]
            sub_rank = parsed["sub_rank"]
            sub_count = parsed["sub_count"]

    if req.main_equiv is not None and req.main_equiv >= 2 and not req.natural_query:
        main_rank = equiv_to_card_state(req.main_equiv)["rank"]
    gate = validate_and_route(main_rank, sub_count, sub_rank=sub_rank, rules=rules)
    if not gate["valid"]:
        raise HTTPException(status_code=400, detail=gate["error"])

    from app.engine.math_core import compute_starred_lucky_prob
    resolved_main_eq = rank_star_to_equiv(main_rank, req.main_stars)
    if req.main_equiv is not None and not req.natural_query:
        resolved_main_eq = req.main_equiv
    st = equiv_to_card_state(resolved_main_eq)
    gap = st["gap_to_next_rank"] if st["rank"] == main_rank else 2 ** (main_rank - 1)
    starred = st["rank"] == main_rank and resolved_main_eq != rank_star_to_equiv(main_rank, 0)
    if starred:
        n = gate["sub_count"]
        gate.update(upgrade_full_need=gap, official_prob=compute_starred_lucky_prob(resolved_main_eq, n),
                    bucket=f"{st['label']}+{equiv_to_card_state(n)['label']}")
        if n >= gap:
            gate.update(mode="star_100", mode_label="满额升星", guard_notice="达到当前星级缺口，确定升突。")

    quote, prices_int = await market.price_inputs(req.card_id)

    with get_conn() as conn:
        prob_lookup = get_all_prob_lookup(conn)
        histories = attempt_history(conn)
        rel_map = get_reliability_map(conn)
        global_fail_streak, recent_seq = get_current_global_fail_streak(conn)

        bucket = gate["bucket"]
        post_row = conn.execute(
            "SELECT * FROM bucket_posteriors WHERE bucket = ?", (bucket,)
        ).fetchone()
        s_bin = streak_to_bin(global_fail_streak)
        cond_row = conn.execute(
            "SELECT * FROM streak_transition_stats WHERE bucket = ? AND streak_bin = ?",
            (bucket, s_bin),
        ).fetchone()

    p0 = float(gate["official_prob"]) if gate["official_prob"] is not None else 0.0
    if gate["mode"] == "lucky_breakthrough" and post_row:
        p_hat = float(post_row["p_hat"])
        eff_n = float(post_row["effective_n"])
        raw_trials = int(post_row["raw_trials"])
        drift_alert = bool(post_row["drift_alert"])
    else:
        p_hat = p0
        eff_n = 0.0
        raw_trials = 0
        drift_alert = False

    cond_prob = float(cond_row["shrunk_prob"]) if cond_row else None
    target_rank = max(main_rank + 1, min(7, req.target_rank))

    comparison = histories.get(bucket) if gate["mode"] == "lucky_breakthrough" else None
    p_hat = comparison["prediction"] if comparison else p0
    probability_panel = {
        "comparison": {k:v for k,v in comparison.items() if k not in ("paths","path")} if comparison else None,
        "bucket": bucket,
        "mode": gate["mode"],
        "mode_label": gate["mode_label"],
        "official_prob": p0,
        "calibrated_prob": p_hat,
        "conditional_streak_prob": round(cond_prob, 4) if cond_prob is not None else None,
        "current_global_fail_streak": global_fail_streak,
        "recent_sequence": recent_seq,
        "upgrade_full_need": gate["upgrade_full_need"],
        "current_sub_count": gate["sub_count"],
        "sample_n": raw_trials,
        "sample_insufficient": eff_n < 5.0,
        "drift_alert": drift_alert,
        "streak_notice": "连败是历史统计，不提升预测概率。",
    }

    p_for_calc = p_hat if (gate["mode"] == "lucky_breakthrough" and p_hat > 0) else max(p0, 1.0)
    p_off_for_calc = p0 if p0 > 0 else 1.0

    stage_lookup = prob_lookup
    if starred:
        stage_lookup = prob_lookup.copy()
        for n in range(1, gap + 1):
            label = f"{st['label']}+{equiv_to_card_state(n)['label']}"
            stage_lookup[f"{main_rank}+{n}"] = prob_lookup.get(label, compute_starred_lucky_prob(resolved_main_eq, n))
        quote = None  # No distinct order book for partial star progress.
    ev_panel = compute_dual_ev(
        remaining_gap=gap,
        main_rank=main_rank,
        sub_count=gate["sub_count"],
        p_use=p_for_calc,
        p_official=p_off_for_calc,
        prices_wan=prices_int,
        tax_rate=req.tax_rate,
    )

    strategy_fork = build_strategy_fork(
        remaining_gap=gap,
        main_rank=main_rank,
        sub_count=gate["sub_count"],
        target_rank=target_rank,
        owned_1_cards=req.owned_1_cards,
        prob_lookup=stage_lookup,
        p_current=p_for_calc,
        reliability_map=rel_map,
        pad_cond_prob=cond_prob,
        pre_fail_streak=global_fail_streak,
    )

    stop_loss = compute_stop_loss_panel(
        remaining_gap=gap,
        main_rank=main_rank,
        sub_count=gate["sub_count"],
        target_rank=target_rank,
        owned_1_cards=req.owned_1_cards,
        prob_lookup=stage_lookup,
    )

    stage_plan = {r: (gate["sub_count"] if r == main_rank else max(1, (2 ** (r - 1)) // 2)) for r in range(main_rank, target_rank)}
    markov_res = solve_absorbing_markov_chain(
        start_rank=main_rank,
        target_rank=target_rank,
        stage_sub_counts=stage_plan,
        prob_lookup=stage_lookup,
        p1_wan=prices_int[1],
    )

    dp_tree = solve_bellman_optimal_tree(
        prices_wan=prices_int,
        prob_lookup=prob_lookup,
        target_rank=target_rank,
    )

    mc_res = run_vectorized_monte_carlo(
        remaining_gap=gap,
        main_rank=main_rank,
        sub_count=gate["sub_count"],
        p_use=p_for_calc,
        p1_wan=prices_int[1],
        main_price_wan=prices_int.get(main_rank, 0.0),
        target_price_wan=prices_int.get(main_rank + 1, 0.0),
        trials=10000,
    )

    dyn_playbooks = generate_dynamic_playbooks(
        main_equiv=resolved_main_eq,
        owned_1_cards=req.owned_1_cards,
        sub_embryo_equiv=req.sub_embryo_equiv,
        global_fail_streak=global_fail_streak, histories=histories,
    )

    snapshot = to_pure_python({
        "player_name": req.player_name,
        "card_series": req.card_series,
        "rule_version": rules["version"],
        "gatekeeper": gate,
        "probability_panel": probability_panel,
        "ev_panel": ev_panel,
        "strategy_fork_panel": strategy_fork,
        "stop_loss_panel": stop_loss,
        "markov_chain": markov_res,
        "dp_optimal_tree": dp_tree,
        "monte_carlo": mc_res,
        "dynamic_playbooks": dyn_playbooks,
        "selected_plan": next((plan for plan in dyn_playbooks["playbooks"]
                               if plan["id"] == req.selected_plan), None),
    })
    snapshot["market"] = quote
    if not quote:
        snapshot["dp_optimal_tree"] = None
        snapshot = market.card_metrics(snapshot)
    sig = snapshot_signature(snapshot)
    calc_id = f"calc_{uuid.uuid4().hex[:14]}"
    snapshot["calc_id"] = calc_id
    snapshot["sha256_sig"] = sig

    rag = to_pure_python(retrieve_hybrid_evidence(
        bucket=bucket,
        main_rank=main_rank,
        sub_count=gate["sub_count"],
        current_fail_streak=global_fail_streak,
    ))
    snapshot["rag_preview"] = rag
    snapshot["deterministic_brief"] = build_deterministic_template_explanation(snapshot, rag)

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO calculation_logs (calc_id, ts, input_json, snapshot_json, snapshot_sha256, rule_version)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                calc_id,
                utc_now_iso(),
                json.dumps(req.model_dump(), ensure_ascii=False),
                json.dumps(snapshot, ensure_ascii=False, default=str),
                sig,
                rules["version"],
            ),
        )

    return snapshot


class ChatSequence(BaseModel):
    unit_price: int | None = Field(default=None, strict=True, ge=1, le=1000000000)
    card_id: str | None = Field(default=None, max_length=200)
    player_name: str | None = Field(default=None, max_length=200)
    request_id: uuid.UUID
    question: str = Field(min_length=1, max_length=2000)


@app.post("/api/v3/agent/records")
def confirm_chat_sequence(req: ChatSequence):
    try:
        records = agent_coach.confirmable(req.question)
        if not records:
            raise ValueError("没有可确认的实盘，请按组合和成败顺序填写")
        return record_sequence(records, req.request_id.hex, "player", unit_price=req.unit_price,
                               card_id=req.card_id, player_name=req.player_name)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def coach_events(result):
    events = [{"type": "content_delta", "delta": result["answer"]}]
    if result["records"]:
        events.append({"type": "record_preview","count":len(result["records"]),"request_id":str(uuid.uuid4())})
    events.append({"type":"done","mode":"personal_coach"})
    for event in events:
        yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"


@app.post("/api/v3/agent/stream")
async def stream_agent_analysis(req: AgentStreamRequest):
    snapshot = req.snapshot
    if req.calc_id:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT snapshot_json FROM calculation_logs WHERE calc_id = ?",
                (req.calc_id,),
            ).fetchone()
            if row:
                snapshot = json.loads(row["snapshot_json"])

    budget = req.owned_1_cards
    if budget is None:
        budget = (snapshot or {}).get("dynamic_playbooks", {}).get("owned_1_cards", 0)
    try:
        result = agent_coach.plan_question(req.question, req.history, budget)
    except ValueError as exc:
        result = {"answer":str(exc), "records":[]}
    if result:
        return StreamingResponse(coach_events(result), media_type="text/event-stream")
    if not snapshot:
        raise HTTPException(status_code=400, detail="缺少有效的计算快照 calc_id 或 snapshot。")

    if snapshot.get("market") and not market.is_fresh(snapshot["market"]["as_of"]):
        snapshot = market.card_metrics(snapshot)
        snapshot.update(market=None, dp_optimal_tree=None)
    gate = snapshot["gatekeeper"]
    prob = snapshot["probability_panel"]
    rag = retrieve_hybrid_evidence(
        bucket=gate["bucket"],
        main_rank=gate["main_rank"],
        sub_count=gate["sub_count"],
        current_fail_streak=int(prob.get("current_global_fail_streak", 0)),
        user_query=req.question,
    )

    return StreamingResponse(
        stream_deepseek_tactical_advice(
            snapshot=snapshot,
            rag=rag,
            user_question=req.question,
            model_override=req.model,
            thinking_mode=req.thinking_mode,
            reasoning_effort=req.reasoning_effort,
            history=req.history,
        ),
        media_type="text/event-stream",
    )


@app.post("/api/v3/feedback")
async def submit_feedback(
    req: FeedbackRequest,
    x_actor_role: Optional[str] = Header(default="player"),
    x_admin_token: Optional[str] = Header(default=None),
):
    role = resolve_role(x_actor_role, x_admin_token)
    try:
        return record_single_feedback(req.model_dump(), actor_role=role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v3/import/precheck")
async def api_import_precheck(req: BatchImportRequest):
    try:
        res = precheck_batch_import(req.content, fmt=req.format, filename=req.filename)
        res.pop("valid_records_ready", None)
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"导入预检解析失败: {exc}")


@app.post("/api/v3/import/commit")
async def api_import_commit(
    req: BatchImportRequest,
    x_actor_role: Optional[str] = Header(default="player"),
    x_admin_token: Optional[str] = Header(default=None),
):
    role = resolve_role(x_actor_role, x_admin_token)
    try:
        return commit_batch_import(
            req.content,
            fmt=req.format,
            filename=req.filename,
            batch_id=req.batch_id,
            actor_role=role,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"批量导入执行失败: {exc}")


@app.post("/api/v3/import/rollback/{batch_id}")
def api_import_rollback(
    batch_id: str,
    x_actor_role: Optional[str] = Header(default="player"),
    x_admin_token: Optional[str] = Header(default=None),
):
    role = resolve_role(x_actor_role, x_admin_token)
    try:
        return rollback_import_batch(batch_id, actor_role=role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v3/audit/overview")
async def api_audit_overview(
    bucket: Optional[str] = Query(default=None),
    limit: int = Query(default=40, ge=5, le=200),
    x_actor_role: Optional[str] = Header(default="player"),
    x_admin_token: Optional[str] = Header(default=None),
):
    role = resolve_role(x_actor_role, x_admin_token)
    return get_audit_overview(actor_role=role, bucket_filter=bucket, limit_events=limit)


@app.post("/api/v3/multimodal/ocr")
async def api_ocr_screenshot(request: Request):
    try:
        ctype = request.headers.get("content-type", "")
        if "application/json" in ctype:
            payload = await request.json()
            raw = base64.b64decode(payload["base64"])
            fname = payload.get("filename") or "capture.png"
            mime = payload.get("mime_type") or "image/png"
        else:
            form = await request.form()
            up = form["file"]
            raw = await up.read()
            fname = getattr(up, "filename", None) or "capture.png"
            mime = getattr(up, "content_type", None) or "image/png"
        return await recognize_breakthrough_screenshot(raw, filename=fname, mime_type=mime)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v3/multimodal/asr")
async def api_asr_voice(request: Request):
    try:
        ctype = request.headers.get("content-type", "")
        if "application/json" in ctype:
            payload = await request.json()
            raw = base64.b64decode(payload["base64"])
            fname = payload.get("filename") or "voice.wav"
        else:
            form = await request.form()
            up = form["file"]
            raw = await up.read()
            fname = getattr(up, "filename", None) or "voice.wav"
        return await transcribe_voice_asr(raw, filename=fname)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v3/multimodal/tts")
async def api_tts_voice(req: TTSRequest):
    try:
        wav_bytes = await synthesize_tactical_tts(req.text, voice_id=req.voice_id)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v3/lab/analyze")
async def api_lab_analyze(req: CalculateRequest):
    """Full-stack Algorithm Lab endpoint: Monte Carlo, Survival Curve (Bold vs +1), DP Tree, and Star Matrix."""
    rules = load_rules()
    quote, prices_int = await market.price_inputs(req.card_id)
    main_rank = max(2, min(6, req.main_rank if req.main_rank >= 2 else 2))
    resolved_main_eq = req.main_equiv if req.main_equiv is not None else rank_star_to_equiv(main_rank, req.main_stars)
    st = equiv_to_card_state(resolved_main_eq)
    gap = max(1, st["gap_to_next_rank"])
    sub_n = max(1, min(gap - 1, req.sub_count))

    with get_conn() as conn:
        prob_lookup = get_all_prob_lookup(conn)

        histories = attempt_history(conn)

    from app.engine.math_core import compute_starred_lucky_prob, largest_clean_star_equiv
    p_use = compute_starred_lucky_prob(resolved_main_eq, sub_n)
    unit_p = compute_starred_lucky_prob(resolved_main_eq, 1)

    mc = run_vectorized_monte_carlo(
        seed=uuid.uuid4().int,
        remaining_gap=gap,
        main_rank=st["rank"],
        sub_count=sub_n,
        p_use=p_use,
        p1_wan=prices_int[1],
        main_price_wan=prices_int.get(st["rank"], 0.0),
        target_price_wan=prices_int.get(min(7, st["rank"] + 1), 0.0),
        trials=10000,
    )

    dp_tree = solve_bellman_optimal_tree(prices_wan=prices_int, prob_lookup=prob_lookup, target_rank=7)

    # Survival curve across inventory 1..gap comparing Bold Play (Starred Sub + Tail) vs Infinite +1
    max_b = min(32, gap)
    survival_curve = []
    for b in range(1, max_b + 1):
        if b >= gap:
            bold_p = 1.0
        else:
            big_sub = largest_clean_star_equiv(b, gap - 1)
            p_big = compute_starred_lucky_prob(resolved_main_eq, big_sub)
            rem = b - big_sub
            p_rem = 1.0 - ((1.0 - unit_p) ** rem) if rem > 0 else 0.0
            bold_p = round(1.0 - (1.0 - p_big) * (1.0 - p_rem), 4)
        inf_p = round(1.0 - ((1.0 - unit_p) ** b), 4)
        survival_curve.append({
            "cards": b,
            "bold_prob": bold_p,
            "infinite_plus1_prob": inf_p,
            "edge_pp": round((bold_p - inf_p) * 100.0, 2),
        })

    # Starred Main x Starred Sub Probability Matrix
    main_states = [2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56]
    sub_states = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28]
    matrix_rows = []
    for me in main_states:
        mst = equiv_to_card_state(me)
        cells = []
        for se in sub_states:
            if se >= mst["gap_to_next_rank"]:
                cells.append({"sub_equiv": se, "prob": 1.0, "mode": "star_100"})
            else:
                if me == rank_star_to_equiv(mst["rank"], 0):
                    key = f"{mst['rank']}+{se}"
                else:
                    key = f"{mst['label']}+{equiv_to_card_state(se)['label']}"
                cells.append({"sub_equiv": se, "prob": compute_starred_lucky_prob(me, se),
                              "mode": "lucky", "history": histories.get(key)})
        matrix_rows.append({"main_equiv": me, "main_label": mst["label"], "gap": mst["gap_to_next_rank"], "cells": cells})

    return to_pure_python({
        "main_state": st,
        "sub_equiv": sub_n,
        "p_use": p_use,
        "market": quote,
        "monte_carlo": mc if quote else market.card_metrics(mc),
        "dp_optimal_tree": dp_tree if quote else None,
        "survival_curve": survival_curve,
        "star_matrix": {
            "sub_headers": [{"equiv": se, "label": equiv_to_card_state(se)["label"]} for se in sub_states],
            "rows": matrix_rows,
        },
    })


@app.get("/api/v3/market/ev-scanner")
async def api_market_ev_scanner():
    """Scan all player cards in DB to find Positive-EV craft-vs-buy opportunities."""
    with get_conn() as conn:
        prob_lookup = get_all_prob_lookup(conn)
        rows = conn.execute("SELECT * FROM player_cards ORDER BY updated_at DESC").fetchall()

    ids = {market.player_id(r["card_id"]) for r in rows}
    feed = await market.quotes(sorted(ids.intersection(market.CATALOG)))
    results = []
    for r in rows:
        key = market.player_id(r["card_id"])
        quote = feed.get(key)
        if not quote:
            results.append({**{k: r[k] for k in ("card_id", "player_name", "card_series", "position", "ovr_max")},
                            "player_id": key, "prices": {}, "as_of": None, "best_route_summary": None})
            continue
        prices_raw = quote["prices"]
        prices_int = {int(k): float(v) for k, v in prices_raw.items()}
        dp = solve_bellman_optimal_tree(prices_wan=prices_int, prob_lookup=prob_lookup, target_rank=7)
        steps = dp["steps"]
        start = max(i for i, step in enumerate(steps) if step["strategy"] == "market_buy")
        mkt7 = prices_int.get(7, 0.0)
        opt7 = float(dp["optimal_total_wan"])
        savings = round(mkt7 - opt7, 1)
        roi_pct = round((savings / opt7) * 100.0, 1) if opt7 > 0 else 0.0
        # 6->7 single-hand EV with 1 card
        p6 = prices_int.get(6, 0.0)
        p1 = prices_int.get(1, 0.0)
        ev_6_plus_1 = round(0.03 * max(0.0, mkt7 - p6) - p1, 2)
        results.append({
            "card_id": r["card_id"],
            "player_name": r["player_name"],
            "card_series": r["card_series"],
            "position": r["position"],
            "ovr_max": r["ovr_max"],
            "prices": prices_raw,
            "player_id": key, "as_of": quote["as_of"],
            "market_7_wan": mkt7,
            "dp_optimal_7_wan": opt7,
            "savings_wan": savings,
            "roi_pct": roi_pct,
            "ev_6_plus_1_wan": ev_6_plus_1,
            "best_route_summary": " ➔ ".join(f"{s['rank']}突:{s['label']}" for s in steps[start:]),
        })
    results.sort(key=lambda x: x.get("savings_wan", -1), reverse=True)
    return {"cards": results, "feed_configured": market.configured()}


@app.get("/api/v3/events")
async def api_list_events(limit: int = Query(default=60, ge=1, le=200), bucket: Optional[str] = None):
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT event_id, ts, player_name, bucket, main_rank, sub_count, outcome,
                   strategy_id, pre_fail_streak, official_prob AS p0_at_event,
                   posterior_prob_at_time, context_note AS note, card_delta,
                   (SELECT unit_price FROM event_valuations v WHERE v.event_id=merge_events.event_id) AS unit_price
            FROM merge_events
            WHERE is_rolled_back = 0 AND (? IS NULL OR bucket = ?)
            ORDER BY ts DESC, created_at DESC, rowid DESC LIMIT ?
            """,
            (bucket or None, bucket or None, limit),
        ).fetchall()
    return {"events": [dict(r) for r in rows]}


@app.delete("/api/v3/events/{event_id}")
def api_delete_event(event_id: str):
    if not remove_event(event_id):
        raise HTTPException(status_code=404, detail="未找到有效实盘记录。")
    return {"status": "deleted", "event_id": event_id}


# Serve Frontend UI directly from FastAPI so single port 8008 delivers the full stack!
if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend_dist")
else:
    assets_dir = LEGACY_FRONTEND_DIR / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    app.mount("/css", StaticFiles(directory=str(LEGACY_FRONTEND_DIR / "css")), name="css")
    app.mount("/js", StaticFiles(directory=str(LEGACY_FRONTEND_DIR / "js")), name="js")
    @app.get("/data/rules_config.js")
    async def serve_rules_config():
        return FileResponse(str(LEGACY_FRONTEND_DIR / "data" / "rules_config.js"))

    @app.get("/")
    async def serve_index():
        return FileResponse(str(LEGACY_FRONTEND_DIR / "index.html"))
