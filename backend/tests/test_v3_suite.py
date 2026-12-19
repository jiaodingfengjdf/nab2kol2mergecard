"""Comprehensive Acceptance Test Suite for PRD V3.0 (All 13+ Acceptance Criteria)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

# Point SQLite to an isolated temp file during unit tests
_TMP_DB = Path(tempfile.gettempdir()) / "ol2_v3_test_suite.db"
if _TMP_DB.exists():
    _TMP_DB.unlink()

from app.config import load_rules
from app.db import database
from app.engine.math_core import (
    compute_dual_ev,
    solve_absorbing_markov_chain,
    solve_bellman_optimal_tree,
    validate_and_route,
)
from app.llm.deepseek_service import verify_no_hallucination
from app.rag.retriever import retrieve_hybrid_evidence
from app.services.feedback_import_audit import (
    commit_batch_import,
    get_audit_overview,
    precheck_batch_import,
    record_single_feedback,
    rollback_import_batch,
)


class TestOL2BreakthroughV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        database.get_sqlite_path = lambda: _TMP_DB
        if _TMP_DB.exists():
            _TMP_DB.unlink()
        database.init_db()
        cls.rules = load_rules()

    def test_01_official_probabilities_and_evs(self) -> None:
        # 1) 2突 + 1张1突 => 48%, EV = -0.04 张/手
        g21 = validate_and_route(2, 1, 1, self.rules)
        self.assertEqual(g21["mode"], "lucky_breakthrough")
        self.assertAlmostEqual(g21["official_prob"], 0.48)
        ev21 = compute_dual_ev(2, 1, 0.48, 0.48, {1: 100, 2: 200, 3: 400})
        self.assertAlmostEqual(ev21["ev_cards_official"], -0.04)

        # 2) 3突 + 3张1突 => 72%, EV = -0.12 张/手
        g33 = validate_and_route(3, 3, 1, self.rules)
        self.assertAlmostEqual(g33["official_prob"], 0.72)
        ev33 = compute_dual_ev(3, 3, 0.72, 0.72, {1: 100, 3: 400, 4: 800})
        self.assertAlmostEqual(ev33["ev_cards_official"], -0.12)

        # 3) 6突 + 31张1突 => 硬上限 93%, 6突 + 32张 => 100% 满额升星 (无 96% 幸运突破)
        g631 = validate_and_route(6, 31, 1, self.rules)
        self.assertAlmostEqual(g631["official_prob"], 0.93)
        g632 = validate_and_route(6, 32, 1, self.rules)
        self.assertEqual(g632["mode"], "star_upgrade")
        self.assertAlmostEqual(g632["official_prob"], 1.0)

    def test_02_high_rank_sub_card_gatekeeper(self) -> None:
        # 4突 + 3突副卡 => 必须拦截，不得套用 1突单卡幸运突破公式
        g4_sub3 = validate_and_route(4, 1, sub_rank=3, rules=self.rules)
        self.assertEqual(g4_sub3["mode"], "high_sub_upgrade")
        self.assertIsNone(g4_sub3["official_prob"])

    def test_03_single_feedback_clamp_and_rbac_hiding(self) -> None:
        res = record_single_feedback(
            {"bucket": "2+1", "outcome": "fail", "strategy_id": "one_shot", "strategy_feedback": "logic_suspect"},
            actor_role="player",
        )
        # Single step shift <= 0.5pp (0.005)
        self.assertLessEqual(abs(res["p_hat_after"] - res["p_hat_before"]), 0.0051)
        self.assertTrue(res["sample_insufficient"])

        # Player view MUST NOT expose alpha or beta
        player_audit = get_audit_overview(actor_role="player", bucket_filter="2+1")
        b_player = player_audit["buckets"][0]
        self.assertNotIn("alpha", b_player)
        self.assertNotIn("beta", b_player)

        # Maintainer view MUST expose alpha, beta, shrinkage_w
        maint_audit = get_audit_overview(actor_role="maintainer", bucket_filter="2+1")
        b_maint = maint_audit["buckets"][0]
        self.assertIn("alpha", b_maint)
        self.assertIn("beta", b_maint)
        self.assertIn("shrinkage_w", b_maint)

    def test_04_batch_import_precheck_idempotency_and_rollback(self) -> None:
        csv_data = "\n".join(
            [
                "record_id,timestamp,bucket,outcome,strategy_feedback,strategy_id,prediction,rule_version,note,source,batch_id",
                "b1,2026-12-18T12:01:00Z,3+3,success,logic_ok,one_shot,0.72,ol2-official-2026-v1,ok1,batch_import,",
                "b2,2026-12-18T12:02:00Z,3+3,fail,logic_suspect,one_shot,0.72,ol2-official-2026-v1,ok2,batch_import,",
                "b1,2026-12-18T12:01:00Z,3+3,success,logic_ok,one_shot,0.72,ol2-official-2026-v1,dup,batch_import,",
                "bad,,3+3,fail,,,,,,,",
            ]
        )
        pre = precheck_batch_import(csv_data)
        self.assertEqual(pre["total_rows"], 4)
        self.assertEqual(pre["valid_count"], 2)
        self.assertEqual(pre["duplicate_count"], 1)
        self.assertEqual(pre["invalid_count"], 1)

        rep = commit_batch_import(csv_data, actor_role="maintainer")
        bid = rep["batch_id"]

        rag_hit = retrieve_hybrid_evidence("3+3", 3, 3, current_fail_streak=1)
        self.assertGreaterEqual(rag_hit["same_bucket_total_events"], 2)

        # Later activity must survive an older batch rollback.
        record_single_feedback({"bucket":"3+3","outcome":"success","timestamp":"2026-12-18T13:00:00Z"})
        rb = rollback_import_batch(bid, actor_role="maintainer")
        self.assertEqual(rb["status"], "rolled_back")
        after_rb = get_audit_overview(actor_role="maintainer", bucket_filter="3+3")
        self.assertEqual(after_rb["buckets"][0]["sample_n"], 1)
        self.assertEqual(after_rb["buckets"][0]["success_count"], 1)

    def test_05_markov_dp_and_hallucination_guard(self) -> None:
        mk = solve_absorbing_markov_chain(2, 4, {2: 1, 3: 2}, {"2+1": 0.48, "3+2": 0.48}, p1_wan=18.0)
        self.assertGreater(mk["expected_total_1_cards"], 6.0)

        dp = solve_bellman_optimal_tree({1: 18, 2: 36, 3: 75, 4: 155, 5: 260, 6: 418, 7: 1150}, {}, 7)
        self.assertLessEqual(dp["optimal_total_wan"], 1150.0)

        bad_check = verify_no_hallucination("6突放32张有96%幸运突破概率，垫卡必出！", {})
        self.assertFalse(bad_check["passed"])

    def test_06_fastapi_routes_end_to_end(self) -> None:
        from fastapi.testclient import TestClient
        from app.main import app

        client = TestClient(app)
        r_index = client.get("/")
        self.assertEqual(r_index.status_code, 200)

        r_meta = client.get("/api/v3/meta")
        self.assertEqual(r_meta.status_code, 200)
        self.assertTrue(r_meta.json()["deepseek"]["configured"])

        r_calc = client.post(
            "/api/v3/calculate",
            json={"main_rank": 3, "sub_count": 3, "sub_rank": 1, "target_rank": 7, "owned_1_cards": 12},
        )
        self.assertEqual(r_calc.status_code, 200)
        snap = r_calc.json()
        self.assertAlmostEqual(snap["probability_panel"]["official_prob"], 0.72)
        self.assertAlmostEqual(snap["ev_panel"]["ev_cards_official"], -0.12)

    def test_07_star_system_and_dynamic_playbooks(self) -> None:
        from fastapi.testclient import TestClient
        from app.engine.math_core import (
            compute_starred_lucky_prob,
            equiv_to_card_state,
            generate_dynamic_playbooks,
            rank_star_to_equiv,
        )
        from app.main import app

        # 1) Exact OL2 Star-Up bijection checks
        self.assertEqual(rank_star_to_equiv(2, 1), 3)
        self.assertEqual(equiv_to_card_state(3)["label"], "2突1星")
        self.assertEqual(equiv_to_card_state(6)["label"], "3突1星")
        self.assertEqual(equiv_to_card_state(12)["label"], "4突2星")
        self.assertEqual(equiv_to_card_state(28)["label"], "5突3星")
        self.assertEqual(equiv_to_card_state(40)["label"], "6突1星")

        # 2) Generalized starred Lucky Breakthrough probabilities
        self.assertAlmostEqual(compute_starred_lucky_prob(4, 3), 0.72)    # 3突 + 2突1星 => 72%
        self.assertAlmostEqual(compute_starred_lucky_prob(32, 6), 0.18)   # 6突 + 3突1星 => 18%
        self.assertAlmostEqual(compute_starred_lucky_prob(32, 20), 0.60)  # 6突 + 5突1星 => 60%
        self.assertAlmostEqual(compute_starred_lucky_prob(56, 3), 0.36)   # 6突3星(缺口8) + 2突1星(3) => 36%

        # 3) User screenshot exact case: 6突(equiv=32) + 7张1突 => 4 dynamic playbooks
        plan = generate_dynamic_playbooks(32, 7, sub_embryo_equiv=0)
        pb_ids = [p["id"] for p in plan["playbooks"]]
        self.assertIn("sub_star_then_lucky", pb_ids)
        self.assertIn("infinite_plus_one", pb_ids)
        self.assertIn("sub_snowball_gamble", pb_ids)
        self.assertIn("main_star_lock_shortage", pb_ids)

        steady_pb = next(p for p in plan["playbooks"] if p["id"] == "sub_star_then_lucky")
        self.assertEqual(steady_pb["next_action"]["new_embryo_equiv"], 6)  # 6张先100%升星合出 3突1星

        # 4) API calculate & starred bucket feedback DB persistence
        client = TestClient(app)
        r_star_calc = client.post(
            "/api/v3/calculate",
            json={"main_rank": 6, "main_stars": 0, "main_equiv": 32, "sub_count": 6, "owned_1_cards": 7},
        )
        self.assertEqual(r_star_calc.status_code, 200)
        self.assertTrue(len(r_star_calc.json()["dynamic_playbooks"]["playbooks"]) >= 4)

        r_fb = client.post(
            "/api/v3/feedback",
            json={"bucket": "6突+3突1星", "outcome": "fail", "strategy_id": "sub_star_then_lucky"},
        )
        self.assertEqual(r_fb.status_code, 200)
        fb_data = r_fb.json()
        self.assertAlmostEqual(fb_data["p0"], 0.18)


    def test_08_dashboard_contracts(self):
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app)
        record_single_feedback({"bucket": "2+1", "outcome": "success", "note": "contract"}, actor_role="player")
        events = client.get("/api/v3/events?bucket=2%2B1&limit=1").json()["events"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["bucket"], "2+1")
        self.assertEqual(events[0]["p0_at_event"], 0.48)
        self.assertIn("posterior_prob_at_time", events[0])
        audit = client.get("/api/v3/audit/overview").json()
        self.assertGreater(audit["summary"]["total_active_events"], 0)
        self.assertIn("interpretation", audit["runs_test"])
        cards = client.get("/api/v3/market/ev-scanner").json()["cards"]
        self.assertTrue(cards)
        self.assertFalse(cards[0]["prices"])
        self.assertIsNone(cards[0]["best_route_summary"])
        endpoint = "/api/v3/events/" + events[0]["event_id"]
        self.assertEqual(client.delete(endpoint).status_code, 200)
        self.assertEqual(client.delete(endpoint).status_code, 404)
        after = client.get("/api/v3/audit/overview").json()
        self.assertEqual(sum(b["sample_n"] for b in after["buckets"]), audit["summary"]["total_active_events"] - 1)
        self.assertEqual(client.head("/data/ol2_tactical_v3.db").status_code, 404)


    def test_09_market_freshness_and_identity(self):
        from datetime import datetime, timezone, timedelta
        from app.services.market import checked_prices
        from fastapi.testclient import TestClient
        from app.main import app
        now = datetime.now(timezone.utc)
        prices = {str(i): i * 100 for i in range(1, 8)}
        listing = {"as_of": now.isoformat(), "lowest_wan": prices}
        self.assertEqual(checked_prices(listing, now), prices)
        self.assertFalse(checked_prices(listing, now + timedelta(seconds=61)))
        self.assertFalse(checked_prices(dict(listing, estimated=True), now))
        self.assertFalse(checked_prices(dict(listing, lowest_wan={"1": 1}), now))
        client = TestClient(app)
        body = {"player_name": "姚明", "player_id": "4567"}
        for _ in range(2):
            self.assertEqual(client.post("/api/v3/cards", json=body).json()["card_id"], "ol2_4567")
        players = client.get("/api/v3/meta").json()["player_cards"]
        matching = [p for p in players if p["player_id"] == "4567"]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["card_series"], "showcase")

    def test_10_star_gap_and_snowball(self):
        from app.engine.math_core import snowball_probability
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app)
        d = client.post("/api/v3/calculate", json={"main_equiv": 56, "sub_count": 3}).json()
        self.assertEqual(d["probability_panel"]["official_prob"], 0.36)
        self.assertEqual(d["ev_panel"]["ev_cards_official"], -0.12)
        self.assertEqual(d["probability_panel"]["upgrade_full_need"], 8)
        self.assertEqual(d["stop_loss_panel"]["survival_prob_now"], 1.0)
        self.assertEqual(d["stop_loss_panel"]["full_star_need_to_target"], 8)
        self.assertAlmostEqual(snowball_probability(32, 3, 0), 0.48*0.12 + 0.52*0.06)
        self.assertEqual(snowball_probability(32, 0, 16), 0.48)


    def test_11_arena_boundaries(self):
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app)
        for main, budget in [(0, 0), (1, 0), (2, 0), (3, 1), (32, 7), (56, 8), (64, 500)]:
            plans = client.get("/api/v3/playbooks", params={"main": main, "cards": budget}).json()
            for plan in plans["playbooks"]:
                action = plan["next_action"]
                if action:
                    self.assertLessEqual(action["cost_1_cards"], budget)
                    if action["action_type"].startswith("lucky"):
                        self.assertTrue(0 < action["prob"] < 1)
        result = client.get("/api/v3/playbooks?main=56&cards=1").json()
        single = next(p for p in result["playbooks"] if p["id"] == "infinite_plus_one")
        self.assertEqual(single["next_action"]["bucket"], "6突3星+1突")
        self.assertEqual(client.post("/api/v3/deepseek/config", json={}).status_code, 403)

    def test_12_mocked_quote_scanner(self):
        from unittest.mock import patch
        from datetime import datetime, timezone
        from fastapi.testclient import TestClient
        from app.main import app
        prices = {str(i): 10 * 2 ** i for i in range(1, 8)}
        now = datetime.now(timezone.utc).isoformat()
        with patch("app.services.market.quotes", return_value={"4788":{"prices":prices,"as_of":now}}):
            card = TestClient(app).get("/api/v3/market/ev-scanner").json()["cards"][0]
            self.assertEqual(card["market_7_wan"], prices["7"])
            self.assertIn("7突:", card["best_route_summary"])


    def test_13_prequential_learning(self):
        from app.engine.next_attempt import compare, repeated
        from app.engine.math_core import generate_dynamic_playbooks
        rows = [("2+1", outcome, 0.48) for outcome in ["fail","success"]*40]
        first = compare(rows[:1])["2+1"]
        self.assertEqual(first["fixed_brier"], first["dynamic_brier"])
        self.assertEqual(first["model"], "fixed")
        histories = compare(rows)
        h = histories["2+1"]
        self.assertEqual(h["model"], "dynamic")
        self.assertLess(h["prediction"], 0.48)
        self.assertAlmostEqual(repeated(h,0.48,2), 1-(1-h["rates"][0])*(1-h["rates"][1]))
        plans = generate_dynamic_playbooks(2,1,histories=histories)
        tap = next(p for p in plans["playbooks"] if p["id"]=="infinite_plus_one")
        self.assertEqual(tap["next_action"]["prob"], h["prediction"])
        reversed_pattern = rows + [("2+1","success",0.48)]*30
        changed = compare(reversed_pattern)["2+1"]
        self.assertTrue(changed["comparisons"][0]["reason"])
        self.assertEqual(changed["selected"], "sequence")
        import random
        rng = random.Random(19)
        noise = [("2+1", "success" if rng.random() < .48 else "fail", .48) for _ in range(400)]
        self.assertEqual(compare(rows + noise)["2+1"]["model"], "fixed")


    def test_14_prediction_reaches_arena_lab_and_agent(self):
        from fastapi.testclient import TestClient
        from app.main import app
        from unittest.mock import patch
        from app.engine.next_attempt import compare
        data = compare([("6+1", "success", .03)]*60)
        expected = data["6+1"]["prediction"]
        self.assertGreater(expected, .03)
        with patch("app.main.attempt_history", return_value=data):
            client = TestClient(app)
            plans = client.get("/api/v3/playbooks?main=32&cards=6").json()
            self.assertEqual(plans["recommended_id"], "infinite_plus_one")
            query = {"main_equiv":32, "sub_count":1, "owned_1_cards":6, "selected_plan":"infinite_plus_one"}
            snapshot = client.post("/api/v3/calculate",json=query).json()
            self.assertEqual(snapshot["selected_plan"]["next_action"]["prob"], expected)
            self.assertEqual(snapshot["probability_panel"]["calibrated_prob"], expected)
            self.assertIn("动态已启用",snapshot["deterministic_brief"])
            grid = client.post("/api/v3/lab/analyze",json=query).json()["star_matrix"]["rows"]
            row = next(r for r in grid if r["main_equiv"]==32)
            self.assertEqual(row["cells"][0]["history"]["prediction"],expected)


    def test_15_midnight_and_intervals(self):
        from app.engine.next_attempt import compare
        rows = [("5+8", "fail", .48, "2026-01-01T15:59:30Z")]
        for when, day, interval in [
            ("2026-01-01T23:59:59", "同日", "不足1分钟"),
            ("2026-01-02T00:00:30+08:00", "跨天", "1至10分钟"),
            ("2026-01-01T16:09:30Z", "跨天", "10至60分钟"),
            ("2026-01-02T00:59:30", "跨天", "1小时及以上"),
        ]:
            h = compare(rows, now=when)["5+8"]
            factors = {f["id"]: f for f in h["comparisons"]}
            self.assertEqual(factors["day"]["context"], day)
            self.assertEqual(factors["interval"]["context"], interval)
            self.assertEqual(h["prediction"], .48)
            self.assertEqual(factors["sequence"]["count"], 0)
        self.assertEqual(compare(rows, now="2025-12-31T00:00:00Z"), {})

    def test_16_intervals_are_paired_and_forecast_only_the_first_hand(self):
        from app.engine.next_attempt import compare, repeated
        from datetime import datetime, timedelta
        instant = datetime(2025,1,1,12)
        rows = []
        import random
        rng = random.Random(9)
        for _ in range(240):
            quick = rng.random() < .5
            instant += timedelta(seconds=20 if quick else 300)
            rows.append(("2+1", "success" if quick else "fail", .48, instant))
        h = compare(rows, now=instant+timedelta(seconds=10))["2+1"]
        self.assertEqual(h["selected"], "interval")
        self.assertGreater(h["prediction"], .8)
        self.assertEqual(h["paths"]["interval"][1], .48)
        factors = {f["id"]: f for f in h["comparisons"]}
        self.assertEqual(factors["interval"]["count"], 239)
        self.assertEqual(factors["sequence"]["count"], 237)
        self.assertEqual(factors["form"]["count"], 230)
        self.assertAlmostEqual(repeated(h,.48,2), 1-(1-h["prediction"])*(1-h["path"][1]))
        later = compare(rows, now=instant+timedelta(minutes=4))["2+1"]
        self.assertLess(later["prediction"], .2)
        self.assertEqual(later["comparisons"][2]["log_ratio"], factors["interval"]["log_ratio"])

    def test_17_import_delete_and_replay(self):
        from app.services.feedback_import_audit import attempt_history, remove_event
        csv = "timestamp,bucket,outcome\n2025-03-02T00:00:10+08:00,5+8,success\n2025-03-01T15:59:58Z,5+8,fail"
        report = commit_batch_import(csv)
        with database.get_conn() as conn:
            h = attempt_history(conn)["5+8"]
            self.assertEqual(h["recent"], "败成")
            self.assertEqual(h["comparisons"][1]["count"], 1)
            eid = conn.execute("SELECT event_id FROM merge_events WHERE batch_id=? AND outcome='success'",
                               (report["batch_id"],)).fetchone()[0]
        self.assertTrue(remove_event(eid))
        with database.get_conn() as conn:
            self.assertEqual(attempt_history(conn)["5+8"]["recent"], "败")
        rollback_import_batch(report["batch_id"])
        with database.get_conn() as conn:
            self.assertNotIn("5+8", attempt_history(conn))


    def test_18_offline_agent_uses_current_interval(self):
        from app.engine.next_attempt import compare
        from app.main import app
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        from datetime import datetime, timedelta
        import random
        import json
        now = datetime(2025, 2, 1, 12)
        rows = []
        rng = random.Random(5)
        for _ in range(180):
            quick = rng.random() < .5
            now += timedelta(seconds=20 if quick else 300)
            rows.append(("6+1", "success" if quick else "fail", .03, now))
        history = compare(rows, now=now+timedelta(seconds=15))
        with patch("app.main.attempt_history", return_value=history), patch(
            "app.llm.deepseek_service.load_settings", return_value={"deepseek":{}}):
            client = TestClient(app)
            snap = client.post("/api/v3/calculate", json={"main_equiv":32,"sub_count":1,
                "selected_plan":"infinite_plus_one","owned_1_cards":6}).json()
            plan = snap["selected_plan"]["next_action"]
            self.assertEqual(plan["comparison"]["selected"], "interval")
            response = client.post("/api/v3/agent/stream", json={"calc_id":snap["calc_id"],"question":"下一手？"})
            events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
            answer = "".join(e["delta"] for e in events if e["type"]=="content_delta")
            self.assertIn("采用 时间间隔",answer)
            self.assertIn(format(plan["prob"], ".2%"),answer)
            self.assertIn("推荐",answer)


    def test_19_cross_combination_learning(self):
        from app.engine.next_attempt import compare
        rows = []
        import random
        rng = random.Random(15)
        for _ in range(250):
            y = rng.choice(["success","fail"])
            rows.extend([("2+1",y,.48)]*3)
            rows.append(("4+3",y,.36))
        high = compare(rows,preview=[("2+1","success")]*3)["4+3"]
        low = compare(rows,preview=[("2+1","fail")]*3)["4+3"]
        self.assertEqual(high["selected"], "switch")
        self.assertGreater(high["prediction"], low["prediction"])
        self.assertEqual(high["path"][1:],low["path"][1:])
        self.assertEqual(high["count"],250)

    def test_20_agent_questions_and_costs(self):
        from app.services.agent_coach import plan_question, confirmable, threshold
        self.assertEqual(threshold(None,.48,.5),2)
        self.assertEqual(threshold(None,.48,.9),4)
        for q in ["2+1成功概率多少","2+1失败率","如果2+1连败3次，4+3呢","昨天2+1成败成"]:
            self.assertFalse(confirmable(q))
        example = plan_question("2+1连成三次，接下来点3+4或者2+4，成功和失败的概率多大",[],7)
        self.assertEqual(len(example["records"]),3)
        self.assertIn("只投入 2 张",example["answer"])
        self.assertIn("需补 4 张",example["answer"])
        self.assertIn("6 张额外底卡",plan_question("2冲4",[],7)["answer"])
        strategy = plan_question("5图合4图连败3次，现在有7张，下一手4+3",[],1)
        self.assertEqual(strategy["records"], [("5+8","fail")]*3)
        self.assertIn("可试 2 手",strategy["answer"])
        follow = plan_question("那只有5张呢", [{"role":"user","content":"4+3怎么点"}], 10)
        self.assertIn("可试 1 手",follow["answer"])

    def test_21_agent_confirmation_is_explicit_and_idempotent(self):
        import json
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app)
        question = "刚刚2+1成败成，3+1败败，接下来点4+3"
        def total():
            return client.get("/api/v3/audit/overview").json()["summary"]["total_active_events"]
        before = total()
        response = client.post("/api/v3/agent/stream",json={"question":question,"owned_1_cards":7})
        events = [json.loads(l[5:]) for l in response.text.splitlines() if l.startswith("data:")]
        preview = next(e for e in events if e["type"]=="record_preview")
        self.assertEqual(total(),before)
        body = {"question":question,"request_id":preview["request_id"]}
        for expected in (5,0):
            r = client.post("/api/v3/agent/records", json=body)
            self.assertEqual(r.json()["saved"],expected)
        self.assertEqual(total(),before+5)
        plans = client.get("/api/v3/playbooks?main=8&cards=0&embryo=3").json()
        action = plans["playbooks"][0]["next_action"]
        self.assertEqual(action["bucket"],"4+3")


    def test_22_follow_up_after_preview(self):
        from app.services.agent_coach import plan_question
        earlier = [{"role":"user","content":"2+1连成3次"},
                   {"role":"assistant","content":"前序预览（未写入）"}]
        answer = plan_question("那现在有5张，想点4+3", earlier, 12)
        self.assertFalse(answer["records"])
        self.assertIn("沿用上一轮未入库前序",answer["answer"])
        self.assertIn("可试 1 手",answer["answer"])


    def test_valuation_snapshots(self):
        from app.services.feedback_import_audit import record_sequence, remove_event
        from app.main import FeedbackRequest
        with self.assertRaises(ValueError):
            FeedbackRequest(bucket="2+1", outcome="success", unit_price=-1)
        base = dict(card_id="valuation-test", bucket="4+3")
        win = record_single_feedback(dict(base, outcome="success", unit_price=25000))
        loss = record_single_feedback(dict(base, outcome="fail", unit_price=10000))
        record_single_feedback(dict(base, outcome="fail"))
        self.assertEqual((win["net_contract"], loss["net_contract"]), (125000, -30000))

        def summary():
            return get_audit_overview(limit_events=1)["valuation"]["cards"]["valuation-test"]

        self.assertEqual(summary(), dict(card_id="valuation-test", total=3, priced=2, gain=125000, loss=30000))
        remove_event(win["event_id"])
        self.assertEqual(summary()["gain"], 0)
        def batch():
            return record_sequence([("2+1","fail")], "valuation", "player",
                                   card_id="valuation-test", unit_price=12345)
        self.assertEqual(batch()["net_contract"], -12345)
        self.assertTrue(batch()["duplicate"])
        self.assertEqual(summary()["loss"], 42345)


if __name__ == "__main__":
    unittest.main()
