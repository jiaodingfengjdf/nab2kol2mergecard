/**
 * NBA2K Online 2 · 合卡概率算法与智能博弈平台 V4.0
 * 全栈平台前端控制器：
 * - Workspace 1: 沉浸式 2KOL2 突破指挥大厅（真实球星立绘 + 五边形突数盾牌 + 六边形星槽 + 能量环 + 四大流派领航）
 * - Workspace 2: 算法仿真实验室（10,000次蒙特卡洛直方图 + 赌徒破产生存双曲线 + Bellman DP 路线 + 全星级概率热力矩阵）
 * - Workspace 3: 实盘数据库 & RAG 进化中心（贝叶斯台账 + 实时事件流增删 + CSV/JSON 幂等导入回滚）
 * - Workspace 4: 球星卡库 & 正期望套利扫描（全库 DP 套利排行 + 新增/编辑市价 + OCR 截图识卡）
 * - Slide-Over Drawer: DeepSeek V4.1-Flash / V4-Pro 流式 RAG 战术军师
 */

(function () {
  const $ = (id) => document.getElementById(id);

  // ---------------- OL2 精确突数 + 星级当量双射引擎 ----------------
  const BASE_EQ = { 1: 1, 2: 2, 3: 4, 4: 8, 5: 16, 6: 32, 7: 64 };
  const STAR_STEP = { 1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 6: 8, 7: 0 };
  const MAX_STARS = { 1: 0, 2: 1, 3: 1, 4: 3, 5: 3, 6: 3, 7: 0 };
  const CLEAN_STAR_EQUIVS = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64];

  // 官方 NBA 高清球星头像映射（离线或无图时自动回退高质感矢量剪影）
  const NBA_HEADSHOT_IDS = [
    ["亨弗里斯", "2743"],
    ["姚明", "2397"],
    ["欧文", "202681"],
    ["托尼", "2754"],
    ["贾瑞特", "1628386"],
    ["米切尔·罗宾逊", "1629011"],
    ["亚当斯", "203500"],
    ["詹姆斯", "2544"],
    ["科比", "977"],
    ["杜兰特", "201142"],
    ["库里", "201939"],
    ["约基奇", "203999"],
    ["文班", "1641705"],
  ];

  const FALLBACK_SILHOUETTE =
    "data:image/svg+xml;utf8," +
    encodeURIComponent(
      `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 160 120'>
        <defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'><stop offset='0%' stop-color='#1e3a8a'/><stop offset='100%' stop-color='#0f172a'/></linearGradient></defs>
        <rect width='160' height='120' fill='url(#g)'/>
        <circle cx='80' cy='42' r='22' fill='rgba(148,163,184,0.45)'/>
        <path d='M36 120 C36 82, 124 82, 124 120 Z' fill='rgba(148,163,184,0.38)'/>
      </svg>`
    );

  function getPortraitUrl(name) {
    const n = String(name || "");
    for (const [kw, id] of NBA_HEADSHOT_IDS) {
      if (n.includes(kw)) return `https://cdn.nba.com/headshots/nba/latest/1040x760/${id}.png`;
    }
    return FALLBACK_SILHOUETTE;
  }

  function rankStarToEquiv(rank, stars) {
    if (rank <= 0) return 0;
    if (rank >= 7) return 64;
    const s = Math.max(0, Math.min(MAX_STARS[rank], stars || 0));
    return BASE_EQ[rank] + s * STAR_STEP[rank];
  }

  function equivToState(eq) {
    const e = Math.max(0, Math.min(64, Math.floor(eq)));
    if (e === 0) return { equiv: 0, rank: 0, stars: 0, progress: 0, step: 1, nextEq: 2, gap: 2, label: "纯1突起手" };
    if (e >= 64) return { equiv: 64, rank: 7, stars: 0, progress: 0, step: 0, nextEq: 64, gap: 0, label: "7突(满突)" };
    if (e === 1) return { equiv: 1, rank: 1, stars: 0, progress: 0, step: 1, nextEq: 2, gap: 1, label: "1突" };
    const rank = Math.floor(Math.log2(e)) + 1;
    const base = BASE_EQ[rank];
    const nextEq = BASE_EQ[rank + 1];
    const step = STAR_STEP[rank];
    const maxS = MAX_STARS[rank];
    const offset = e - base;
    const stars = step > 0 ? Math.min(maxS, Math.floor(offset / step)) : 0;
    const prog = offset - stars * step;
    let label = `${rank}突` + (stars > 0 ? `${stars}星` : "");
    if (prog > 0) label += `(+${prog}/${step})`;
    return { equiv: e, rank, stars, progress: prog, step, nextEq, gap: nextEq - e, label };
  }

  function largestCleanSubEquiv(budget, maxCap) {
    const lim = Math.min(Math.floor(budget), Math.floor(maxCap));
    let best = 1;
    for (const c of CLEAN_STAR_EQUIVS) {
      if (c <= lim) best = c;
    }
    return best;
  }

  // ---------------- 全局平台状态 ----------------
  const state = {
    view: "arena",
    role: "player",
    adminToken: "",
    sound: true,
    cardId: "historic_humphries",
    playerName: "克里斯·亨弗里斯 (历史)",
    cardSeries: "historic",
    mainEquiv: 32,
    owned1Cards: 7,
    embryoEquiv: 0,
    selectedPlaybookId: null,
    undoStack: [],
    prices: {},
    dbBuckets: {},
    dbTotalEvents: 0,
    globalFailStreak: 0,
    currentPlaybooksData: null,
    currentActivePlaybook: null,
    snapshotTask: null,
    latestAudit: null,
    chatHistory: [],
    presets: [],
  };

  const VIEW_META = {
    arena: ["突破指挥大厅", "录入背包主卡星级与 1突底卡，实时领航每一步点击"],
    lab: ["算法仿真实验室", "10,000 次蒙特卡洛仿真 · 赌徒破产生存曲线 · Bellman DP 最省钱决策树"],
    dbhub: ["实盘库 & RAG 进化中心", "SQLite/PostgreSQL 全量实盘流水 · 贝叶斯后验校准 · 游程检验与批次导入"],
    armory: ["球星卡库 & 正期望套利扫描", "全库球星 1突→7突 合卡 vs 拍卖行直购套利空间实时扫描"],
  };

  function headers() {
    return {
      "Content-Type": "application/json",
      "X-Actor-Role": state.role,
      "X-Admin-Token": state.adminToken,
    };
  }

  function pushUndo() {
    state.undoStack.push({
      mainEquiv: state.mainEquiv,
      owned1Cards: state.owned1Cards,
      embryoEquiv: state.embryoEquiv,
      selectedPlaybookId: state.selectedPlaybookId,
    });
    if (state.undoStack.length > 30) state.undoStack.shift();
    $("btnUndoStep").disabled = false;
  }

  // ---------------- WebAudio 游戏反馈音效 ----------------
  let actx = null;
  function beep(type) {
    if (!state.sound) return;
    try {
      actx = actx || new (window.AudioContext || window.webkitAudioContext)();
      const t = actx.currentTime;
      if (type === "win") {
        [523, 659, 784, 1046].forEach((f, i) => {
          const o = actx.createOscillator();
          const g = actx.createGain();
          o.type = "triangle";
          o.frequency.setValueAtTime(f, t + i * 0.055);
          g.gain.setValueAtTime(0.12, t + i * 0.055);
          g.gain.exponentialRampToValueAtTime(0.001, t + i * 0.055 + 0.24);
          o.connect(g).connect(actx.destination);
          o.start(t + i * 0.055);
          o.stop(t + i * 0.055 + 0.25);
        });
      } else if (type === "lose") {
        const o = actx.createOscillator();
        const g = actx.createGain();
        o.type = "sawtooth";
        o.frequency.setValueAtTime(155, t);
        o.frequency.exponentialRampToValueAtTime(52, t + 0.26);
        g.gain.setValueAtTime(0.15, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.28);
        o.connect(g).connect(actx.destination);
        o.start(t);
        o.stop(t + 0.3);
      } else {
        const o = actx.createOscillator();
        const g = actx.createGain();
        o.frequency.setValueAtTime(760, t);
        g.gain.setValueAtTime(0.035, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.045);
        o.connect(g).connect(actx.destination);
        o.start(t);
        o.stop(t + 0.05);
      }
    } catch (_) {}
  }

  function escaped(value) {
    const span = document.createElement("span");
    span.textContent = String(value ?? "");
    return span.innerHTML.replaceAll('"',"&quot;");
  }

  function mdHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/^### (.+)$/gm, "<strong>$1</strong>")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code style='color:#7dd3fc;'>$1</code>")
      .replace(/\n/g, "<br/>");
  }

  // ---------------- 核心：四大流派动态规划器 ----------------
  let planController;
  async function loadPlans(signal) {
    const params = new URLSearchParams({main:state.mainEquiv,cards:state.owned1Cards,embryo:state.embryoEquiv});
    const response = await fetch("/api/v3/playbooks?" + params, {signal});
    if (!response.ok) throw Error("HTTP " + response.status);
    const data = await response.json();
    const playbooks = data.playbooks.map(p => {
      const a = p.next_action;
      const types = {star_up_main:"star_main",star_up_embryo:"star_embryo",
        lucky_main_plus_one:"lucky_plus1",lucky_main_with_embryo:"lucky_main_embryo",
        lucky_roll_embryo:"lucky_roll_embryo"};
      return {id:p.id,tag:p.badge,shortName:p.name,summary:p.summary,roadmap:p.roadmap,
        winProb:p.reach_next_rank_prob,nextAction:a ? {
          type:types[a.action_type],screen:a.ui_screen,title:a.title,flow:a.bucket || a.ui_screen,
          cost1:a.cost_1_cards,prob:a.prob,baseline:a.baseline,comparison:a.comparison,mainEq:a.main_equiv,subEq:a.sub_equiv_used,
          bucket:a.bucket,winMainEq:a.win_main_equiv,winEmbryoEq:a.win_embryo_equiv,
          newMainEq:a.new_main_equiv,newEmbryoEq:a.new_embryo_equiv
        } : null};
    });
    if (!playbooks.length) playbooks.push({id:"idle",shortName:data.headline,tag:"当前状态",
      summary:state.mainEquiv===64 ? "已满突，可重置背包" : "请补充材料",nextAction:null});
    return {playbooks,recommendedId:data.recommended_id,refreshAt:data.refresh_at};
  }

  const wan = amount => (amount / 10000).toLocaleString("zh-CN", {maximumFractionDigits:4}) + " 万";
  const signed = amount => amount == null ? "未计价" : (amount > 0 ? "+" : "") + wan(amount);
  function readPrice() {
    const input = $("unitPrice");
    return input.validity.valid && input.value ? Math.round(input.valueAsNumber * 10000) : null;
  }

  function refreshPrice() {
    const input = $("unitPrice");
    const key = "ol2.unitPrice." + state.cardId;
    if (input.dataset.key !== key) {
      input.dataset.key = key;
      input.value = localStorage.getItem(key) || "";
      $("liveActionToast").style.display = "none";
    }
    const price = readPrice();
    const act = state.currentActivePlaybook?.nextAction;
    let hint = "留空只记成败，按球星保存单价";
    if (!input.validity.valid) hint = "请输入 0.0001 至 100000 万，最多四位小数";
    else if (price && act?.type.startsWith("lucky_")) {
      const cost = price * act.subEq;
      hint = "成 " + signed(price * equivToState(act.mainEq).gap - cost) + "　炸 " + signed(-cost);
    } else if (price) hint = "已设单价，确定性升星无当量损耗";
    $("pricePreview").textContent = hint;
  }

  function renderValuation(id, title, data) {
    const {gain=0, loss=0, total=0, priced=0} = data || {};
    const net = gain - loss;
    $(id).innerHTML = '<b>' + title + '</b><strong class="' + (net<0?"neg":"pos") + '">' +
      (priced ? (net>0?"净赚 ":net<0?"净亏 ":"持平 ") + wan(Math.abs(net)) : "暂无计价记录") +
      '</strong><span class="pos">赚 ' + wan(gain) + '</span><span class="neg">亏 ' + wan(loss) +
      '</span><span>已计价 ' + priced + ' 手 · 未计价 ' + (total-priced) +
      ' 手</span><small>每手按净增减的 1 突张数 × 当时单价估算，未计价手数不参与盈亏。未扣交易税，非成交收益。</small>';
  }

  async function renderArena() {
    refreshPrice();
    renderValuation("cardValuation", "本球星累计", state.latestAudit?.valuation?.cards?.[state.cardId]);
    const mInfo = equivToState(state.mainEquiv);

    // 球星头像与卡片标签
    const img = $("playerPortrait");
    const card = state.presets.find(c=>c.card_id===state.cardId);
    img.alt = state.playerName;
    img.onerror = () => {img.onerror=null;img.src=FALLBACK_SILHOUETTE;};
    img.src = catalog[card?.player_id] ? "https://nba2kol2.info"+catalog[card.player_id].img : getPortraitUrl(state.playerName);
    state.prices = {};
    $("livePrice").textContent = "暂无实时挂单";
    $("cardSeriesTag").textContent =
      ({showcase:"SHOWCASE",current:"CURRENT",replica:"复刻",collection:"收藏"})[state.cardSeries] || "HISTORIC";

    // OL2 五边形突数盾牌 + 六边形星槽
    $("shieldRankNum").textContent = mInfo.rank === 0 ? "1" : String(mInfo.rank);
    $("mainEquivHint").textContent = `${mInfo.label} · ${mInfo.equiv} 张 1突当量`;
    $("altarGapPill").textContent =
      mInfo.rank >= 7 ? "已达 7突满突毕业！" : `距 ${mInfo.rank + 1 === 7 ? "7突满突" : mInfo.rank + 1 + "突"} 满额差 ${mInfo.gap} 张当量`;

    const hexBox = $("mainStarHexes");
    if (mInfo.rank >= 2 && mInfo.rank <= 6) {
      const maxS = MAX_STARS[mInfo.rank];
      hexBox.innerHTML = Array.from({ length: maxS }, (_, i) => {
        const starIdx = i + 1;
        const lit = mInfo.stars >= starIdx;
        return `<button class="hex-star-btn ${lit ? "lit" : ""}" data-star="${starIdx}" title="点击切换至 ${mInfo.rank}突${lit && mInfo.stars === starIdx ? starIdx - 1 : starIdx}星">★</button>`;
      }).join("");
      hexBox.querySelectorAll("button").forEach((b) => {
        b.addEventListener("click", () => {
          beep("tap");
          pushUndo();
          const clicked = Number(b.dataset.star);
          const nextS = mInfo.stars === clicked ? clicked - 1 : clicked;
          state.mainEquiv = rankStarToEquiv(mInfo.rank, nextS);
          renderArena();
        });
      });
    } else {
      hexBox.innerHTML = `<span style="font-size:11.5px;color:var(--muted);">${mInfo.rank >= 7 ? "满突毕业" : "基础起手"}</span>`;
    }

    // 主卡突数胶囊
    document.querySelectorAll("#mainRankTabs .r-pill").forEach((b) => {
      const r = Number(b.dataset.rank);
      b.classList.toggle("active", r === 0 ? mInfo.rank < 2 : mInfo.rank === r);
    });

    $("inpOwned1").value = String(state.owned1Cards);
    $("selEmbryo").value = String(CLEAN_STAR_EQUIVS.includes(state.embryoEquiv) ? state.embryoEquiv : 0);
    $("sideTotalEvents").textContent = `${state.dbTotalEvents} 手`;
    $("sideFailStreak").textContent = `${state.globalFailStreak} 手`;

    // 四大流派横向轻量切换条
    planController?.abort();
    planController = new AbortController();
    const {signal} = planController;
    state.currentActivePlaybook = null;
    state.snapshotTask = null;
    $("commandDeck").inert = true;
    let pbData;
    try {
      pbData = await loadPlans(signal);
      if (signal.aborted) return;
    } catch(error) {
      if (signal.aborted) return;
      $("playbookStrip").textContent = "打法计算失败，请检查连接并调整背包重试";
      $("navStepTitle").textContent = "当前操作已暂停";
      console.error(error);
      return;
    }
    $("commandDeck").inert = false;
    state.currentPlaybooksData = pbData;
    clearTimeout(renderArena.refresh);
    if (pbData.refreshAt) {
      const delay = Math.max(1000, Date.parse(pbData.refreshAt) - Date.now() + 200);
      renderArena.refresh = setTimeout(() => {
        if (state.view === "arena" && !feedbackPending) renderArena();
      }, delay);
    }
    if (!state.selectedPlaybookId || !pbData.playbooks.some((p) => p.id === state.selectedPlaybookId)) {
      state.selectedPlaybookId = pbData.recommendedId;
    }

    $("playbookStrip").innerHTML = pbData.playbooks
      .map((p) => {
        const isSel = p.id === state.selectedPlaybookId;
        const isRec = p.id === pbData.recommendedId;
        return `
        <div role="button" tabindex="0" aria-pressed="${isSel}" class="pb-pill ${isSel ? "selected" : ""}" data-pbid="${p.id}">
          <div class="pb-pill-top">
            <span class="pb-pill-tag">${isRec ? "★ 推荐 · " + p.tag : p.tag}</span>
            <span class="pb-pill-rate">${p.winProb == null ? "—" : (p.winProb * 100).toFixed(1) + "%"}</span>
          </div>
          <div class="pb-pill-name">${p.shortName}</div>
        </div>`;
      })
      .join("");

    $("playbookStrip").querySelectorAll(".pb-pill").forEach((el) => {
      el.onkeydown = e => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          el.click();
          document.querySelector(".pb-pill.selected")?.focus();
        }
      };
      el.addEventListener("click", () => {
        beep("tap");
        state.selectedPlaybookId = el.dataset.pbid;
        renderArena();
      });
    });

    const activePb = pbData.playbooks.find((p) => p.id === state.selectedPlaybookId) || pbData.playbooks[0];
    state.currentActivePlaybook = activePb;

    // 更新能量概率环 + 指挥卡 + KPI
    const act = activePb?.nextAction;
    const pNow = act ? act.prob : 0;
    const circumference = 2 * Math.PI * 76;
    $("ringProgress").style.strokeDashoffset = String(circumference * (1 - Math.max(0, Math.min(1, pNow))));
    $("ringPctVal").textContent = act ? `${(pNow * 100).toFixed(1)}%` : "--";
    $("ringModeLabel").textContent = act ? (pNow >= 1 ? "100% 升星" : "幸运突破") : "等待材料";
    $("altarSlotFlow").textContent = act ? act.flow : "请调整左侧背包材料";

    $("navUiScreen").textContent = act ? act.screen : "提示";
    $("navStepTitle").textContent = act ? act.title : activePb.shortName;
    $("navPlaybookDesc").textContent = activePb.summary;
    $("navRoadmapBox").innerHTML = (activePb.roadmap || [])
      .map((line, i) => `<div class="step-node ${line.startsWith("▶") || i === 0 ? "active" : ""}">${line}</div>`)
      .join("");

    if (!act) {
      $("navActionStarUp").style.display = "none";
      $("navActionLucky").style.display = "none";
    } else if (act.type === "star_main" || act.type === "star_embryo") {
      $("navActionStarUp").style.display = "flex";
      $("navActionLucky").style.display = "none";
    } else {
      $("navActionStarUp").style.display = "none";
      $("navActionLucky").style.display = "grid";
      $("btnExecWinSub").textContent =
        act.type === "lucky_roll_embryo"
          ? `胚子升至 ${equivToState(act.winEmbryoEq).label} · 写入数据库`
          : `主卡直达 ${equivToState(act.winMainEq).label} · 写入数据库`;
      $("btnExecLoseSub").textContent = `损耗 ${act.subEq} 当量 · 连黑+1并自动重算`;
    }

    // 底部 4 KPI
    const mainEq = act?.mainEq || (mInfo.rank >= 2 ? state.mainEquiv : 2);
    const subEq = act?.subEq || 1;
    const stM = equivToState(mainEq);
    const gap = Math.max(1, stM.gap);
    const bKey = act?.bucket || `${stM.rank}+${subEq}`;
    const model = act?.comparison;
    $("arenaComparison").innerHTML = model ? comparisonTable(model) :
      (act && pNow < 1 ? "这个组合暂无可用实盘，当前使用固定基准。" : "本步不涉及随机突破。选中幸运突破路线后可查看实盘预测。");
    const pHat = pNow;
    const fixed = act?.baseline ?? pNow;
    $("uiSampleBadge").textContent = !act ? "等待材料" : pNow >= 1 ? "确定性升星 · 无随机损耗" :
      `${bKey} · ${model?.count || 0} 手 · ${model?.model==="dynamic"?"动态预测":"固定基准"}`;
    $("kpiProbPair").textContent = act ? `${(fixed*100).toFixed(2)}% / ${(pNow*100).toFixed(2)}%` : "—";
    $("modelNotice").textContent = model ?
      `同组合 ${model.count} 手 · ${model.selected_name} · ${model.reason || "已启用"}` :
      (act && pNow<1 ? "暂无同组合实盘，采用固定概率" : "");
    $("kpiGapInfo").textContent = `${stM.label} 距下一突缺口 ${gap} 张`;

    const isLucky = act && pNow < 1;
    refreshPrice();
    const winNet = isLucky ? gap - subEq : 0;
    const loseNet = isLucky ? subEq : 0;
    const evCard = isLucky ? pHat * winNet - (1 - pHat) * loseNet : 0;
    $("kpiCardEv").textContent = `${evCard >= 0 ? "+" : ""}${evCard.toFixed(2)} 张`;
    $("kpiCardEv").className = "tel-v " + (evCard < 0 ? "neg" : "pos");
    $("kpiCardWinLose").textContent = isLucky ? `成净赚 +${winNet} / 炸亏 -${loseNet} 张` : "升星零卡数损耗";

    $("kpiWanEv").textContent = "—";
    $("kpiBreakEven").textContent = "暂无实时挂单，仅计算卡数";

    $("kpiStreakNum").textContent = `连黑 ${state.globalFailStreak} 手`;
    $("kpiStreakTip").textContent = "连黑仅记录历史，不代表下一手成功率提高";

    if (state.mainEquiv === 64) return;
    const task = state.snapshotTask = syncBackendSnapshot(mInfo, signal);
    $("btnExecLuckyWin").disabled = $("btnExecLuckyLose").disabled = feedbackPending;
    task.then(s => {
      if (task !== state.snapshotTask || !s) return;
      if (!s.market || !isLucky || mainEq !== state.mainEquiv) return;
      const expiry = Date.parse(s.market.as_of) + 60000 - Date.now();
      if (!(expiry > 0)) return;
      setTimeout(() => {
        if (task !== state.snapshotTask) return;
        state.prices = {};
        $("livePrice").textContent = "行情已过期";
        $("kpiWanEv").textContent = "—";
        $("kpiBreakEven").textContent = "等待新挂单";
      }, expiry);
      state.prices = s.market.prices;
      $("livePrice").textContent = "1突 " + state.prices[1] + " 万";
      $("kpiWanEv").textContent = s.ev_panel.ev_wan_calibrated + " 万";
      $("kpiBreakEven").textContent = "挂单时间 " + new Date(s.market.as_of).toLocaleTimeString();
    });
  }

  // ---------------- 执行升星 / 幸运突破（写库 + 自动推进） ----------------
  function execStarUp() {
    const act = state.currentActivePlaybook?.nextAction;
    if (!act || !act.type.startsWith("star_") || act.cost1 > state.owned1Cards) return;
    beep("win");
    pushUndo();
    state.owned1Cards = Math.max(0, state.owned1Cards - (act.cost1 || 0));
    if (state.selectedPlaybookId === "main_star_lock_then_lucky") state.selectedPlaybookId = null;
    state.mainEquiv = act.newMainEq;
    state.embryoEquiv = act.newEmbryoEq;
    showToast(`✓ 已完成 100% 升星！当前主卡【${equivToState(state.mainEquiv).label}】、余 ${state.owned1Cards} 张 1突` +
      (state.embryoEquiv > 0 ? `、副卡【${equivToState(state.embryoEquiv).label}】` : "") + "。");
    renderArena();
  }

  let feedbackPending = false;
  async function execLucky(outcome) {
    if (feedbackPending) return;
    const act = state.currentActivePlaybook?.nextAction;
    if (!act || !act.type.startsWith("lucky_") || act.cost1 > state.owned1Cards) return;
    if (!$("unitPrice").reportValidity()) return;
    const unit_price = readPrice();
    let settlement;
    pushUndo();
    if (outcome === "success") {
      beep("win");
      $("commandDeck").classList.remove("win-burst");
      void $("commandDeck").offsetWidth;
      $("commandDeck").classList.add("win-burst");
    } else {
      beep("lose");
      document.body.classList.remove("shake");
      void document.body.offsetWidth;
      document.body.classList.add("shake");
    }

    const prevMainEq = act.mainEq;
    const usedSubEq = act.subEq;
    const bucketKey = act.bucket;
    const playedPlan = state.selectedPlaybookId;
    if (act.type === "lucky_main_embryo" && outcome === "fail") state.selectedPlaybookId = "infinite_plus_one";

    if (act.type === "lucky_main_embryo") {
      state.embryoEquiv = 0;
      if (outcome === "success") state.mainEquiv = act.winMainEq;
    } else if (act.type === "lucky_plus1") {
      state.owned1Cards = Math.max(0, state.owned1Cards - 1);
      if (outcome === "success") state.mainEquiv = act.winMainEq;
    } else if (act.type === "lucky_roll_embryo") {
      state.owned1Cards = Math.max(0, state.owned1Cards - (act.cost1 || 0));
      if (outcome === "success") state.embryoEquiv = act.winEmbryoEq;
    }

    feedbackPending = true;
    $("btnExecLuckyWin").disabled = $("btnExecLuckyLose").disabled = true;
    try {
      const stM = equivToState(prevMainEq);
      const p1 = Number(state.prices[1] || 0);
      const spread = Number((state.prices[Math.min(7, stM.rank + 1)] || 0) - (state.prices[stM.rank] || 0));
      const r = await fetch("/api/v3/feedback", {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          bucket: bucketKey,
          main_equiv: prevMainEq,
          sub_equiv: usedSubEq,
          outcome,
          strategy_id: playedPlan === "infinite_plus_one" ? "split" : "one_shot",
          prediction: act.prob,
          player_name: state.playerName,
          card_id: state.cardId,
          unit_price,
          p1_wan: p1,
          spread_wan: spread,
          note: `流派:${playedPlan}`,
        }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      settlement = signed((await r.json()).net_contract);
      await syncDbMeta();
    } catch (error) {
      renderArena();
      console.error("实盘同步失败", error);
      showToast("已按本手结果更新本地库存，未确认入库，请先核对实盘记录，避免重复提交。");
      return;
    } finally {
      feedbackPending = false;
      $("btnExecLuckyWin").disabled = $("btnExecLuckyLose").disabled = false;
    }

    showToast(
      outcome === "success"
        ? `✓ 成了！本手 ${settlement}，已写入实盘库，当前状态自动推进至【${equivToState(state.mainEquiv).label}】！`
        : `✕ 炸了！本手 ${settlement}，已写入实盘库（全局连黑 ${state.globalFailStreak} 手），已按剩余 ${state.owned1Cards} 张 1突重算最优下一步！`
    );
    renderArena();
  }

  function showToast(msg) {
    const t = $("liveActionToast");
    t.style.display = "block";
    t.textContent = msg;
  }

  // ---------------- Workspace 2: 算法仿真实验室（Canvas 高阶图表渲染） ----------------
  let labRequest;
  let labRuns = 0;
  async function loadAlgorithmLab() {
    labRequest?.abort();
    const controller = labRequest = new AbortController();
    const button = $("btnRunLab");
    const status = $("labRunStatus");
    button.disabled = true;
    button.textContent = "仿真中…";
    status.textContent = "正在重新抽样 10,000 次";
    const timeout = setTimeout(() => controller.abort(), 15000);
    const mInfo = equivToState(state.mainEquiv);
    const subN = Math.max(1, Math.min(Math.max(1, mInfo.gap - 1), state.embryoEquiv || largestCleanSubEquiv(Math.max(1, state.owned1Cards), Math.max(1, mInfo.gap - 1))));
    $("labContextTitle").textContent = `当前仿真：${state.playerName} · 主卡【${mInfo.label}】+ 副卡【${equivToState(subN).label}】`;

    try {
      const r = await fetch("/api/v3/lab/analyze", {
        signal: controller.signal,
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          main_rank: Math.max(2, Math.min(6, mInfo.rank || 2)),
          main_stars: mInfo.stars,
          main_equiv: Math.max(2, Math.min(63, state.mainEquiv || 2)),
          sub_count: subN,
          sub_rank: 1,
          target_rank: 7,
          owned_1_cards: state.owned1Cards,
          card_id: state.cardId,
        }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      if (controller !== labRequest) return;
      drawSurvivalChart($("chartSurvival"), data.survival_curve || []);
      drawMonteCarloChart($("chartMonteCarlo"), data.monte_carlo || {});
      clearTimeout(loadAlgorithmLab.expire);
      if (data.market) loadAlgorithmLab.expire = setTimeout(() => renderDpTree({}),
        Math.max(0,Date.parse(data.market.as_of)+60000-Date.now()));
      renderDpTree(data.dp_optimal_tree || {});
      renderStarMatrix(data.star_matrix, data.main_state.equiv, data.sub_equiv);
      status.textContent = `第 ${++labRuns} 轮完成 · ${new Date().toLocaleTimeString()} · 平均耗卡 ${data.monte_carlo.avg_1_cards} 张`;
    } catch (error) {
      if (controller !== labRequest) return;
      console.error("精算分析加载失败", error);
      status.textContent = (controller.signal.aborted ? "计算超时" : "计算失败") + "，图表未更新，请点击重试";
    } finally {
      clearTimeout(timeout);
      if (controller === labRequest) {
        button.disabled = false;
        button.textContent = "重新运行 10,000 次蒙特卡洛仿真";
      }
    }
  }

  function drawSurvivalChart(canvas, pts) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (!pts.length) return;

    const pad = { l: 46, r: 22, t: 24, b: 36 };
    const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;

    // Gridlines
    ctx.strokeStyle = "rgba(148,163,184,0.14)";
    ctx.fillStyle = "#7c8fb0";
    ctx.font = "11px sans-serif";
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ch * i) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
      ctx.fillText(`${100 - i * 25}%`, 8, y + 4);
    }

    const xOf = (idx) => pad.l + (cw * idx) / Math.max(1, pts.length - 1);
    const yOf = (val) => pad.t + ch * (1 - Math.max(0, Math.min(1, val)));

    // Bold Play Area + Line (Cyan)
    ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(p.bold_prob)) : ctx.lineTo(xOf(i), yOf(p.bold_prob))));
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 3;
    ctx.stroke();

    // Infinite +1 Line (Red dashed)
    ctx.beginPath();
    ctx.setLineDash([6, 4]);
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(p.infinite_plus1_prob)) : ctx.lineTo(xOf(i), yOf(p.infinite_plus1_prob))));
    ctx.strokeStyle = "#fb7185";
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.setLineDash([]);

    // X labels & max edge
    let maxEdge = 0;
    pts.forEach((p, i) => {
      if (p.edge_pp > maxEdge) maxEdge = p.edge_pp;
      if (i === 0 || i === pts.length - 1 || i % Math.max(1, Math.floor(pts.length / 6)) === 0) {
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(`${p.cards}张`, xOf(i) - 10, H - 12);
      }
    });
    $("labMaxEdgeBadge").textContent = `副卡合大最大胜率优势 +${maxEdge.toFixed(1)}%`;

    // Legend
    ctx.fillStyle = "#38bdf8"; ctx.fillRect(pad.l + 10, 8, 12, 3);
    ctx.fillStyle = "#e2e8f0"; ctx.fillText("Bold 副卡合大一发流", pad.l + 26, 13);
    ctx.fillStyle = "#fb7185"; ctx.fillRect(pad.l + 165, 8, 12, 3);
    ctx.fillStyle = "#e2e8f0"; ctx.fillText("无限 +1 单点流", pad.l + 181, 13);
  }

  function drawMonteCarloChart(canvas, mc) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const hist = mc.histogram || [];
    if (!hist.length) return;

    $("labMcSummary").textContent = `P10欧皇: ${mc.p10_cards}张 · P50中位: ${mc.p50_cards}张 · P90非酋: ${mc.p90_cards}张 · 跑赢满额升星率 ${(mc.beat_star_upgrade_rate * 100).toFixed(1)}%`;
    $("labCvarBadge").textContent = `CVaR95 极值: ${mc.cvar_95_cards} 张`;

    const pad = { l: 44, r: 18, t: 22, b: 36 };
    const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
    const maxR = Math.max(...hist.map((b) => b.ratio), 0.01);
    const barW = (cw / hist.length) * 0.72;

    hist.forEach((b, i) => {
      const x = pad.l + (cw / hist.length) * i + (cw / hist.length - barW) / 2;
      const bh = (b.ratio / maxR) * ch;
      const y = pad.t + ch - bh;

      const grad = ctx.createLinearGradient(0, y, 0, pad.t + ch);
      if (b.exceeds_full_star) {
        grad.addColorStop(0, "#f43f5e");
        grad.addColorStop(1, "rgba(225,29,72,0.25)");
      } else {
        grad.addColorStop(0, "#38bdf8");
        grad.addColorStop(1, "rgba(37,99,235,0.25)");
      }
      ctx.fillStyle = grad;
      ctx.fillRect(x, y, barW, bh);

      ctx.fillStyle = "#94a3b8";
      ctx.font = "10.5px sans-serif";
      ctx.fillText(`${b.from_cards}`, x + 2, H - 12);
      if (b.ratio > 0.03) {
        ctx.fillStyle = "#e2e8f0";
        ctx.fillText(`${(b.ratio * 100).toFixed(0)}%`, x + 2, y - 5);
      }
    });
  }

  function renderDpTree(dp) {
    const steps = dp.steps || [];
    if (!steps.length) {
      $("labDpSavings").textContent = "行情不可用";
      $("labDpCards").textContent = "等待完整的 1–7 突交易行挂单，耗卡模拟仍可使用。";
      return;
    }
    $("labDpSavings").textContent = `DP最优总计 ${dp.optimal_total_wan || 0} 万`;
    $("labDpCards").innerHTML = steps
      .map(
        (s) => `
      <div class="dp-node">
        <div class="dp-node-rank">${s.rank}突</div>
        <div class="dp-node-method">${s.label}</div>
        <div class="dp-node-cost">${s.optimal_cost_wan} 万</div>
      </div>`
      )
      .join("");
  }

  function comparisonTable(h) {
    const score = value => value == null ? "—" : value.toFixed(4);
    const rows = h.comparisons.map(f => `<tr class="${h.selected===f.id?"chosen":""}">
      <td>${f.name}</td><td>${f.context}</td><td>${f.wins} / ${f.group_n}</td>
      <td>${f.dynamic == null ? "—" : (100*f.dynamic).toFixed(2)+"%"}</td>
      <td>${f.count}</td><td>${score(f.fixed_brier)}</td><td>${score(f.dynamic_brier)}</td>
      <td>${score(f.recent_delta)}</td><td>${f.log_ratio.toFixed(2)}</td>
      <td>${f.reason || (h.selected===f.id ? "已采用" : "候选")}</td></tr>`).join("");
    return `<div class="learn-caption">同组合 ${h.count} 手 · 最近记录（左旧右新） ${h.recent} · 当前采用 ${h.selected_name} · 下一手 ${(100*h.prediction).toFixed(2)}%</div>
      <div class="learn-table"><table><thead><tr><th>模型</th><th>当前条件</th><th>同档成 / 总</th><th>候选概率</th><th>回测手数</th><th>固定误差</th><th>模型误差</th><th>近30手差值</th><th>对数似然比</th><th>判断</th></tr></thead><tbody>${rows}</tbody></table></div>
      <div class="learn-caption">各行只比较具备相应条件的记录。Brier 误差越小越好，近期差值为负表示优于固定基准。冷热与时间关联不代表游戏机制。</div>`;
  }

  function renderStarMatrix(mat, main, sub) {
    const table = $("labStarMatrix"), slider = $("attemptCount");
    const rows = mat.rows, headers = mat.sub_headers;
    const pct = p => p < 1 && p >= 0.99995 ? ">99.99%" : Number((100*p).toFixed(2)) + "%";
    function logFailure(c,n,mode) {
      if (c.prob===1) return -Infinity;
      const h=c.history;
      if (!h || mode==="fixed") return n*Math.log1p(-c.prob);
      const rates = mode==="auto" ? h.path : h.paths[mode];
      let log=0;
      for (let i=0;i<n;i++) {
        if (i===rates.length-1) return log+(n-i)*Math.log1p(-rates[i]);
        log+=Math.log1p(-rates[i]);
      }
      return log;
    }
    const risk = log => log===-Infinity ? "0%" : log < Math.log(0.0001) ?
      (100*Math.exp(log)).toExponential(2)+"%" : pct(Math.exp(log));
    const chance = log => log===-Infinity ? "100%" : log < Math.log(0.00005) ?
      "1 − "+Math.exp(log).toExponential(2) : pct(-Math.expm1(log));
    const row = rows.find(r => r.main_equiv === main) || rows[0];
    const cells = rows.flatMap(r => r.cells.map((c,i) => ({
      ...c, label:r.main_label + " + " + headers[i].label
    })));
    let selected = rows.indexOf(row)*headers.length + Math.max(0,headers.findIndex(h => h.equiv === sub));
    let index = 0;
    table.innerHTML = '<table class="star-matrix-tbl"><thead><tr><th>主卡 / 副卡</th>' +
      headers.map(h => `<th>${h.label}<br><small>${h.equiv}张</small></th>`).join("") +
      "</tr></thead><tbody>" + rows.map(r =>
        `<tr><td class="m-head">${r.main_label} (缺${r.gap})</td>` +
        r.cells.map(() => `<td data-cell><button data-index="${index++}"></button></td>`).join("") +
        "</tr>").join("") + "</tbody></table>";
    const buttons = table.querySelectorAll("button");
    const presets = $("attemptPresets");
    presets.innerHTML = [1,3,5,10,20,50,100].map(n =>
      `<button class="ghost-btn" data-n="${n}">${n}次</button>`).join("");

    function update() {
      const n = Number(slider.value);
      $("attemptLabel").textContent = n + " 次";
      for (const b of presets.children) b.setAttribute("aria-pressed",Number(b.dataset.n) === n);
      buttons.forEach((b,i) => {
        const c = cells[i], log=logFailure(c,n,$("attemptMode").value);
        const value = -Math.expm1(log);
        b.textContent = Number.isFinite(log) && log < Math.log(0.00005) ? "败 "+risk(log) : chance(log);
        b.title = c.label + " · 至少一次成功 " + chance(log) + " · 全败 " + risk(log);
        b.setAttribute("aria-label", c.label + "，" + n + "次内 " + b.textContent);
        b.setAttribute("aria-pressed",i === selected);
        b.parentElement.style.background = c.prob === 1 ? "#173c78" : `rgba(225,29,72,${0.08+value*0.58})`;
      });
      const c = cells[selected], h = c.history;
      const mode=$("attemptMode").value;
      const log=logFailure(c,n,mode);
      const next=-Math.expm1(logFailure(c,1,mode));
      const stats = h ? h.samples.map((count,k) => {
        const won = h.wins[k];
        const result = count ? pct(won/count) + " (" + won + "/" + count + ")" : "无样本";
        return `<span class="${k===Math.min(h.failures,4) ? "current" : ""}">此前失败 ${k===4?"4+":k} 次 · ${result}</span>`;
      }).join("") : "";
      $("attemptDetail").innerHTML = `<div class="attempt-stats"><strong>${c.label}</strong>
        <span>下一手 <b>${pct(next)}</b></span>
        <span>${n} 次内至少成功一次 <b>${chance(log)}</b></span>
        <span>全部失败 <b>${risk(log)}</b></span></div>
        <small>同组合、材料充足，成功即停。时间条件只用于首手，后续按连续失败更新其余特征。标“败”的格子显示全部失败的概率。</small>
        ${c.prob===1 ? "" : `<div>固定基准 ${pct(c.prob)} · 大厅预测 ${pct(h?.prediction ?? c.prob)}</div>`}
        ${h ? comparisonTable(h) : ""}
        <div style="margin-top:8px">${c.prob===1 ? "满额升星，首手即可完成。" : h ?
          "同组合实盘 · 当前连败 " + h.failures + " 次 · 下一手历史成功率（成功 / 尝试）" : "该组合暂无实盘记录"}</div>
        ${h ? '<div class="attempt-groups">'+stats+'</div><small>汇总所有球星，按同一组合单独计数，成功后归零。样本差异不能证明游戏存在保底。</small>' : ""}`;
    }
    $("attemptMode").onchange = update;
    slider.oninput = update;
    presets.onclick = e => { if (e.target.dataset.n) { slider.value=e.target.dataset.n; update(); } };
    table.onclick = e => { if (e.target.dataset.index != null) { selected=Number(e.target.dataset.index); update(); } };
    update();
  }

  // ---------------- Workspace 3: 实盘数据库 & RAG 进化中心 ----------------
  async function loadDbHub() {
    try {
      const [ra, re] = await Promise.all([
        fetch("/api/v3/audit/overview", { headers: headers() }),
        fetch("/api/v3/events?limit=60", { headers: headers() }),
      ]);
      if (!ra.ok || !re.ok) throw new Error(`HTTP ${ra.status}/${re.status}`);
      if (ra.ok) {
        const audit = await ra.json();
        state.latestAudit = audit;
        renderValuation("allValuation", "实盘累计", audit.valuation?.overall);
        $("dbStatTotal").textContent = String(audit.summary?.total_active_events || 0);
        $("dbStatRuns").textContent = Number(audit.runs_test?.z_score || 0).toFixed(2);
        $("dbStatRunsText").textContent = `最近 ${audit.recent_events.length} 手 · ${audit.runs_test.interpretation}`;
        $("dbStatRole").textContent = audit.actor_role === "maintainer" ? "维护者内核视图" : "普通玩家视图";
        $("dbStatBatches").textContent = `${audit.summary.total_batches} 批`;

        const isMaint = audit.actor_role === "maintainer";
        const activeBuckets = (audit.buckets || []).filter((b) => b.sample_n > 0).concat((audit.buckets || []).filter((b) => b.sample_n === 0).slice(0, 12));
        $("auditBucketTable").innerHTML =
          `<thead><tr><th>组合桶</th><th>官方 p0</th><th>实盘校准</th><th>样本</th>${isMaint ? "<th>α / β</th>" : ""}<th>状态</th></tr></thead><tbody>` +
          activeBuckets
            .map(
              (b) => `<tr>
                <td><strong>${escaped(b.bucket)}</strong></td>
                <td>${(b.official_p0 * 100).toFixed(1)}%</td>
                <td class="blue-txt"><strong>${(b.calibrated_p_hat * 100).toFixed(1)}%</strong></td>
                <td>${b.sample_n}</td>
                ${isMaint ? `<td>${b.alpha} / ${b.beta}</td>` : ""}
                <td>${b.drift_alert ? "<span class='neg'>偏离预警</span>" : b.sample_insufficient ? "锚定官方" : "<span class='pos'>已进化</span>"}</td>
              </tr>`
            )
            .join("") +
          "</tbody>";

        $("batchHistoryBox").innerHTML = (audit.import_batches || []).length
          ? (audit.import_batches || [])
              .map(
                (bt) => `<div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid var(--border);font-size:12.5px;">
                  <span><code>${escaped(bt.batch_id)}</code> · 有效 ${bt.valid_rows} 条 · ${bt.status}</span>
                  ${bt.status === "applied" ? `<button class="ghost-btn rb-btn" data-bid="${escaped(bt.batch_id)}">一键回滚</button>` : ""}
                </div>`
              )
              .join("")
          : "";
        $("batchHistoryBox").querySelectorAll(".rb-btn").forEach((btn) => {
          btn.addEventListener("click", async () => {
            if (!confirm("回滚此批次并重算有效流水？")) return;
            const r = await fetch("/api/v3/import/rollback/" + encodeURIComponent(btn.dataset.bid), {method:"POST",headers:headers()});
            if (!r.ok) return alert("回滚失败，请刷新核对");
            await syncDbMeta();
            loadDbHub();
          });
        });
      }

      if (re.ok) {
        const evData = await re.json();
        const evs = evData.events || [];
        $("eventsStreamTable").innerHTML =
          `<thead><tr><th>组合</th><th>结果</th><th>单价 / 本手盈亏</th><th>连黑态</th><th>球星</th><th>操作</th></tr></thead><tbody>` +
          (evs.length
            ? evs
                .map(
                  (e) => `<tr>
                    <td><strong>${escaped(e.bucket)}</strong></td>
                    <td>${e.outcome === "success" ? "<span class='pos'>✓ 成了</span>" : "<span class='neg'>✕ 炸了</span>"}</td>
                    <td>${e.unit_price ? wan(e.unit_price) + " / " + signed(e.unit_price * e.card_delta) : "未计价"}</td>
                    <td>${e.pre_fail_streak} 手</td>
                    <td>${escaped((e.player_name || "").slice(0, 10))}</td>
                    <td><button class="ghost-btn del-ev-btn" data-eid="${escaped(e.event_id)}" style="padding:3px 8px;font-size:11px;">删除</button></td>
                  </tr>`
                )
                .join("")
            : `<tr><td colspan="6" style="color:var(--muted);text-align:center;padding:24px;">暂无实盘记录，在突破大厅点击「成了 / 炸了」即自动入库</td></tr>`) +
          "</tbody>";

        $("eventsStreamTable").querySelectorAll(".del-ev-btn").forEach((btn) => {
          btn.addEventListener("click", async () => {
            if (!confirm("删除这条实盘并重算统计？")) return;
            const res = await fetch("/api/v3/events/" + encodeURIComponent(btn.dataset.eid), {method:"DELETE",headers:headers()});
            if (!res.ok) return alert("删除失败，请刷新后重试");
            await syncDbMeta();
            loadDbHub();
          });
        });
      }
    } catch (error) {
      console.error("实盘数据加载失败", error);
      $("eventsStreamTable").textContent = "实盘数据加载失败，请刷新重试";
    }
  }

  // ---------------- Workspace 4: 球星卡库 & 正期望套利扫描 ----------------
  let catalog = {};
  const normalize = text => String(text || "").toLowerCase().replace(/[·.\s-]/g, "");
  function portrait(name, id) {
    const img = new Image();
    img.alt = name;
    img.className = "armory-ava";
    img.onerror = () => { img.onerror = null; img.src = FALLBACK_SILHOUETTE; };
    img.src = catalog[id] ? "https://nba2kol2.info" + catalog[id].img : getPortraitUrl(name);
    return img;
  }

  function chooseCard(id) {
    const card = state.presets.find(c => c.card_id === id);
    if (!card) {
      $("marketStatus").textContent = "未找到该球星档案，请刷新卡库后重试";
      return;
    }
    state.cardId = card.card_id;
    state.playerName = card.player_name;
    state.cardSeries = card.card_series;
    state.undoStack = [];
    switchView("arena");
  }

  function bindPlayers() {
    const input = $("newPlayerName"), save = $("btnSavePlayerCard"), results = $("playerMatches");
    let selected;
    save.disabled = true;
    input.oninput = () => {
      selected = null;
      save.disabled = true;
      results.replaceChildren();
      const q = normalize(input.value.replace(/[（(].*$/, ""));
      const matches = q ? Object.entries(catalog).filter(([,p]) =>
        [p.name,p.en].some(n => normalize(n).includes(q))) : [];
      $("playerStatus").textContent = !q ? "" : matches.length ? "找到 " + matches.length + " 个版本，请选择球员" : "没有匹配，试试姓氏或英文名";
      for (const [id,p] of matches.slice(0,60)) {
        const button = document.createElement("button");
        button.className = "ghost-btn";
        const img = portrait(p.name,id);
        img.loading = "lazy";
        const kind = p.series || ({"1":"现役","2":"复刻","3":"历史","6":"收藏"}[p.ct] || "其他");
        button.append(img, p.name + " · " + kind + (p.cv === "0" ? "" : " " + p.cv) + "\n" + p.team + " / " + p.pos);
        button.onclick = () => {
          results.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed",String(b===button)));
          selected = id;
          save.disabled = false;
          $("playerStatus").textContent = "已选 " + button.textContent;
        };
        results.append(button);
        if (matches.length === 1) button.click();
      }
    };
    save.onclick = async () => {
      const p = catalog[selected];
      if (!p) return;
      save.disabled = input.disabled = results.inert = true;
      try {
        const r = await fetch("/api/v3/cards",{method:"POST",headers:headers(),
          body:JSON.stringify({player_id:selected,player_name:p.name,card_series:p.ct==="1"?"current":"historic"})});
        if (!r.ok) throw Error("保存失败");
        const {card_id} = await r.json();
        await syncDbMeta();
        const saved = state.presets.find(c => c.card_id === card_id);
        if (!saved) throw Error("请刷新卡库确认保存状态");
        input.value = "";
        input.oninput();
        $("playerStatus").textContent = saved.player_name + " 已在卡库中。点击卡片上的「载入突破大厅」即可使用。";
        $("cardFilter").value = "";
        await loadArmory();
      } catch(e) { $("playerStatus").textContent = e.message; }
      finally { input.disabled = results.inert = false; save.disabled = !selected; }
    };
    $("cardFilter").oninput = () => {
      const q = normalize($("cardFilter").value);
      document.querySelectorAll(".armory-card").forEach(el=>el.hidden=!normalize(el.textContent).includes(q));
    };
  }

  async function loadArmory() {
    $("marketStatus").textContent = "正在核对挂单…";
    try {
      const r = await fetch("/api/v3/market/ev-scanner");
      if (!r.ok) throw Error("HTTP " + r.status);
      const {cards,feed_configured} = await r.json();
      clearTimeout(loadArmory.refresh);
      const expiry = Math.min(...cards.filter(c=>c.as_of).map(c=>Date.parse(c.as_of)+60000));
      if (Number.isFinite(expiry)) loadArmory.refresh = setTimeout(() => {
        $("armoryGrid").replaceChildren();
        if (state.view === "armory") loadArmory();
      }, Math.max(100,expiry-Date.now()));
      $("marketStatus").textContent = cards.length + " 张收藏 · " + cards.filter(c=>c.as_of).length + " 张有实时挂单" + (feed_configured ? "" : " · 未连接实时行情源");
      $("armoryGrid").replaceChildren(...cards.map(c => {
        const el = document.createElement("article");
        el.className = "armory-card";
        el.innerHTML = '<div class="armory-top"><strong class="armory-name"></strong></div><div class="armory-meta"></div><div class="armory-ev-bar"></div><button class="ghost-btn">载入突破大厅 →</button>';
        el.firstChild.prepend(portrait(c.player_name,c.player_id));
        el.querySelector("strong").textContent = c.player_name;
        el.children[1].textContent = c.position + " · " + (c.as_of ? new Date(c.as_of).toLocaleTimeString() : "暂无实时挂单");
        el.children[2].textContent = c.as_of ? "1突 " + c.prices[1] + " 万 · 7突 " + c.prices[7] + " 万 · 最优成本 " + c.dp_optimal_7_wan + " 万 · 省 " + c.savings_wan + " 万" : "仅提供耗卡分析";
        if (c.as_of) el.children[2].title = c.best_route_summary;
        el.lastChild.onclick = () => chooseCard(c.card_id);
        return el;
      }));
      $("cardFilter").oninput();
    } catch(e) {
      $("armoryGrid").replaceChildren();
      $("marketStatus").textContent = "加载失败，请重新刷新";
      console.error(e);
    }
  }

  // ---------------- 同步后端快照 & DeepSeek 流式抽屉 ----------------
  async function syncBackendSnapshot(mInfo, signal) {
    try {
      const r = await fetch("/api/v3/calculate", {
        signal,
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          main_rank: Math.max(2, Math.min(6, mInfo.rank || 2)),
          main_stars: mInfo.stars,
          main_equiv: state.mainEquiv,
          selected_plan: state.selectedPlaybookId,
          sub_embryo_equiv: state.embryoEquiv,
          sub_count: Math.max(1, Math.min(31, state.currentActivePlaybook?.nextAction?.subEq || 1)),
          sub_rank: 1,
          target_rank: 7,
          owned_1_cards: state.owned1Cards,
          player_name: state.playerName,
          card_series: state.cardSeries,
          card_id: state.cardId,
        }),
      });
      if (r.ok) return await r.json();
      throw Error("计算失败 " + r.status);
    } catch (e) { if (!signal.aborted) console.warn(e); return null; }
  }
  const threadKey = "ol2.threads.v4";
  let threads = [[]], active = 0, running;
  function persistThreads() {
    $("threadList").replaceChildren(...threads.map((t,i)=>new Option(t[0]?.content.slice(0,26) || "新对话",i)));
    $("threadList").value = active;
    try { localStorage.setItem(threadKey,JSON.stringify({threads,active})); }
    catch { $("threadHint").textContent = "浏览器存储不可用，当前对话仅本页有效"; }
  }
  function bindThreads() {
    const stream = $("chatStream"), intro = stream.innerHTML;
    try {
      const saved = JSON.parse(localStorage.getItem(threadKey));
      if (Array.isArray(saved?.threads) && saved.threads.every(Array.isArray) && saved.threads[saved.active]) {
        threads = saved.threads;
        active = saved.active;
      }
    } catch { $("threadHint").textContent = "无法读取历史对话"; }
    function select(i) {
      running?.abort();
      running = null;
      $("btnSendChat").disabled = false;
      $("chatInput").value = "";
      active = i;
      state.chatHistory = threads[i];
      stream.innerHTML = state.chatHistory.length ? "" : intro;
      for (const turn of state.chatHistory) {
        const el = document.createElement("div");
        el.className = "ai-bubble " + turn.role;
        el.innerHTML = mdHtml(turn.content);
        stream.append(el);
      }
      stream.scrollTop = stream.scrollHeight;
      persistThreads();
    }
    $("threadList").onchange = e => select(Number(e.target.value));
    $("newThread").onclick = () => {
      threads.unshift([]);
      select(0);
      $("chatInput").focus();
    };
    $("deleteThread").onclick = () => {
      if (!confirm("删除当前对话及全部消息？")) return;
      threads.splice(active,1);
      if (!threads.length) threads.push([]);
      select(Math.min(active,threads.length-1));
    };
    document.addEventListener("keydown",e=>{if(e.key==="Escape") $("aiDrawer").classList.remove("open");});
    select(active);
  }

  async function askDeepSeek(question) {
    const q = (question || "").trim();
    if (!q || running) return;
    const controller = running = new AbortController();
    $("btnSendChat").disabled = true;
    $("aiDrawer").classList.add("open");
    const stream = $("chatStream");
    const uDiv = document.createElement("div");
    uDiv.className = "ai-bubble user";
    uDiv.textContent = q;
    stream.appendChild(uDiv);

    const aDiv = document.createElement("div");
    aDiv.className = "ai-bubble assistant";
    aDiv.innerHTML = `<span style="color:#7dd3fc;">DeepSeek 正在结合你的星级背包与实盘库推演...</span>`;
    stream.appendChild(aDiv);
    stream.scrollTop = stream.scrollHeight;

    const [model, thinking, effort] = $("selModel").value.split("|");
    try {
      if (state.mainEquiv === 64 && !/[+＋加冲升]/.test(q)) {
        aDiv.textContent = "已达到 7 突，当前球星无需继续突破。";
        return;
      }
      const task = state.snapshotTask;
      const snapPayload = state.mainEquiv === 64 ? {} :
        await syncBackendSnapshot(equivToState(state.mainEquiv), controller.signal);
      if (task !== state.snapshotTask) throw Error("背包已变化，请重新提问");
      if (controller.signal.aborted) return;
      if (!snapPayload) throw Error("当前组合未完成计算，请检查主副卡状态");
      const resp = await fetch("/api/v3/agent/stream", {
        method: "POST", signal: controller.signal,
        headers: headers(),
        body: JSON.stringify({
          calc_id: snapPayload.calc_id,

          question: q,
          owned_1_cards: state.owned1Cards,
          model,
          thinking_mode: thinking,
          reasoning_effort: effort,
          history: state.chatHistory.slice(-6),
        }),
      });
      if (!resp.ok) throw Error("HTTP " + resp.status);
      const reader = resp.body.getReader();
      const dec = new TextDecoder("utf-8");
      let buf = "", fullText = "", preview = null;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith("data:")) continue;
          const ev = JSON.parse(line.slice(5).trim());
          if (ev.type === "content_delta" || ev.type === "content") {
            fullText += ev.delta;
            aDiv.innerHTML = mdHtml(fullText);
            stream.scrollTop = stream.scrollHeight;
          } else if (ev.type === "record_preview") {
            preview = ev;
          } else if (ev.type === "done") {
            fullText = ev.final_text || fullText;
            aDiv.innerHTML = mdHtml(fullText);
          } else if (ev.safe_content) {
            fullText = ev.safe_content;
            aDiv.innerHTML = mdHtml(fullText);
          } else if (ev.type === "error") {
            throw Error(ev.message);
          }
        }
      }
      if (!fullText) throw Error("未收到有效回复");
      if (!controller.signal.aborted) {
        const reply = {role:"assistant",content:fullText};
        state.chatHistory.push({role:"user",content:q}, reply);
        if (preview) {
          const button = document.createElement("button");
          button.className = "ghost-btn record-chat";
          const quote = {card_id:state.cardId, player_name:state.playerName, unit_price:readPrice()};
          button.textContent = "确认补记 " + preview.count + " 手实盘 · " + quote.player_name +
            (quote.unit_price ? " · 每张 " + wan(quote.unit_price) : " · 未计价");
          button.onclick = async () => {
            button.disabled = true;
            try {
              const saved = await fetch("/api/v3/agent/records", {
                method:"POST", headers:headers(),
                body:JSON.stringify({...quote,request_id:preview.request_id,question:q})
              });
              if (!saved.ok) throw Error("保存失败");
              const result = await saved.json();
              reply.content = fullText.replace("（未写入）","（已确认）").split("仅在这些是刚刚发生")[0] +
                "\n\n已记录，后续提问将使用更新后的实盘。" + (result.duplicate ? "已跳过重复补记。" : "本批盈亏 " + signed(result.net_contract));
              aDiv.innerHTML = mdHtml(reply.content);
              persistThreads();
              await syncDbMeta();
              if (state.view === "arena") renderArena();
              if (state.view === "dbhub") loadDbHub();
              if (state.view === "lab") loadAlgorithmLab();
            } catch(error) {
              button.textContent = "未确认写入，点击重试";
              button.disabled = false;
              console.error(error);
            }
          };
          aDiv.append(button);
        }
        stream.scrollTop = stream.scrollHeight;
        persistThreads();
      }
    } catch (err) {
      aDiv.textContent = "连接失败：" + err.message;
    } finally {
      if (running === controller) {
        running = null;
        $("btnSendChat").disabled = false;
      }
    }
  }

  // ---------------- 视图切换与后端元数据拉取 ----------------
  function switchView(view) {
    state.view = view;
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    document.querySelectorAll(".workspace").forEach((s) => s.classList.toggle("active", s.id === `view-${view}`));
    const [h, sub] = VIEW_META[view] || ["", ""];
    $("pageHeading").textContent = h;
    $("pageSub").textContent = sub;
    if (view === "arena") renderArena();
    if (view === "lab") loadAlgorithmLab();
    if (view === "dbhub") loadDbHub();
    if (view === "armory") loadArmory();
  }

  async function syncDbMeta() {
    try {
      const [rm, ra] = await Promise.all([
        fetch("/api/v3/meta"),
        fetch("/api/v3/audit/overview", { headers: headers() }),
      ]);
      if (rm.ok) {
        const m = await rm.json();
        state.dbTotalEvents = m.db_stats?.total_active_events || 0;
        state.globalFailStreak = m.db_stats?.current_global_fail_streak || 0;
        state.presets = m.player_cards || [];
        $("sideEngineStatus").textContent = `FastAPI + ${m.db_stats?.mode?.toUpperCase() || "SQLITE"} 在线`;
      }
      if (ra.ok) {
        const a = await ra.json();
        state.latestAudit = a;
        const map = {};
        (a.buckets || []).forEach((b) => { map[b.bucket] = b; });
        state.dbBuckets = map;
      }
    } catch (_) {
      $("sideEngineStatus").textContent = "本地演算引擎就绪";
    }
  }

  function bindAll() {
    $("unitPrice").addEventListener("input", e => {
      if (e.target.validity.valid) localStorage.setItem(e.target.dataset.key, e.target.value);
      refreshPrice();
    });
    // 左侧导航切换
    document.querySelectorAll(".nav-item").forEach((b) =>
      b.addEventListener("click", () => {
        beep("tap");
        switchView(b.dataset.view);
      })
    );

    // 主卡突数切换
    document.querySelectorAll("#mainRankTabs .r-pill").forEach((b) =>
      b.addEventListener("click", () => {
        beep("tap");
        pushUndo();
        const r = Number(b.dataset.rank);
        state.mainEquiv = r === 0 ? 0 : BASE_EQ[r];
        renderArena();
      })
    );

    // 1突背包增减
    $("btnBagMinus").addEventListener("click", () => {
      beep("tap");
      pushUndo();
      state.owned1Cards = Math.max(0, state.owned1Cards - 1);
      renderArena();
    });
    $("btnBagPlus").addEventListener("click", () => {
      beep("tap");
      pushUndo();
      state.owned1Cards = Math.min(500, state.owned1Cards + 1);
      renderArena();
    });
    $("inpOwned1").addEventListener("change", (e) => {
      pushUndo();
      state.owned1Cards = Math.max(0, Math.min(500, Math.trunc(Number(e.target.value)) || 0));
      renderArena();
    });
    document.querySelectorAll(".quick-chips .q-chip").forEach((c) =>
      c.addEventListener("click", () => {
        beep("tap");
        pushUndo();
        state.owned1Cards = Number(c.dataset.v);
        renderArena();
      })
    );
    $("selEmbryo").addEventListener("change", (e) => {
      pushUndo();
      state.embryoEquiv = Number(e.target.value) || 0;
      renderArena();
    });

    $("openArmory").onclick = () => switchView("armory");

    // 撤回与重置
    $("btnUndoStep").addEventListener("click", () => {
      const prev = state.undoStack.pop();
      if (!prev) return;
      beep("tap");
      state.mainEquiv = prev.mainEquiv;
      state.owned1Cards = prev.owned1Cards;
      state.embryoEquiv = prev.embryoEquiv;
      state.selectedPlaybookId = prev.selectedPlaybookId;
      $("btnUndoStep").disabled = state.undoStack.length === 0;
      renderArena();
    });
    $("btnResetBag").addEventListener("click", () => {
      beep("tap");
      pushUndo();
      state.mainEquiv = 32;
      state.owned1Cards = 7;
      state.embryoEquiv = 0;
      state.selectedPlaybookId = null;
      $("liveActionToast").style.display = "none";
      renderArena();
    });

    // 核心执行按钮
    $("btnExecStarUp").addEventListener("click", execStarUp);
    $("btnExecLuckyWin").addEventListener("click", () => execLucky("success"));
    $("btnExecLuckyLose").addEventListener("click", () => execLucky("fail"));

    // DeepSeek 抽屉
    $("btnToggleAi").addEventListener("click", () => $("aiDrawer").classList.toggle("open"));
    $("btnCloseAi").addEventListener("click", () => $("aiDrawer").classList.remove("open"));
    $("btnSendChat").addEventListener("click", () => {
      if (running) return;
      const q = $("chatInput").value;
      $("chatInput").value = "";
      askDeepSeek(q);
    });
    $("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        $("btnSendChat").click();
      }
    });
    document.querySelectorAll(".ai-q").forEach((b) => b.addEventListener("click", () => askDeepSeek(b.dataset.q)));

    // 实验室 / 数据库 / 卡库按钮
    $("btnRunLab").addEventListener("click", loadAlgorithmLab);
    $("btnRefreshDb").addEventListener("click", loadDbHub);
    $("btnRefreshScanner").addEventListener("click", loadArmory);

    $("btnLoadSampleCsv").addEventListener("click", () => {
      $("importTextArea").value = [
        "timestamp,bucket,outcome,strategy_id,note",
        "2026-12-18T14:00:00Z,6突+3突1星,fail,one_shot,第一发测试",
        "2026-12-18T14:02:00Z,6突+1突,fail,split,余卡补点",
        "2026-12-18T14:05:00Z,3+2,success,one_shot,垫2手后成",
      ].join("\n");
    });
    $("btnPrecheckImport").addEventListener("click", async () => {
      const r = await fetch("/api/v3/import/precheck", {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ content: $("importTextArea").value }),
      });
      const d = await r.json();
      const box = $("precheckReportBox");
      box.style.display = "block";
      box.innerHTML = r.ok
        ? `预检完成：总计 ${d.total_rows} 行 ｜ 有效 <strong>${d.valid_count}</strong> ｜ 重复 ${d.duplicate_count} ｜ 异常 ${d.invalid_count}`
        : `<span class="neg">${d.detail || "预检失败"}</span>`;
      $("btnCommitImport").disabled = !(r.ok && d.valid_count > 0);
    });
    $("importTextArea").addEventListener("input", () => { $("btnCommitImport").disabled = true; });
    $("btnCommitImport").addEventListener("click", async () => {
      $("btnCommitImport").disabled = true;
      const r = await fetch("/api/v3/import/commit", {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ content: $("importTextArea").value }),
      });
      if (r.ok) {
        $("btnCommitImport").disabled = true;
        await syncDbMeta();
        loadDbHub();
      } else { $("precheckReportBox").textContent = "导入失败，请重新预检"; }
    });
    $("btnExportAudit").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(state.latestAudit || {}, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `ol2_audit_${state.role}.json`;
      a.click();
    });

    bindPlayers();
    bindThreads();
    // OCR 识卡
    $("ocrInput").addEventListener("change", async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      const r = await fetch("/api/v3/multimodal/ocr", { method: "POST", body: fd });
      const d = await r.json();
      if (r.ok && d.parsed) {
        if (d.parsed.main_rank) state.mainEquiv = BASE_EQ[d.parsed.main_rank] || state.mainEquiv;
        if (d.parsed.owned_1_cards != null) state.owned1Cards = Number(d.parsed.owned_1_cards);
        switchView("arena");
        renderArena();
      }
    });

    // 侧栏工具与设置弹窗
    $("btnSound").addEventListener("click", () => {
      state.sound = !state.sound;
      $("btnSound").textContent = `音效: ${state.sound ? "开" : "关"}`;
    });
    $("btnRole").addEventListener("click", async () => {
      state.role = state.role === "player" ? "maintainer" : "player";
      await syncDbMeta();
      if (state.role === "maintainer" && state.latestAudit?.actor_role !== "maintainer") {
        state.role = "player";
        $("configModal").style.display = "flex";
        $("cfgBalanceOut").textContent = "请填写有效维护者令牌并保存";
      }
      $("btnRole").textContent = state.role === "maintainer" ? "维护者视图" : "普通视图";
      if (state.view === "dbhub") loadDbHub();
    });
    $("btnConfig").addEventListener("click", () => { $("configModal").style.display = "flex"; });
    $("btnCloseConfig").addEventListener("click", () => { $("configModal").style.display = "none"; });
    $("btnCheckBalance").addEventListener("click", async () => {
      const r = await fetch("/api/v3/deepseek/balance");
      const d = await r.json();
      $("cfgBalanceOut").textContent = r.ok ? JSON.stringify(d) : d.detail || "查询失败";
    });
    $("btnSaveConfig").addEventListener("click", async () => {
      state.adminToken = $("cfgAdminToken").value.trim();
      const body = { base_url: $("cfgBaseUrl").value.trim() };
      if ($("cfgApiKey").value.trim()) body.api_key = $("cfgApiKey").value.trim();
      if (!body.base_url) delete body.base_url;
      try {
        const r = await fetch("/api/v3/deepseek/config", {method:"POST", headers:headers(), body:JSON.stringify(body)});
        if (!r.ok) throw Error("保存失败，请核对配置及维护者令牌");
      } catch(e) {
        $("cfgBalanceOut").textContent = e.message;
        return;
      }
      $("cfgApiKey").value = "";
      $("configModal").style.display = "none";
    });
  }

  async function init() {
    bindAll();
    try { catalog = await (await fetch("/api/v3/players")).json(); }
    catch { $("playerStatus").textContent = "球员目录加载失败，请刷新"; }
    await syncDbMeta();
    renderArena();
  }

  init();
})();
