/**
 * AI Agent 决策解释引擎 (Agent Engine)
 * 支持双模式：
 * 1. 【本地算法解析引擎】（免 Key 即开即用，基于实时 EV / DP / 蒙特卡洛结果生成专业策略解读）
 * 2. 【外接大模型底座】（OpenAI 兼容接口：支持 DeepSeek / 通义千问 / Gemini 兼容端点 / GPT 等）
 *    配置保存在浏览器 localStorage，随时可在右上角「Agent 底座」填入并切换。
 */

window.AgentEngine = (function () {
  const STORAGE_KEY = "ol2_agent_llm_config_v1";

  function loadConfig() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) return JSON.parse(raw);
    } catch (e) {}
    return {
      enabled: false,
      baseUrl: "https://api.openai.com/v1",
      apiKey: "",
      model: "gpt-4o-mini",
      systemPrompt:
        "你是 NBA2K Online 2（OL2）合卡与幸运突破实时计算 Agent 助手。你精通期望值(EV)、几何分布尾部风险、动态规划(DP)最优合卡路径和25%交易税机制。回答必须紧扣用户传入的实时计算 JSON 数据，先给清晰结论（推荐冲/观望/直购），再用简短硬核的语言解释数学依据，不编造规则中未给出的概率。"
    };
  }

  function saveConfig(cfg) {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg));
  }

  function fmtWan(n) {
    if (!Number.isFinite(n)) return "--";
    if (Math.abs(n) >= 10000) return (n / 10000).toFixed(2) + "亿";
    return Math.round(n).toLocaleString("zh-CN") + "万";
  }

  /**
   * 本地算法解释（无 API Key 也能完整工作）
   */
  function generateLocalExplanation(question, ctx) {
    const { evalRes, dpRes, mcRes, isPlaceholder } = ctx;
    const r = evalRes.recipe;
    const pPct = (evalRes.p * 100).toFixed(1) + "%";
    const bePct = (evalRes.breakEvenP * 100).toFixed(1) + "%";
    const tag = isPlaceholder ? "（注：当前使用的是占位概率，请在第二步补充真实概率后校准）\n\n" : "";

    const q = (question || "").trim();

    // 针对「最优路径 / DP」问题
    if (/路径|dp|最优|从1|满突|怎么合|规划/i.test(q)) {
      const lines = dpRes.steps
        .map((s) => {
          const badge = s.choice.mode === "buy" ? "【直购】" : s.choice.mode === "lucky" ? "【幸运】" : "【常规】";
          return `• ${s.level}突 ${badge} ${s.choice.desc} → 累计期望 **${fmtWan(s.optimalCost)}**（市价 ${fmtWan(s.marketPrice)}）`;
        })
        .join("\n");
      const verdict =
        dpRes.savings > 0
          ? `最优路线比直接买 ${dpRes.targetLevel}突 预计省下 **${fmtWan(dpRes.savings)}**。`
          : `当前卡价下，直接拍卖行买 ${dpRes.targetLevel}突 不比自己合贵，建议优先蹲直购。`;
      return `${tag}**DP 动态规划最优路径分析（1突 → ${dpRes.targetLevel}突）**\n${verdict}\n\n${lines}\n\n算法原理：逐级比较「拍卖行直购价」与「任意可达成该突数配方的数学期望成本」，每一步都保留期望值更低的决策状态。`;
    }

    // 针对「风险 / 蒙特卡洛 / 非酋 / 最多花多少」问题
    if (/风险|非酋|蒙特卡洛|分布|连黑|亏|最多|模拟/i.test(q) && mcRes) {
      const fail5 = (Math.pow(evalRes.q, 5) * 100).toFixed(1);
      const fail10 = (Math.pow(evalRes.q, 10) * 100).toFixed(1);
      return `${tag}**尾部风险与蒙特卡洛模拟解析（${mcRes.trials.toLocaleString()} 次采样）**\n当前配方 **${r.main}突 + ${r.material}突 → ${r.target}突（${pPct}）**：\n\n• 欧皇线（P10）：总成本约 **${fmtWan(mcRes.p10)}**\n• 中位线（P50）：总成本约 **${fmtWan(mcRes.p50)}**\n• 非酋警戒线（P90）：总成本可能飙升至 **${fmtWan(mcRes.p90)}**\n• 最终成本不超过直购价的胜率：**${(mcRes.profitRate * 100).toFixed(1)}%**\n• 连黑 5 次概率 **${fail5}%**，连黑 10 次概率 **${fail10}%**\n\n建议：如果手里流动合同费低于 P90 警戒线，不建议盲目上头硬怼低概率幸运突破。`;
    }

    // 针对「盈亏平衡 / 多少钱材料能冲」问题
    if (/平衡|材料|压价|多少万|价格|成本/i.test(q)) {
      return `${tag}**盈亏平衡点测算**\n在当前 ${r.main}突（${fmtWan(evalRes.mainPrice)}）→ ${r.target}突（${fmtWan(evalRes.targetPrice)}）价差下：\n\n• 盈亏平衡成功率：**${bePct}**（当前设定为 **${pPct}**）\n• 盈亏平衡材料上限：**${fmtWan(evalRes.breakEvenMatPrice)}**\n  （只有当你以低于该价格蹲到 ${r.material}突 材料时，单次幸运突破才具备正期望）\n• 若打算合出来**卖掉套现**（扣除交易税后），单次期望净收益为 **${evalRes.evSellAfterTax >= 0 ? "+" : ""}${fmtWan(evalRes.evSellAfterTax)}**。`;
    }

    // 默认综合评估
    const isPos = evalRes.ev > 0;
    const isCheapMat = evalRes.matPrice <= evalRes.breakEvenMatPrice;
    const head =
      r.type === "normal"
        ? `常规 100% 合并（${r.main}突 + ${r.material}突 → ${r.target}突）：无概率波动。`
        : isPos
        ? `结论：**数学正期望，值得博弈**（单次 EV **+${fmtWan(evalRes.ev)}**）。`
        : `结论：**数学负期望，建议谨慎或压低材料价**（单次 EV **${fmtWan(evalRes.ev)}**）。`;

    const taxWarn =
      evalRes.ev > 0 && evalRes.evSellAfterTax < 0
        ? `\n• 注意交易税损耗：该配方**自用合卡划算**，但**合完挂拍卖行套现是亏的**（税后 EV ${fmtWan(evalRes.evSellAfterTax)}）。`
        : "";

    return `${tag}${head}\n\n• 当前成功率：**${pPct}**｜盈亏平衡阈值：**${bePct}**\n• 期望尝试次数：**${evalRes.expectedAttempts.toFixed(2)} 次**｜自合期望总价：**${fmtWan(evalRes.expectedTotalCostKeepMain)}** vs 直购价 **${fmtWan(evalRes.targetPrice)}**\n• 材料价诊断：当前 ${fmtWan(evalRes.matPrice)} ${isCheapMat ? "≤" : ">"} 盈亏线 ${fmtWan(evalRes.breakEvenMatPrice)}${taxWarn}\n\n你可以继续问我：「算一下 DP 最优路径」「连黑风险多大？」或「材料多少万才值得冲？」`;
  }

  /**
   * 调用外接 LLM 底座（OpenAI Chat Completions 兼容协议）
   */
  async function callLLM(question, ctx) {
    const cfg = loadConfig();
    if (!cfg.enabled || !cfg.apiKey || !cfg.baseUrl) {
      return {
        mode: "local",
        text: generateLocalExplanation(question, ctx)
      };
    }

    const endpoint = cfg.baseUrl.replace(/\/+$/, "") + "/chat/completions";
    const summaryPayload = {
      isPlaceholderRules: ctx.isPlaceholder,
      recipe: ctx.evalRes.recipe,
      pricesWan: ctx.pricesWan,
      singleAttemptEV_Wan: Number(ctx.evalRes.ev.toFixed(2)),
      singleAttemptEVAfterTax_Wan: Number(ctx.evalRes.evSellAfterTax.toFixed(2)),
      successRate: ctx.evalRes.p,
      breakEvenSuccessRate: Number(ctx.evalRes.breakEvenP.toFixed(4)),
      breakEvenMaterialPrice_Wan: Number(ctx.evalRes.breakEvenMatPrice.toFixed(2)),
      expectedAttempts: Number(ctx.evalRes.expectedAttempts.toFixed(2)),
      expectedTotalCost_Wan: Number(ctx.evalRes.expectedTotalCostKeepMain.toFixed(2)),
      dpOptimalTargetLevel: ctx.dpRes.targetLevel,
      dpOptimalTotal_Wan: Number(ctx.dpRes.optimalTotal.toFixed(2)),
      dpMarketDirect_Wan: ctx.dpRes.marketDirect,
      dpSteps: ctx.dpRes.steps.map((s) => s.choice),
      monteCarlo: ctx.mcRes
        ? {
            trials: ctx.mcRes.trials,
            p10: Math.round(ctx.mcRes.p10),
            p50: Math.round(ctx.mcRes.p50),
            p90: Math.round(ctx.mcRes.p90),
            profitRate: Number(ctx.mcRes.profitRate.toFixed(4))
          }
        : null
    };

    const messages = [
      { role: "system", content: cfg.systemPrompt },
      {
        role: "user",
        content: `以下是当前实时计算上下文数据(JSON，金额单位：万合同费)：\n${JSON.stringify(
          summaryPayload
        )}\n\n用户提问：${question || "请给我当前合卡方案的概率提示和算法建议。"}`
      }
    ];

    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${cfg.apiKey}`
        },
        body: JSON.stringify({
          model: cfg.model || "gpt-4o-mini",
          messages,
          temperature: 0.3
        })
      });

      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data = await resp.json();
      const content =
        data &&
        data.choices &&
        data.choices[0] &&
        data.choices[0].message &&
        data.choices[0].message.content;

      if (!content) throw new Error("Empty LLM response");
      return { mode: "llm", model: cfg.model, text: content };
    } catch (err) {
      return {
        mode: "fallback",
        error: err.message,
        text:
          `⚠️ 外接大模型调用失败（${err.message}），已自动回退至本地算法解析引擎：\n\n` +
          generateLocalExplanation(question, ctx)
      };
    }
  }

  return {
    loadConfig,
    saveConfig,
    generateLocalExplanation,
    callLLM
  };
})();
