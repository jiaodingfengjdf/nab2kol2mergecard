/**
 * 合卡数学与算法引擎 (Math Engine)
 * 包含：
 * 1. 单次合成 / 幸运突破精确 EV 与盈亏平衡计算
 * 2. 连续失败尾部风险计算（1 - (1 - p)^k）
 * 3. 动态规划 (DP) 最小期望成本路径求解（1突 → 目标突数）
 * 4. 蒙特卡洛 (Monte Carlo) 10,000 次合卡成本分布模拟
 */

window.MathEngine = (function () {
  function findRecipe(rules, main, material, target) {
    return rules.recipes.find(
      (r) =>
        r.main === main &&
        r.material === material &&
        (target ? r.target === target : true)
    );
  }

  function getRecipesForTarget(rules, target) {
    return rules.recipes.filter((r) => r.target === target);
  }

  /**
   * 评估单次合卡/突破配方
   * @param {Object} recipe 规则配方
   * @param {Object} pricesWan 各突数市场价（单位：万合同费）
   * @param {number} taxRate 拍卖行税率（如 0.25）
   */
  function evaluateRecipe(recipe, pricesWan, taxRate) {
    const p = Math.max(0.0001, Math.min(1, Number(recipe.successRate)));
    const q = 1 - p;

    const mainPrice = Number(pricesWan[recipe.main] || 0);
    const matPrice = Number(pricesWan[recipe.material] || 0);
    const targetPrice = Number(pricesWan[recipe.target] || 0);
    const dropPrice =
      recipe.main > 1 ? Number(pricesWan[recipe.main - 1] || 0) : 0;
    const fee = Number(recipe.fee || 0);

    // 单次尝试直接损耗（材料 + 手续费）
    const attemptDirectCost = matPrice + fee;

    // 失败时价值损失
    let failValueLoss = attemptDirectCost;
    if (recipe.onFail === "drop_one") {
      failValueLoss = attemptDirectCost + (mainPrice - dropPrice);
    } else if (recipe.onFail === "destroy_all") {
      failValueLoss = attemptDirectCost + mainPrice;
    }

    // 成功时收益（按直接买目标卡的价值减去主卡与材料成本）
    const successProfit = targetPrice - mainPrice - attemptDirectCost;
    // 失败时收益（负值）
    const failProfit = -failValueLoss;

    // 单次期望净收益 (EV)
    const ev = p * successProfit + q * failProfit;

    // 卖出套现后的期望净收益（考虑 25% 税）
    const netTargetAfterTax = targetPrice * (1 - taxRate);
    const evSellAfterTax =
      p * (netTargetAfterTax - mainPrice - attemptDirectCost) + q * failProfit;

    // 几何分布：若主卡不降不毁，成功所需期望尝试次数 = 1/p，期望消耗材料成本 = attemptDirectCost / p
    const expectedAttempts = 1 / p;
    const expectedTotalCostKeepMain = mainPrice + attemptDirectCost / p;
    const expectedAdditionalCost =
      recipe.onFail === "keep_main"
        ? attemptDirectCost / p
        : failValueLoss * (q / p) + attemptDirectCost;

    // 相比直接买目标卡的差价（>0 代表自己合更省钱）
    const savingsVsBuy = targetPrice - expectedTotalCostKeepMain;

    // 盈亏平衡成功率 p_be
    // p * (target - main - cost) + (1 - p) * (-failLoss) = 0
    const denominator = targetPrice - mainPrice - attemptDirectCost + failValueLoss;
    const breakEvenP =
      denominator > 0 ? Math.min(1, Math.max(0, failValueLoss / denominator)) : 1;

    // 盈亏平衡材料最高可接受价格（在 keep_main 情况下）
    // p * (target - main - mat - fee) + (1-p) * (-(mat+fee)) = 0  =>  mat + fee = p * (target - main)
    const breakEvenMatPrice = Math.max(0, p * (targetPrice - mainPrice) - fee);

    // 连续试 k 次至少成功 1 次的概率
    const riskCurve = [1, 2, 3, 5, 8, 10, 15, 20].map((k) => ({
      attempts: k,
      atLeastOne: 1 - Math.pow(q, k),
      allFail: Math.pow(q, k),
      totalCost: mainPrice + k * attemptDirectCost
    }));

    return {
      recipe,
      p,
      q,
      mainPrice,
      matPrice,
      targetPrice,
      fee,
      attemptDirectCost,
      failValueLoss,
      successProfit,
      failProfit,
      ev,
      evSellAfterTax,
      expectedAttempts,
      expectedTotalCostKeepMain,
      expectedAdditionalCost,
      savingsVsBuy,
      breakEvenP,
      breakEvenMatPrice,
      riskCurve
    };
  }

  /**
   * 动态规划 (DP) 求解从 1突 到目标突数 targetLevel 的最小期望成本路线
   * 允许每个等级选择：
   *  - 直接从拍卖行购买该突数市场价
   *  - 用任意可用配方合成（使用 DP 已算出的最优主卡和材料成本）
   */
  function solveOptimalPath(rules, pricesWan, targetLevel) {
    const dpCost = {};
    const dpChoice = {};
    const maxLevel = Math.max(targetLevel, 7);

    // 1突只能直接购买
    dpCost[1] = Number(pricesWan[1] || 0);
    dpChoice[1] = { mode: "buy", level: 1, cost: dpCost[1], desc: "拍卖行直购 1突" };

    for (let lvl = 2; lvl <= maxLevel; lvl++) {
      // 默认基准：拍卖行直购
      let bestCost = Number(pricesWan[lvl] || Infinity);
      let bestChoice = {
        mode: "buy",
        level: lvl,
        cost: bestCost,
        desc: `拍卖行直购 ${lvl}突`
      };

      const candidates = getRecipesForTarget(rules, lvl);
      for (const r of candidates) {
        if (r.main >= lvl || r.material >= lvl) continue;
        const p = Math.max(0.0001, Math.min(1, Number(r.successRate)));
        const q = 1 - p;
        const mainC = dpCost[r.main];
        const matC = dpCost[r.material];
        const fee = Number(r.fee || 0);

        let totalExpected;
        if (r.onFail === "keep_main") {
          totalExpected = mainC + (matC + fee) / p;
        } else if (r.onFail === "drop_one") {
          const dropC = r.main > 1 ? dpCost[r.main - 1] : 0;
          // 简化期望：E[X] = mainC + (matC + fee + q*(mainC - dropC)) / p
          totalExpected =
            mainC + (matC + fee + q * Math.max(0, mainC - dropC)) / p;
        } else {
          // destroy_all: E[X] = (mainC + matC + fee) / p
          totalExpected = (mainC + matC + fee) / p;
        }

        if (totalExpected < bestCost) {
          bestCost = totalExpected;
          bestChoice = {
            mode: r.type === "lucky" ? "lucky" : "normal",
            level: lvl,
            main: r.main,
            material: r.material,
            successRate: p,
            onFail: r.onFail,
            cost: totalExpected,
            desc:
              r.type === "lucky"
                ? `幸运突破 ${r.main}突 + ${r.material}突 (${(p * 100).toFixed(1)}%)`
                : `常规合并 ${r.main}突 + ${r.material}突 (100%)`
          };
        }
      }

      dpCost[lvl] = bestCost;
      dpChoice[lvl] = bestChoice;
    }

    // 回溯完整步骤
    const steps = [];
    for (let lvl = 1; lvl <= targetLevel; lvl++) {
      const ch = dpChoice[lvl];
      const marketP = Number(pricesWan[lvl] || 0);
      steps.push({
        level: lvl,
        marketPrice: marketP,
        optimalCost: dpCost[lvl],
        diffVsMarket: marketP - dpCost[lvl],
        choice: ch
      });
    }

    return {
      targetLevel,
      optimalTotal: dpCost[targetLevel],
      marketDirect: Number(pricesWan[targetLevel] || 0),
      savings: Number(pricesWan[targetLevel] || 0) - dpCost[targetLevel],
      steps,
      dpCost,
      dpChoice
    };
  }

  /**
   * 蒙特卡洛模拟：对单个配方执行 N 次“直到成功为止”的模拟
   */
  function runMonteCarlo(recipe, pricesWan, trials = 5000) {
    const p = Math.max(0.0001, Math.min(1, Number(recipe.successRate)));
    const mainPrice = Number(pricesWan[recipe.main] || 0);
    const matPrice = Number(pricesWan[recipe.material] || 0);
    const targetPrice = Number(pricesWan[recipe.target] || 0);
    const fee = Number(recipe.fee || 0);
    const attemptCost = matPrice + fee;

    const costs = new Array(trials);
    const attemptCounts = new Array(trials);
    let winProfitCount = 0;

    for (let i = 0; i < trials; i++) {
      let attempts = 0;
      let spent = mainPrice;
      const maxCap = 200;
      while (attempts < maxCap) {
        attempts++;
        spent += attemptCost;
        if (Math.random() < p) {
          break;
        }
        if (recipe.onFail === "destroy_all") {
          spent += mainPrice;
        } else if (recipe.onFail === "drop_one" && recipe.main > 1) {
          spent += Math.max(0, mainPrice - Number(pricesWan[recipe.main - 1] || 0));
        }
      }
      costs[i] = spent;
      attemptCounts[i] = attempts;
      if (spent <= targetPrice) winProfitCount++;
    }

    costs.sort((a, b) => a - b);
    attemptCounts.sort((a, b) => a - b);

    const pick = (arr, pct) => arr[Math.min(arr.length - 1, Math.floor(pct * arr.length))];
    const avgCost = costs.reduce((s, v) => s + v, 0) / trials;
    const avgAttempts = attemptCounts.reduce((s, v) => s + v, 0) / trials;

    // 构造直方图（10个区间，覆盖 min 到 P95）
    const minC = costs[0];
    const maxC = pick(costs, 0.96);
    const span = Math.max(1, maxC - minC);
    const bins = 10;
    const histogram = Array.from({ length: bins }, (_, idx) => ({
      from: minC + (span * idx) / bins,
      to: minC + (span * (idx + 1)) / bins,
      count: 0
    }));
    for (const c of costs) {
      const idx = Math.min(bins - 1, Math.max(0, Math.floor(((c - minC) / span) * bins)));
      histogram[idx].count++;
    }

    return {
      trials,
      avgCost,
      avgAttempts,
      p10: pick(costs, 0.10),
      p50: pick(costs, 0.50),
      p90: pick(costs, 0.90),
      minCost: costs[0],
      maxCost: costs[costs.length - 1],
      profitRate: winProfitCount / trials,
      histogram,
      targetPrice
    };
  }

  return {
    findRecipe,
    getRecipesForTarget,
    evaluateRecipe,
    solveOptimalPath,
    runMonteCarlo
  };
})();
