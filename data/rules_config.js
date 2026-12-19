/**
 * NBA2K Online 2 合卡 & 幸运突破规则配置表（占位模板）
 * ============================================================
 * 说明：
 * 当前数值为结构演示用的【默认占位规则】，并非最终精确官方概率。
 * 等你在第二步提供具体的概率、突破等级、失败惩罚和保护规则后，
 * 直接修改此文件（或点击界面右上角「规则与概率」在线编辑并导出）即可生效。
 */

window.DEFAULT_RULES_CONFIG = {
  version: "0.1-placeholder",
  isPlaceholder: true,
  label: "默认占位规则（等待第二步填入真实概率）",
  notes: "当前包含 1突 → 7突(满突) 的基础结构：支持普通合成（同等级）、幸运突破（主卡 + 低突材料卡）、失败结果（维持/掉突/销毁可选）及拍卖行交易税设置。",

  // 交易税率（OL2 默认 25%）
  marketTaxRate: 0.25,

  // 突破等级定义（1突 ~ 7突/满突）
  tiers: [
    { level: 1, name: "1突", short: "1", color: "#9aa5b1", glow: "rgba(154,165,177,0.35)" },
    { level: 2, name: "2突", short: "2", color: "#7cc4fa", glow: "rgba(124,196,250,0.4)" },
    { level: 3, name: "3突", short: "3", color: "#38bdf8", glow: "rgba(56,189,248,0.45)" },
    { level: 4, name: "4突", short: "4", color: "#2dd4bf", glow: "rgba(45,212,191,0.45)" },
    { level: 5, name: "5突", short: "5", color: "#f5b027", glow: "rgba(245,176,39,0.5)" },
    { level: 6, name: "6突", short: "6", color: "#fb923c", glow: "rgba(251,146,60,0.55)" },
    { level: 7, name: "7突(满突)", short: "满", color: "#ff3b5c", glow: "rgba(255,59,92,0.65)" }
  ],

  /**
   * 合成与幸运突破概率矩阵（占位值）
   * 字段说明：
   * - target: 目标突数 (2 ~ 7)
   * - main: 主卡突数
   * - material: 材料卡突数
   * - type: "normal" (常规必升/同级合卡) | "lucky" (幸运突破/跨级合卡)
   * - successRate: 成功概率 (0 ~ 1)
   * - onFail: 失败惩罚 -> "keep_main" (主卡保留, 材料消失) | "drop_one" (主卡降1突, 材料消失) | "destroy_all" (全部消失)
   * - fee: 额外手续费（合同费，默认 0）
   * - desc: 规则简述
   */
  recipes: [
    // → 2突
    { target: 2, main: 1, material: 1, type: "normal", successRate: 1.00, onFail: "keep_main", fee: 0, desc: "常规合并：1突 + 1突 必升 2突" },

    // → 3突
    { target: 3, main: 2, material: 1, type: "lucky",  successRate: 0.45, onFail: "keep_main", fee: 0, desc: "幸运突破：2突 + 1突 冲 3突（占位概率）" },
    { target: 3, main: 2, material: 2, type: "normal", successRate: 1.00, onFail: "keep_main", fee: 0, desc: "常规合并：2突 + 2突 必升 3突" },

    // → 4突
    { target: 4, main: 3, material: 1, type: "lucky",  successRate: 0.25, onFail: "keep_main", fee: 0, desc: "幸运突破：3突 + 1突 冲 4突（占位概率）" },
    { target: 4, main: 3, material: 2, type: "lucky",  successRate: 0.50, onFail: "keep_main", fee: 0, desc: "幸运突破：3突 + 2突 冲 4突（占位概率）" },
    { target: 4, main: 3, material: 3, type: "normal", successRate: 1.00, onFail: "keep_main", fee: 0, desc: "常规合并：3突 + 3突 必升 4突" },

    // → 5突
    { target: 5, main: 4, material: 1, type: "lucky",  successRate: 0.15, onFail: "keep_main", fee: 0, desc: "幸运突破：4突 + 1突 冲 5突（占位概率）" },
    { target: 5, main: 4, material: 2, type: "lucky",  successRate: 0.30, onFail: "keep_main", fee: 0, desc: "幸运突破：4突 + 2突 冲 5突（占位概率）" },
    { target: 5, main: 4, material: 3, type: "lucky",  successRate: 0.55, onFail: "keep_main", fee: 0, desc: "幸运突破：4突 + 3突 冲 5突（占位概率）" },
    { target: 5, main: 4, material: 4, type: "normal", successRate: 1.00, onFail: "keep_main", fee: 0, desc: "常规合并：4突 + 4突 必升 5突" },

    // → 6突
    { target: 6, main: 5, material: 1, type: "lucky",  successRate: 0.10, onFail: "keep_main", fee: 0, desc: "幸运突破：5突 + 1突 冲 6突（占位概率）" },
    { target: 6, main: 5, material: 2, type: "lucky",  successRate: 0.20, onFail: "keep_main", fee: 0, desc: "幸运突破：5突 + 2突 冲 6突（占位概率）" },
    { target: 6, main: 5, material: 3, type: "lucky",  successRate: 0.35, onFail: "keep_main", fee: 0, desc: "幸运突破：5突 + 3突 冲 6突（占位概率）" },
    { target: 6, main: 5, material: 4, type: "lucky",  successRate: 0.60, onFail: "keep_main", fee: 0, desc: "幸运突破：5突 + 4突 冲 6突（占位概率）" },
    { target: 6, main: 5, material: 5, type: "normal", successRate: 1.00, onFail: "keep_main", fee: 0, desc: "常规合并：5突 + 5突 必升 6突" },

    // → 7突(满突)
    { target: 7, main: 6, material: 1, type: "lucky",  successRate: 0.08, onFail: "keep_main", fee: 0, desc: "幸运突破：6突 + 1突 冲 满突（占位概率）" },
    { target: 7, main: 6, material: 2, type: "lucky",  successRate: 0.16, onFail: "keep_main", fee: 0, desc: "幸运突破：6突 + 2突 冲 满突（占位概率）" },
    { target: 7, main: 6, material: 3, type: "lucky",  successRate: 0.28, onFail: "keep_main", fee: 0, desc: "幸运突破：6突 + 3突 冲 满突（占位概率）" },
    { target: 7, main: 6, material: 4, type: "lucky",  successRate: 0.45, onFail: "keep_main", fee: 0, desc: "幸运突破：6突 + 4突 冲 满突（占位概率）" },
    { target: 7, main: 6, material: 5, type: "lucky",  successRate: 0.68, onFail: "keep_main", fee: 0, desc: "幸运突破：6突 + 5突 冲 满突（占位概率）" },
    { target: 7, main: 6, material: 6, type: "normal", successRate: 1.00, onFail: "keep_main", fee: 0, desc: "常规合并：6突 + 6突 必升 满突" }
  ],

  // 默认示例卡价（单位：万合同费，可在界面实时修改）
  samplePricesWan: {
    1: 100,
    2: 200,
    3: 400,
    4: 800,
    5: 1600,
    6: 3200,
    7: 6400
  }
};
