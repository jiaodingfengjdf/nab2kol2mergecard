"""Deterministic chat planning for explicit combinations and ordered real outcomes."""
import json
import math
import re
import unicodedata

from app.db.database import get_conn
from app.engine.math_core import (
    combination_key, compute_starred_lucky_prob, equiv_to_card_state,
    generate_dynamic_playbooks, rank_star_to_equiv,
)
from app.engine.next_attempt import WINDOW, next_rate, repeated
from app.services.feedback_import_audit import attempt_history

PAIR = re.compile(r"(?<!\d)([1-6])突?(?:([0-3])星)?(?:\+|加|合)(\d{1,2})(?!\d)(突|张(?:1突)?)?(?:([0-3])星)?")
GOAL = re.compile(r"([1-6])突?(?:冲到?|升到?|到|→)([2-7])突?")
NUM = r"[一二两三四五六七八九十\d]{1,3}"


def clean(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).replace("图", "突")


def number(word):
    if word.isdecimal():
        return int(word)
    digits = "零一二三四五六七八九"
    word = word.replace("两", "二")
    if "十" in word:
        tens, _, ones = word.partition("十")
        return number(tens or "一")*10 + (number(ones) if ones else 0)
    if len(word) == 1 and word in digits:
        return digits.index(word)
    raise ValueError("请用阿拉伯数字写出次数。")


def pair(match):
    left, stars, right, unit, extra = match.groups()
    rank, sub = int(left), int(right)
    main = rank_star_to_equiv(rank, int(stars or 0))
    if equiv_to_card_state(main)["stars"] != int(stars or 0):
        raise ValueError("该主卡星级不存在，请核对。")
    if unit == "突" or extra:
        if not 1 <= sub <= 6:
            raise ValueError("请填写 1 至 6 突的副卡。")
        sub = rank_star_to_equiv(sub, int(extra or 0))
        if equiv_to_card_state(sub)["stars"] != int(extra or 0):
            raise ValueError("该副卡星级不存在，请核对。")
    if not 1 <= sub <= 64:
        raise ValueError("请核对副卡张数。")
    return main, sub


def results(fragment):
    """Accept explicit sequences and counted runs. Never infer results from a probability question."""
    part = re.split(r"接下来|打算|准备|然后|现在|换成|想点|如果|假如|(?:成功|失败|成|败)(?:的)?(?:概率|几率|率|需要|的话)|概率|几率|能不能|能成|怎么|多少", fragment)[0]
    part = re.sub(r"([成败炸])了?(?=几次|多少次|几手)", "", part)
    part = part.replace("成功", "成").replace("失败", "败").replace("炸", "败").replace("输", "败").replace("赢", "成")
    runs = re.findall(rf"(?:连续|连)?([成败])了?({NUM})(?:次|手|把|下)?|(?:连续|连|点了?)?({NUM})(?:次|手|把|下)(?:都|全都|全|全部|全部都)?([成败])", part)
    if runs:
        sequence = ""
        for a, b, c, d in runs:
            n = number(b or c)
            if not 1 <= n <= 100:
                raise ValueError("一次最多核对 100 手。")
            sequence += (a or d)*n
        return sequence
    part = re.sub(r"[，,、/→\-了。!！:：]", "", part)
    match = re.fullmatch(r"(?:结果是?|记录|刚才|刚刚|点|依次|顺序|为|是)*([成败]+)", part)
    return match[1] if match else ""


def parse(text):
    matches = list(PAIR.finditer(text))
    events, targets = [], []
    for i, m in enumerate(matches):
        main, sub = pair(m)
        fragment = text[m.end():matches[i+1].start() if i+1 < len(matches) else None]
        seq = results(fragment)
        if seq:
            if sub >= equiv_to_card_state(main)["gap_to_next_rank"]:
                raise ValueError("满额升星不计入随机突破记录，请核对副卡等级和张数。")
            events.extend((combination_key(main, sub), "success" if x=="成" else "fail") for x in seq)
        elif re.search(r"一直(?:连)?(?:成|败|失败|炸)|连(?:成|败|炸)[,，。]",fragment):
            continue
        else:
            targets.append((main, sub, m.group(), m[4] == "突"))
    if len(events) > 100 or len(targets) > 8:
        raise ValueError("请一次最多核对 100 手，比较 8 种点法。")
    return events, targets


def format_sequence(events):
    return " → ".join(f"{key}{'成' if outcome == 'success' else '败'}" for key,outcome in events)


def threshold(h, base, goal):
    # The failure-only forecast becomes constant after WINDOW losses.
    remaining = math.log1p(-goal)
    for i in range(WINDOW):
        remaining -= math.log1p(-next_rate(h, base, i))
        if remaining >= -1e-14:
            return i+1
    return WINDOW + math.ceil(remaining/math.log1p(-next_rate(h,base,WINDOW)))


def forecast(main, sub, label, explicit_rank, budget, histories, attempts=None):
    st = equiv_to_card_state(main)
    gap, rank = st["gap_to_next_rank"], st["rank"]
    title = f"### {label} · {st['label']} 冲 {rank+1}突"
    if explicit_rank and sub > main:
        return (title + "\n副卡等级高于主卡，不按该顺序预测。若想让高突卡做主卡，请交换左右顺序。"
                "若想连续升突，请写成“2冲4”。")
    if sub >= gap:
        left = sub-gap
        return (title + f"\n按满额升星计算，成功 **100%**，失败 **0%**。已有主卡需补 {gap} 张 1突当量，"
                f"完成 1 个升突阶段，不需要碰运气。"
                + (f"只投入 {gap} 张，余 {left} 张留用。" if left and not explicit_rank else "")
                + (f"\n当前预算还缺 {gap-budget} 张。" if budget < gap else f"\n预算可覆盖，剩 {budget-gap} 张。"))
    key = combination_key(main, sub)
    h = histories.get(key)
    base = compute_starred_lucky_prob(main, sub)
    p = next_rate(h, base)
    times = budget // sub
    if attempts is not None:
        times = min(times, attempts)
    cost = times*sub
    expected, loss = 0., 1.
    for i in range(WINDOW):
        expected += loss
        loss *= 1-next_rate(h, base, i)
    expected += loss/next_rate(h, base, WINDOW)
    reach = repeated(h, base, times)
    hit = (h or {}).get("selected_name", "固定基准")
    result = [title, f"下一手成功 **{p:.2%}**，失败 **{1-p:.2%}**。采用{hit}，固定基准 {base:.2%}。"]
    cross = next((f for f in (h or {}).get("comparisons", []) if f["id"]=="switch"), None)
    if cross and cross["context"] != "—":
        result.append(f"过去同样前序转到 {key}：{cross['wins']} 成 / {cross['group_n']} 手。"
                      + (cross["reason"] or ("已采用跨组合预测" if h["selected"]=="switch" else "其他模型评分更优")))
    else:
        result.append("没有可用于本次切换的前序证据，不额外加减胜率。")
    card = equiv_to_card_state(sub)
    prep = f"先合成 1 张{card['label']}副卡" if not card["progress"] else "该当量带有未满星进度，请核对游戏能否投放"
    result.append(f"每手用 {sub} 张 1突当量" + (f"，{prep}" if sub>1 else "") + "，成功即停。")
    result.append(f"保持该点法且材料无限，平均 {expected:.2f} 手、消耗 {expected*sub:.2f} 张 1突当量，不是保底。")
    estimates = [threshold(h, base, goal) for goal in (.5, .9)]
    result.append("按相同点法，累计成功率达到 " + "；".join(
        f"{goal}% 至少需 {n} 手预算（{n*sub} 张）" for goal,n in zip((50,90),estimates)) + "。")
    if times:
        probability = ">99.99%" if reach >= .99995 else f"{reach:.2%}"
        result.append(f"预算内可试 {times} 手，最多用 {cost} 张，至少成一次 {probability}。")
    else:
        result.append(f"当前预算不够一次，还缺 {sub-budget} 张。")
    if budget >= gap:
        result.append(f"优先稳升：投入 {gap} 张当量可直接升级，避免重复消耗。")
    elif budget:
        plans = generate_dynamic_playbooks(main, budget, histories=histories)
        best = next((x for x in plans["playbooks"] if x["id"]==plans["recommended_id"]), None)
        if best and best["next_action"]:
            result.append(f"预算内推荐：{best['next_action']['title']}。按此路线晋级率 {best['reach_next_rank_prob']:.2%}。")
    return "\n".join(result)


def plan_question(question, history, budget):
    text = clean(question)
    previous = next((clean(t["content"]) for t in reversed(history) if t.get("role")=="user" and
                     t.get("content") and PAIR.search(clean(t["content"]))), "")
    goal = GOAL.search(text)
    events, targets = parse(text)
    if not targets and events and re.search(r"下一手|再来|继续点|再点|接下来",text):
        last = list(PAIR.finditer(text))[-1]
        targets = [(*pair(last), last.group(), last[4] == "突")]
    vague = re.search(r"一直(?:连)?(?:成|败|失败|炸)|连(?:成|败|炸)[,，。]",text)
    if vague and not targets and not events:
        return {"answer":"请补充实际次数或成败顺序，例如“2+1 连败3次，下一手 4+3”。未写入实盘。","records":[]}
    if not targets and not events and not goal:
        if not previous or not re.search(r"几手|几次|多少张|成功率|失败率|概率|点法|只有|剩下|换成|再点|还有|那用",text):
            return None
        old_events, targets = parse(previous)
        if old_events and not targets:
            last = list(PAIR.finditer(previous))[-1]
            targets = [(*pair(last), last.group(), last[4] == "突")]
        if not targets:
            return None
    amount = re.search(rf"(?:手里有|还有|只有|库存|剩下?|预算|我有|现在有|手头有?|共|总共|带了)({NUM})张",text)
    if not amount:
        amount = re.search(rf"(?<![+加合0-9])({NUM})张(?:够|能|底卡|可以|的话)", text)
    if amount:
        budget = number(amount[1])
    elif previous and not PAIR.search(text) and not goal:
        last_amount = re.search(rf"(?:还有|只有|库存|剩下?|预算|我有|现在有|手头有?)({NUM})张",previous)
        if last_amount:
            budget = number(last_amount[1])
    if not 0 <= budget <= 500:
        raise ValueError("请把预算设在 0 到 500 张之间。")
    times = re.search(rf"(?:最多|再|想|计划|准备)(?:点|试|冲)?({NUM})(?:手|次|把)", text)
    attempts = number(times[1]) if times else None
    preview = events
    if not events and targets and previous and history and "未写入" in history[-1].get("content",""):
        prior_events, _ = parse(previous)
        if prior_events:
            preview = prior_events
    recent = []
    with get_conn() as conn:
        histories = attempt_history(conn, preview=preview, recent=recent)
    lines = []
    if vague:
        lines.append("未提供完整的连续次数，本次只用已记录的实盘，未推定连胜或连败次数。")
    if events:
        lines.append(f"前序预览 · {len(events)} 手（未写入）\n{format_sequence(events)}")
    elif preview:
        lines.append("沿用上一轮未入库前序，仅作推演：" + format_sequence(preview[-3:]))
    elif recent:
        lines.append("最近实盘（旧到新）：" + format_sequence(recent))
    if preview and targets and any(combination_key(t[0], t[1]) == preview[-1][0] for t in targets):
        lines.append("同组合预测只使用已确认实盘；补记后请再问一次以更新同组合统计。")
    if targets or goal:
        lines.append(f"按已有主卡、另有 {budget} 张 1突计算。简写 A+B 的 B 表示 1突张数；副卡等级请写“4突+2突”。")
    if goal:
        start, end = map(int, goal.groups())
        if start >= end:
            raise ValueError("目标等级需高于主卡等级。")
        need = 2**(end-1)-2**(start-1)
        steps = " → ".join(f"{r}突补{2**(r-1)}张" for r in range(start,end))
        lines.append(f"### {start}突冲{end}突\n稳升路线：{steps}。共 {end-start} 个升突阶段，需 {need} 张额外底卡。"
                     + (f"还缺 {need-budget} 张。" if budget<need else "预算足够，满额成功率 100%。"))
    for target in targets:
        lines.append(forecast(*target, budget, histories, attempts))
    if targets:
        lines.append("次数只计主卡突破，不含准备副卡。不同方案各自使用同一份预算，预测不能保证下一手结果。")
    records = confirmable(text) if events else []
    if records:
        if recent and events[-3:] == recent[-len(events):]:
            lines.append("注意：这段结果与最近流水相同，已记过请勿重复确认。")
        lines.append("仅在这些是刚刚发生、尚未记录的实盘时确认。不会扣减大厅库存。")
    elif events:
        lines.append("仅作前序推演，不会写入实盘。")
    return {"answer":"\n\n".join(lines), "records":records}


def confirmable(question):
    text = clean(question)
    if len(text)>2000 or re.search(r"假如|假设|如果|比如|例如|昨天|前天|上周|之前|模拟|已经记录",text):
        return []
    return parse(text)[0]
