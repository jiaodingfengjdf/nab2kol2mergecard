"""One-step forecasts. Only observations preceding a hand enter its features."""
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import math

LOCAL = timezone(timedelta(hours=8))
PRIOR, MIN_EVENTS, MIN_GROUP = 20, 30, 5
NAMES = {"streak": "连败档位", "day": "跨天", "interval": "时间间隔",
         "form": "近期冷热", "sequence": "成败序列", "switch": "跨组合前序"}
LOG_THRESHOLD = math.log(20 * len(NAMES))
WINDOW = 10


def timestamp(value):
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and len(value.strip()) > 10:
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    return dt.astimezone(LOCAL) if dt.tzinfo else dt.replace(tzinfo=LOCAL)


def features(base, streak, recent, previous, current):
    result = {"streak": min(streak, 4)}
    if previous and current and current > previous:
        seconds = (current - previous).total_seconds()
        result["day"] = "跨天" if current.date() != previous.date() else "同日"
        result["interval"] = ("不足1分钟" if seconds < 60 else "1至10分钟" if seconds < 600
                              else "10至60分钟" if seconds < 3600 else "1小时及以上")
    if len(recent) >= 3:
        result["sequence"] = "".join("成" if v else "败" for v in recent[-3:])
    if len(recent) == WINDOW:
        diff = sum(recent) - WINDOW * base
        sigma = math.sqrt(WINDOW * base * (1-base))
        result["form"] = "偏热" if diff > sigma else "偏冷" if diff < -sigma else "常态"
    return result


class Score:
    def __init__(self, base):
        self.base = base
        self.groups = defaultdict(lambda: [0, 0])
        self.n = 0
        self.fixed = self.error = self.ratio = 0.
        self.recent = deque(maxlen=MIN_EVENTS)

    def estimate(self, key):
        n, wins = self.groups.get(key, (0, 0))
        return (PRIOR*self.base + wins)/(PRIOR+n)

    def observe(self, key, y):
        p = self.estimate(key)
        fixed, err = (self.base-y)**2, (p-y)**2
        self.fixed += fixed
        self.error += err
        self.recent.append(err-fixed)
        self.ratio += math.log(p/self.base if y else (1-p)/(1-self.base))
        self.n += 1
        group = self.groups[key]
        group[0] += 1
        group[1] += y

    def reason(self, key):
        if key is None:
            return "缺少上下文"
        if self.n < MIN_EVENTS:
            return "可回测记录不足30手"
        if self.groups.get(key, (0,))[0] < MIN_GROUP:
            return "当前分组不足5手"
        if math.fsum(self.recent) >= 0:
            return "最近30手未优于固定基准"
        if self.error >= self.fixed or self.ratio < LOG_THRESHOLD:
            return "累计优势不足"
        return ""

    def report(self, name, key):
        count, wins = self.groups.get(key, (0, 0))
        label = ("4+" if key == 4 else str(key)) if key is not None else "—"
        return dict(id=name, name=NAMES[name], context=label, group_n=count, wins=wins,
                    dynamic=self.estimate(key) if key is not None else None, count=self.n,
                    fixed_brier=self.fixed/self.n if self.n else None,
                    dynamic_brier=self.error/self.n if self.n else None,
                    recent_delta=math.fsum(self.recent)/len(self.recent) if self.n else None,
                    log_ratio=self.ratio, reason=self.reason(key))


def transition_key(bucket, trail):
    """Only use hands completed before the switch to this target."""
    if not trail or trail[-1][0] == bucket:
        return None
    return " → ".join(f"{b}{'成' if result == 'success' else '败'}" for b, result in trail)


class Learner:
    def __init__(self, base):
        self.base = base
        self.models = {name: Score(base) for name in NAMES}
        self.recent = []
        self.last = None
        self.failures = 0

    def observe(self, outcome, at, switch):
        y = int(outcome == "success")
        for name, key in features(self.base, self.failures, self.recent, self.last, at).items():
            self.models[name].observe(key, y)
        if switch:
            self.models["switch"].observe(switch, y)
        self.recent = (self.recent + [y])[-WINDOW:]
        self.failures = 0 if y else self.failures + 1
        self.last = at

    def report(self, now, switch):
        context = features(self.base, self.failures, self.recent, self.last, now)
        if switch:
            context["switch"] = switch
        reports = [m.report(k, context.get(k)) for k, m in self.models.items()]
        # Future waiting times are unknown. Time features only inform the immediate hand.
        order = sorted(self.models, key=lambda k: self.models[k].ratio, reverse=True)
        path = []
        paths = {name: [] for name in NAMES}
        chosen = None
        for offset in range(WINDOW+1):
            keys = context if not offset else features(self.base, self.failures+offset,
                                                       (self.recent+[0]*offset)[-WINDOW:], None, None)
            for name, model in self.models.items():
                paths[name].append(model.estimate(keys[name]) if name in keys else self.base)
            best = next((k for k in order if not self.models[k].reason(keys.get(k))), None)
            if not offset:
                chosen = best
            path.append(self.models[best].estimate(keys[best]) if best else self.base)
        focus = chosen or next(k for k in order if k in context)
        summary = next(r for r in reports if r["id"] == focus)
        streak = self.models["streak"]
        samples, wins = zip(*(streak.groups.get(k, (0, 0)) for k in range(5)))
        rates = [streak.estimate(k) if not streak.reason(k) else self.base for k in range(5)]
        transitions = [now.replace(hour=0, minute=0, second=0, microsecond=0)+timedelta(days=1)]
        if self.last:
            transitions.extend(self.last+timedelta(seconds=t) for t in (1,60,600,3600))
        refresh = min(t for t in transitions if t>now)
        return dict(refresh_at=refresh.isoformat(), base=self.base, failures=self.failures, samples=list(samples), wins=list(wins),
                    count=streak.n, fixed_brier=summary["fixed_brier"], dynamic_brier=summary["dynamic_brier"],
                    recent_delta=summary["recent_delta"], log_ratio=summary["log_ratio"],
                    rates=rates, candidate=[streak.estimate(k) for k in range(5)],
                    paths=paths, prediction=path[0], dynamic=summary["dynamic"], reason=summary["reason"],
                    model="dynamic" if chosen else "fixed", selected=chosen or "fixed", focus=focus,
                    selected_name=NAMES.get(chosen, "固定基准"), comparisons=reports, path=path,
                    last_at=self.last.isoformat() if self.last else None,
                    recent="".join("成" if y else "败" for y in self.recent))


def compare(rows, now=None, preview=(), recent=None):
    now = timestamp(now) or datetime.now(LOCAL)
    learners = {}
    trail = deque(maxlen=3)
    for bucket, outcome, base, *time in rows:
        at = timestamp(time[0]) if time else None
        if not 0 < base < 1 or (at and at > now) or (time and at is None):
            continue
        if bucket not in learners or learners[bucket].base != base:
            learners[bucket] = Learner(base)
        reliable_time = not (len(time) > 1 and time[1] == "agent_sequence")
        learners[bucket].observe(outcome, at if reliable_time else None, transition_key(bucket, trail))
        trail.append((bucket, outcome))
    if recent is not None:
        recent.extend(trail)
    if preview:
        trail.extend(preview)
    return {bucket: learner.report(now, transition_key(bucket, trail)) for bucket, learner in learners.items()}


def next_rate(history, base, extra_failures=0):
    if not history or abs(history["base"]-base) > 1e-6:
        return base
    return history["path"][min(WINDOW, extra_failures)]


def repeated(history, base, attempts, offset=0):
    if attempts <= 0:
        return 0.
    if base == 1:
        return 1.
    first = min(WINDOW, attempts)
    log_loss = sum(math.log1p(-next_rate(history, base, offset+i)) for i in range(first))
    log_loss += (attempts-first)*math.log1p(-next_rate(history, base, WINDOW))
    return -math.expm1(log_loss)
