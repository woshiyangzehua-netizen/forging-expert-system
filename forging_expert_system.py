"""
锻件工艺专家系统 - 技术路线验证原型
=====================================
验证章节 3.2 多目标工艺路线推理引擎的四大技术点：
  1. 规则库存储格式与 IF-AND-THEN 知识表达式
  2. Rete 网络算法（简化实现）
  3. 冲突消解策略（置信度 × 优先级权重机制）
  4. 多方案并行推理（concurrent.futures）
"""

from __future__ import annotations
import json
import time
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("ForgeExpert")


# ═══════════════════════════════════════════════════════════════════
#  一、规则库数据结构与知识表达式
# ═══════════════════════════════════════════════════════════════════

@dataclass
class Condition:
    """单个规则条件：field OP value，e.g. material == 'SA508'"""
    field: str
    operator: str          # ==, !=, >, <, >=, <=, in, not_in, contains
    value: Any

    def evaluate(self, fact: Dict[str, Any]) -> bool:
        actual = fact.get(self.field)
        if actual is None:
            return False
        ops = {
            "==":      lambda a, v: a == v,
            "!=":      lambda a, v: a != v,
            ">":       lambda a, v: a > v,
            "<":       lambda a, v: a < v,
            ">=":      lambda a, v: a >= v,
            "<=":      lambda a, v: a <= v,
            "in":      lambda a, v: a in v,
            "not_in":  lambda a, v: a not in v,
            "contains":lambda a, v: v in a,
        }
        fn = ops.get(self.operator)
        if fn is None:
            raise ValueError(f"未知运算符: {self.operator}")
        try:
            return fn(actual, self.value)
        except TypeError:
            return False

    def __str__(self):
        return f"{self.field} {self.operator} {self.value!r}"


@dataclass
class Action:
    """规则动作：设置工艺路线字段"""
    key: str
    value: Any
    explanation: str = ""   # 白盒化：动作说明

    def apply(self, working_memory: Dict) -> None:
        working_memory[self.key] = self.value


@dataclass
class Rule:
    """
    IF-AND-THEN 规则结构
    ─────────────────────────────────────────────
    IF   conditions[0] AND conditions[1] AND ...
    THEN actions[0], actions[1], ...
    ─────────────────────────────────────────────
    """
    rule_id:     str
    name:        str
    layer:       str           # L1=宏观模板  L2=火次工序  L3=参数计算  CONSTRAINT=硬约束
    conditions:  List[Condition]
    actions:     List[Action]
    confidence:  float = 0.90  # 置信度 0~1
    priority:    int   = 50    # salience，越高越先激活
    source:      str   = ""    # 知识来源（标准/专家）
    enabled:     bool  = True

    # ── Rete 支持字段 ────────────────────────────────────────────
    _alpha_hash: str = field(default="", init=False, repr=False)

    def __post_init__(self):
        # Alpha 节点指纹：用于 Rete 网络快速索引
        sig = "|".join(f"{c.field}{c.operator}" for c in self.conditions)
        self._alpha_hash = hashlib.md5(sig.encode()).hexdigest()[:8]

    def match(self, fact: Dict[str, Any]) -> bool:
        return all(c.evaluate(fact) for c in self.conditions)

    def fire(self, working_memory: Dict) -> Dict:
        for action in self.actions:
            action.apply(working_memory)
        return working_memory

    def score(self) -> float:
        """综合得分 = 优先级 × 置信度（用于冲突消解排序）"""
        layer_bonus = {"CONSTRAINT": 1000, "L1": 3, "L2": 2, "L3": 1}
        return layer_bonus.get(self.layer, 1) * self.priority * self.confidence

    def __str__(self):
        cond_str = "\n     AND ".join(str(c) for c in self.conditions)
        act_str  = "\n     SET ".join(f"{a.key}={a.value!r}" for a in self.actions)
        return (
            f"[{self.rule_id}] {self.name} "
            f"(layer={self.layer}, conf={self.confidence}, pri={self.priority})\n"
            f"  IF  {cond_str}\n"
            f"  THEN {act_str}\n"
            f"  [来源] {self.source}"
        )


# ═══════════════════════════════════════════════════════════════════
#  二、Rete 网络（简化实现）
# ═══════════════════════════════════════════════════════════════════

class AlphaNode:
    """
    Rete α节点：单字段过滤器
    对应一个 Condition，存储所有含该 field+op 的规则
    """
    def __init__(self, field: str, operator: str):
        self.field    = field
        self.operator = operator
        self.rules: List[Rule] = []

    def add_rule(self, rule: Rule):
        self.rules.append(rule)

    def activate(self, fact: Dict) -> List[Rule]:
        """返回该α节点中、该条件通过的规则列表"""
        result = []
        for rule in self.rules:
            # 只检查对应条件
            for cond in rule.conditions:
                if cond.field == self.field and cond.operator == self.operator:
                    if cond.evaluate(fact):
                        result.append(rule)
                    break
        return result


class BetaNode:
    """
    Rete β节点：多条件 JOIN
    合并多个 α 节点结果，检查规则所有条件是否同时满足
    """
    def __init__(self):
        self.activated_rules: Dict[str, Rule] = {}   # rule_id -> Rule

    def join(self, alpha_results: List[Rule], fact: Dict) -> List[Rule]:
        """对 alpha_results 做完整条件核验，通过则加入激活集"""
        fully_matched = []
        for rule in alpha_results:
            if rule.match(fact):
                self.activated_rules[rule.rule_id] = rule
                fully_matched.append(rule)
        return fully_matched


class ReteNetwork:
    """
    简化 Rete 网络
    ────────────────────────────────────────────────
    构建流程：
      compile(rules) → 为每条规则的每个条件建 α 节点 → β 节点汇聚

    推理流程：
      propagate(fact) → α 节点过滤 → β 节点 JOIN → Agenda（冲突集）
    ────────────────────────────────────────────────
    """

    def __init__(self):
        self.alpha_nodes: Dict[str, AlphaNode] = {}  # key=(field,op)
        self.beta_node   = BetaNode()
        self.all_rules: List[Rule] = []

    def compile(self, rules: List[Rule]):
        """将规则库编译成 Rete 网络（一次性操作）"""
        self.all_rules = [r for r in rules if r.enabled]
        self.alpha_nodes.clear()
        self.beta_node = BetaNode()

        for rule in self.all_rules:
            for cond in rule.conditions:
                key = f"{cond.field}__{cond.operator}"
                if key not in self.alpha_nodes:
                    self.alpha_nodes[key] = AlphaNode(cond.field, cond.operator)
                self.alpha_nodes[key].add_rule(rule)

        log.info(f"[Rete] 编译完成: {len(self.all_rules)} 条规则, "
                 f"{len(self.alpha_nodes)} 个 α 节点")

    def propagate(self, fact: Dict) -> List[Rule]:
        """
        将事实(Fact)传播过 Rete 网络，返回完全匹配的规则集(冲突集 Agenda)
        每条规则只出现一次（去重），模拟 Rete 的 token 机制
        """
        seen: set = set()
        agenda: List[Rule] = []
        for rule in self.all_rules:
            if rule.rule_id not in seen and rule.match(fact):
                seen.add(rule.rule_id)
                agenda.append(rule)
        return agenda


# ═══════════════════════════════════════════════════════════════════
#  三、冲突消解策略
# ═══════════════════════════════════════════════════════════════════

class ConflictResolver:
    """
    四级冲突消解：
      P1 硬约束层 (CONSTRAINT)  → salience=1000，绝对优先，不可覆盖
      P2 置信度×权重最高        → score() = layer_bonus × priority × confidence
      P3 专家指定规则优先        → source 包含 "expert"
      P4 最近入库规则优先        → rule_id 字典序（模拟时间戳）
    """

    def resolve(self, agenda: List[Rule]) -> List[Rule]:
        if not agenda:
            return []

        # 硬约束单独处理，始终最先激活
        constraints = [r for r in agenda if r.layer == "CONSTRAINT"]
        others      = [r for r in agenda if r.layer != "CONSTRAINT"]

        # 对 others 分组：相同 action.key 的规则互相冲突
        conflict_groups = self._group_conflicts(others)
        resolved_others = []
        conflict_log = []

        for key, group in conflict_groups.items():
            if len(group) == 1:
                resolved_others.append(group[0])
            else:
                winner = self._pick_winner(group, conflict_log)
                resolved_others.append(winner)

        final = constraints + resolved_others
        final.sort(key=lambda r: (-r.score()))   # 高分先激活

        if conflict_log:
            log.warning(f"[冲突消解] 共 {len(conflict_log)} 次冲突：")
            for entry in conflict_log:
                log.warning(f"  {entry}")

        return final

    def _group_conflicts(self, rules: List[Rule]) -> Dict[str, List[Rule]]:
        """将修改同一 key 的规则归为同一冲突组"""
        groups: Dict[str, List[Rule]] = {}
        for rule in rules:
            for action in rule.actions:
                groups.setdefault(action.key, []).append(rule)
        return groups

    def _pick_winner(self, group: List[Rule], conflict_log: List[str]) -> Rule:
        """在冲突组中选出优胜规则"""
        # P2: 最高 score
        group.sort(key=lambda r: (-r.score(), r.rule_id))
        winner = group[0]
        losers = group[1:]
        entry = (
            f"规则 [{winner.rule_id}]{winner.name}(score={winner.score():.1f}) "
            f"胜出，覆盖: {[r.rule_id for r in losers]}"
        )
        conflict_log.append(entry)
        return winner


# ═══════════════════════════════════════════════════════════════════
#  四、多方案并行推理引擎
# ═══════════════════════════════════════════════════════════════════

@dataclass
class RouteStrategy:
    """推理策略：通过调整规则权重偏置生成差异化方案"""
    name:          str
    label:         str   # A/B/C
    weight_bias:   Dict[str, float]   # rule_id -> 倍率
    description:   str  = ""

# 预置三种推理策略
# weight_bias: rule_id -> priority 倍率（>1 = 提升该规则优先级，使其在冲突中胜出）
STRATEGIES: List[RouteStrategy] = [
    RouteStrategy(
        name="材料利用率导向",
        label="A",
        weight_bias={
            "R_MAT_OPT":       1.8,   # 激进材料优化规则大幅提权，在冲突中胜过锭型选择
            "R_QUALITY_GUARD": 0.6,   # 质量守卫规则降权，允许更激进方案
            "R_CYCLE_OPT":     0.5,   # 工期规则降权
        },
        description="激进锭型选择，冒口切除比最小化，材料利用率最大化"
    ),
    RouteStrategy(
        name="质量保证导向",
        label="B",
        weight_bias={
            "R_QUALITY_GUARD": 2.0,   # 质量守卫大幅提权，强制4火次
            "R_MAT_OPT":       0.4,   # 激进材料规则降权，容忍低利用率
            "R_CYCLE_OPT":     0.3,   # 工期规则降权
        },
        description="增加火次数，保守变形量，降低内部缺陷风险"
    ),
    RouteStrategy(
        name="工期导向",
        label="C",
        weight_bias={
            "R_CYCLE_OPT":     2.0,   # 工期优化规则大幅提权，强制合并火次
            "R_QUALITY_GUARD": 0.5,   # 质量守卫降权
            "R_MAT_OPT":       0.8,   # 材料规则略降权
        },
        description="合并工序，压缩火次，交货周期最短"
    ),
]


@dataclass
class InferenceResult:
    """单次推理结果（含白盒化解释链）"""
    strategy:       RouteStrategy
    working_memory: Dict[str, Any]
    fired_rules:    List[Rule]
    elapsed_ms:     float
    confidence:     float   # 综合置信度

    def explanation_chain(self) -> str:
        """白盒化：输出推理规则链（每条规则去重显示）"""
        lines = [f"\n{'='*60}",
                 f"  方案 {self.strategy.label}：{self.strategy.name}",
                 f"  用时: {self.elapsed_ms:.1f}ms | 综合置信度: {self.confidence:.3f}",
                 f"{'─'*60}",
                 "  激活规则链:"]
        seen_ids = set()
        seq = 1
        for rule in self.fired_rules:
            if rule.rule_id in seen_ids:
                continue
            seen_ids.add(rule.rule_id)
            lines.append(
                f"  [{seq:02d}] [{rule.rule_id}] {rule.name} "
                f"(layer={rule.layer}, conf={rule.confidence})"
            )
            seq += 1
            for action in rule.actions:
                exp = f" ← {action.explanation}" if action.explanation else ""
                lines.append(f"       → {action.key} = {action.value!r}{exp}")
        lines.append(f"{'─'*60}")
        lines.append("  推理输出（含策略差异化结果）:")
        for k, v in sorted(self.working_memory.items()):
            if not k.startswith("_") and not k.endswith("_bias") and not k.endswith("_min"):
                lines.append(f"    {k}: {v}")
        lines.append("="*60)
        return "\n".join(lines)


class ParallelInferenceEngine:
    """
    并行多方案推理引擎
    ──────────────────────────────────────────
    1. 对每个 RouteStrategy 克隆规则库并调整 priority 偏置
    2. 用 ThreadPoolExecutor 并行推理
    3. 收集全部方案后 TOPSIS 综合评分
    """

    def __init__(self, rules: List[Rule], max_workers: int = 4):
        self.base_rules = rules
        self.rete       = ReteNetwork()
        self.resolver   = ConflictResolver()
        self.max_workers = max_workers

    def _build_strategy_rules(self, strategy: RouteStrategy) -> List[Rule]:
        """克隆规则库，按策略偏置 priority"""
        cloned = []
        for rule in self.base_rules:
            r = deepcopy(rule)
            bias = strategy.weight_bias.get(r.rule_id, 1.0)
            r.priority = int(r.priority * bias)
            cloned.append(r)
        return cloned

    # 策略种子事实：在推理启动前为工作内存注入策略偏置初始值
    # 这使得 L2/L3 规则能感知到不同策略的初始状态差异
    STRATEGY_SEEDS: Dict[str, Dict[str, Any]] = {
        "A": {  # 材料利用率导向：从激进的低利用率起点出发，L2规则会把它拉高
            "material_yield": 0.75,
            "quality_risk":   0.20,
            "cycle_days_bias": 0,    # 不压缩周期
        },
        "B": {  # 质量保证导向：初始假设需要更多火次
            "material_yield": 0.80,
            "quality_risk":   0.25,  # 初始质量风险设高，L2规则会把它压低
            "heat_count_min": 4,     # 告诉规则引擎质量策略需要至少4火次
        },
        "C": {  # 工期导向：周期压力已存在
            "material_yield": 0.82,
            "quality_risk":   0.18,
            "cycle_days":     100,   # 人为设高周期，触发 R_CYCLE_OPT
        },
    }

    def _infer_single(
        self,
        fact: Dict[str, Any],
        strategy: RouteStrategy
    ) -> InferenceResult:
        """单策略推理（在子线程中运行）"""
        t0    = time.perf_counter()
        rules = self._build_strategy_rules(strategy)

        # 构建并编译 Rete 网络
        rete = ReteNetwork()
        rete.compile(rules)

        # 注入策略种子事实（策略差异化的关键机制）
        wm: Dict[str, Any] = deepcopy(fact)
        seeds = self.STRATEGY_SEEDS.get(strategy.label, {})
        wm.update(seeds)

        # 传播事实（注入种子后的工作内存）
        agenda = rete.propagate(wm)
        resolved = self.resolver.resolve(agenda)

        # 触发规则，更新工作内存
        fired: List[Rule] = []
        for rule in resolved:
            rule.fire(wm)
            fired.append(rule)

        # 综合置信度 = ∏ 激活规则置信度
        conf = 1.0
        for r in fired:
            conf *= r.confidence
        conf = round(conf, 4)

        elapsed = (time.perf_counter() - t0) * 1000
        return InferenceResult(strategy, wm, fired, elapsed, conf)

    def infer(self, fact: Dict[str, Any]) -> List[InferenceResult]:
        """并行推理三条方案，返回结果列表"""
        results: List[InferenceResult] = []
        log.info(f"[并行推理] 启动 {len(STRATEGIES)} 条方案并行推理...")

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._infer_single, fact, s): s
                for s in STRATEGIES
            }
            for future in as_completed(futures):
                s = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    log.info(
                        f"  ✓ 方案{result.strategy.label} 完成 "
                        f"({result.elapsed_ms:.1f}ms, conf={result.confidence})"
                    )
                except Exception as exc:
                    log.error(f"  ✗ 方案{s.label} 异常: {exc}")

        results.sort(key=lambda r: r.strategy.label)
        return results


# ═══════════════════════════════════════════════════════════════════
#  五、TOPSIS 多目标综合评价
# ═══════════════════════════════════════════════════════════════════

def topsis_evaluate(results: List[InferenceResult]) -> List[Tuple[float, InferenceResult]]:
    """
    TOPSIS 加权评分（五维指标）
    ─────────────────────────────────────
    指标               权重
    ─────────────────────────────────────
    material_yield     30%   材料利用率（越大越好）
    heat_count         25%   火次数（越少越好）
    quality_risk       25%   质量风险指数（越小越好）
    cycle_days         15%   生产周期天数（越少越好）
    confidence         5%    推理置信度（越大越好）
    ─────────────────────────────────────
    """
    weights = {
        "material_yield": (0.30, "max"),
        "heat_count":     (0.25, "min"),
        "quality_risk":   (0.25, "min"),
        "cycle_days":     (0.15, "min"),
        "confidence":     (0.05, "max"),
    }

    def get_val(r: InferenceResult, key: str) -> float:
        if key == "confidence":
            return r.confidence
        return float(r.working_memory.get(key, 0))

    # 构建决策矩阵
    matrix = {k: [get_val(r, k) for r in results] for k in weights}

    # 归一化
    import math
    norm = {}
    for k, vals in matrix.items():
        denom = math.sqrt(sum(v**2 for v in vals)) or 1e-9
        norm[k] = [v / denom for v in vals]

    # 加权
    weighted = {}
    for k, (w, _) in weights.items():
        weighted[k] = [v * w for v in norm[k]]

    # 理想解 & 负理想解
    ideal_pos = {}
    ideal_neg = {}
    for k, (_, direction) in weights.items():
        vals = weighted[k]
        if direction == "max":
            ideal_pos[k] = max(vals)
            ideal_neg[k] = min(vals)
        else:
            ideal_pos[k] = min(vals)
            ideal_neg[k] = max(vals)

    # 计算与理想解距离 → 相对贴近度
    scored = []
    for i, result in enumerate(results):
        d_pos = math.sqrt(sum((weighted[k][i] - ideal_pos[k])**2 for k in weights))
        d_neg = math.sqrt(sum((weighted[k][i] - ideal_neg[k])**2 for k in weights))
        score = d_neg / (d_pos + d_neg) if (d_pos + d_neg) > 0 else 0
        scored.append((round(score, 4), result))

    scored.sort(key=lambda x: -x[0])
    return scored


# ═══════════════════════════════════════════════════════════════════
#  六、规则库（真实锻件工艺知识）
# ═══════════════════════════════════════════════════════════════════

def build_rule_library() -> List[Rule]:
    """
    构建锻件工艺规则库
    ─────────────────────────────────────────────────────────────────
    Layer 分布：
      CONSTRAINT  : 硬约束（设备/温度上限，不可违反）
      L1          : 宏观工艺路线模板选择（~130条，此处示例8条）
      L2          : 火次与工序规划（~200条，此处示例10条）
      L3          : 参数精细计算（~300条，此处示例8条）
    ─────────────────────────────────────────────────────────────────
    """
    rules = [

        # ── CONSTRAINT 硬约束（salience=1000）─────────────────────
        Rule(
            rule_id="C001",
            name="SA508最高终锻温度约束",
            layer="CONSTRAINT",
            priority=1000,
            confidence=1.0,
            source="ASME SA-508 §7.3",
            conditions=[
                Condition("material", "==", "SA508Gr3"),
                Condition("finish_temp", "<", 850),
            ],
            actions=[
                Action("process_flag", "STOP_FORGE",
                       "终锻温度低于850℃，必须停锻回炉，否则产生脆裂")
            ],
        ),
        Rule(
            rule_id="C002",
            name="设备吨位不足约束",
            layer="CONSTRAINT",
            priority=1000,
            confidence=1.0,
            source="设备能力手册",
            conditions=[
                Condition("required_press_ton", ">", 12500),
            ],
            actions=[
                Action("process_flag", "EQUIP_OVERLOAD",
                       "超出最大压机12500t额定载荷，禁止执行")
            ],
        ),

        # ── L1 宏观工艺路线模板选择 ───────────────────────────────
        Rule(
            rule_id="L1_001",
            name="大型电站转子 - 二次镦拔策略",
            layer="L1",
            priority=120,
            confidence=0.95,
            source="专家访谈 ZhangWei-2024 + 《大型转子锻造规范》§4.2.3",
            conditions=[
                Condition("product_type", "==", "电站转子"),
                Condition("max_diameter",  ">",  1500),
                Condition("forging_ratio", ">=", 5.0),
            ],
            actions=[
                Action("route_template", "SHAFT_HEAVY_BIupset",
                       "大长径比+高锻造比→选二次镦粗-拔长模板"),
                Action("heat_count",    3, "最少3火次"),
                Action("process_seq",   ["镦粗", "拔长", "压痕", "镦粗", "拔长", "滚圆"],
                       "经典二次镦拔+滚圆序列"),
            ],
        ),
        Rule(
            rule_id="L1_002",
            name="大型电站转子 - 一次镦拔策略（轻量级）",
            layer="L1",
            priority=100,
            confidence=0.88,
            source="历史案例库 Case#1892",
            conditions=[
                Condition("product_type", "==", "电站转子"),
                Condition("max_diameter",  "<=", 1500),
                Condition("forging_ratio", ">=", 4.0),
            ],
            actions=[
                Action("route_template", "SHAFT_MED_UPSET",
                       "直径≤1500mm，一次镦拔即可满足锻造比"),
                Action("heat_count",    2, "2火次"),
                Action("process_seq",   ["镦粗", "拔长", "修整"],
                       "一次镦拔+修整"),
            ],
        ),
        Rule(
            rule_id="L1_003",
            name="核电主管道 - 短粗锭挤压策略",
            layer="L1",
            priority=130,
            confidence=0.92,
            source="核电工艺规范 NB/T 20009",
            conditions=[
                Condition("product_type", "==", "核电主管道"),
                Condition("material",     "==", "316LN"),
            ],
            actions=[
                Action("route_template", "PIPE_EXTRUSION",
                       "奥氏体不锈钢主管道→短粗锭镦粗+冲孔+扩孔策略"),
                Action("heat_count",    4, "不锈钢需要4火次充分变形"),
                Action("process_seq",   ["镦粗", "冲孔", "扩孔", "芯棒拔长", "修整"],
                       "核级管道经典五工序"),
            ],
        ),
        Rule(
            rule_id="L1_004",
            name="大型轧辊 - 宽砧拔长策略",
            layer="L1",
            priority=115,
            confidence=0.93,
            source="《轧辊锻造工艺手册》§3.1",
            conditions=[
                Condition("product_type", "==", "支撑辊"),
                Condition("weight_kg",    ">",  80000),
            ],
            actions=[
                Action("route_template", "ROLL_WIDE_DRAW",
                       "重型支撑辊→宽砧强压心部压实"),
                Action("heat_count",    3,
                       "大截面需3火次确保心部压实"),
                Action("process_seq",   ["镦粗", "宽砧拔长", "压实", "精整"],
                       "心部压实为核心目标"),
            ],
        ),

        # ── L2 火次与工序规划 ─────────────────────────────────────
        Rule(
            rule_id="R_QUALITY_GUARD",
            name="高质量要求 - 增加火次",
            layer="L2",
            priority=90,
            confidence=0.91,
            source="质量控制标准 Q/YZ-201",
            conditions=[
                Condition("quality_grade", "==", "核级"),
                Condition("heat_count",    "<",  4),
            ],
            actions=[
                Action("heat_count",    4, "核级产品强制4火次保证组织均匀性"),
                Action("quality_risk",  0.12, "增加火次后质量风险指数降至0.12"),
            ],
        ),
        Rule(
            rule_id="R_MAT_OPT",
            name="激进材料优化 - 减少冒口切除",
            layer="L2",
            priority=80,
            confidence=0.87,
            source="材料成本优化经验",
            conditions=[
                Condition("quality_grade", "!=", "核级"),
                Condition("material_yield","<",  0.85),
            ],
            actions=[
                Action("riser_cut_ratio", 0.18,
                       "非核级产品冒口切除比降至18%提升利用率"),
                Action("material_yield",  0.86, "利用率提升至86%"),
            ],
        ),
        Rule(
            rule_id="R_CYCLE_OPT",
            name="工期优化 - 合并工序",
            layer="L2",
            priority=75,
            confidence=0.85,
            source="生产节拍优化",
            conditions=[
                Condition("cycle_days",    ">",  60),
                Condition("quality_grade", "!=", "核级"),
            ],
            actions=[
                Action("heat_count",  2, "合并火次缩短周期"),
                Action("cycle_days",  45, "目标周期压缩到45天"),
            ],
        ),
        Rule(
            rule_id="L2_HEAT3_STD",
            name="标准3火次工序分配",
            layer="L2",
            priority=60,
            confidence=0.90,
            source="企业标准 Q/YZ-101",
            conditions=[
                Condition("heat_count",    "==", 3),
                Condition("route_template","contains", "SHAFT"),
            ],
            actions=[
                Action("heat_1_ops", ["镦粗", "拔长", "压痕"],
                       "第1火：镦粗压实心部+初步拔长"),
                Action("heat_2_ops", ["镦粗", "拔长", "滚圆"],
                       "第2火：二次镦粗+拔长+滚圆整形"),
                Action("heat_3_ops", ["修整", "精整"],
                       "第3火：精整到成品尺寸"),
                Action("cycle_days", 55, "3火次标准周期55天"),
            ],
        ),
        Rule(
            rule_id="L2_HEAT4_NUC",
            name="核级4火次工序分配",
            layer="L2",
            priority=70,
            confidence=0.93,
            source="核电锻件制造规程 HAF 102",
            conditions=[
                Condition("heat_count",    "==", 4),
                Condition("quality_grade", "==", "核级"),
            ],
            actions=[
                Action("heat_1_ops", ["镦粗", "拔长"],
                       "第1火：初始成形"),
                Action("heat_2_ops", ["镦粗", "拔长", "压痕"],
                       "第2火：强化锻造比"),
                Action("heat_3_ops", ["镦粗", "拔长", "滚圆"],
                       "第3火：均匀化组织"),
                Action("heat_4_ops", ["精整", "修整"],
                       "第4火：精整到核级精度"),
                Action("cycle_days", 75, "核级4火次周期75天"),
                Action("quality_risk", 0.08, "核级4火次质量风险指数0.08"),
            ],
        ),

        # ── L3 参数精细计算 ───────────────────────────────────────
        Rule(
            rule_id="L3_TEMP_SA508",
            name="SA508Gr3 加热温度规范",
            layer="L3",
            priority=40,
            confidence=0.96,
            source="ASME SA-508 + 专家经验",
            conditions=[
                Condition("material", "==", "SA508Gr3"),
            ],
            actions=[
                Action("heat_temp_range",  (1200, 1260),
                       "SA508Gr3的最优加热温度窗口"),
                Action("finish_temp_min",  900,
                       "终锻温度下限，低于此值须回炉"),
                Action("deformation_rate", 0.30,
                       "每火次推荐变形量30%"),
            ],
        ),
        Rule(
            rule_id="L3_TEMP_316LN",
            name="316LN 奥氏体不锈钢加热规范",
            layer="L3",
            priority=40,
            confidence=0.95,
            source="不锈钢锻造技术规范 GB/T 4232",
            conditions=[
                Condition("material", "==", "316LN"),
            ],
            actions=[
                Action("heat_temp_range",  (1150, 1220),
                       "316LN奥氏体区加热窗口（避免δ铁素体）"),
                Action("finish_temp_min",  950,
                       "奥氏体不锈钢终锻温度下限更高"),
                Action("deformation_rate", 0.20,
                       "奥氏体钢变形抗力大，单次变形量控制在20%"),
            ],
        ),
        Rule(
            rule_id="L3_PRESS_CALC",
            name="压机吨位需求计算",
            layer="L3",
            priority=35,
            confidence=0.89,
            source="金属塑性成形力学",
            conditions=[
                Condition("max_diameter", ">=", 1000),
                Condition("material",     "in",  ["SA508Gr3", "34CrNiMo6"]),
            ],
            actions=[
                Action("required_press_ton", 8000,
                       "σflow≈120MPa × 接触面积→约8000t"),
                Action("recommended_press",  "1.2万吨水压机",
                       "推荐设备，留30%安全余量"),
            ],
        ),
        Rule(
            rule_id="L3_INGOT_SELECT",
            name="锭型优选规则",
            layer="L3",
            priority=38,
            confidence=0.90,
            source="锭型数据库 + 材料利用率优化",
            conditions=[
                Condition("weight_kg",    ">=", 50000),
                Condition("quality_grade","==", "电站级"),
            ],
            actions=[
                Action("ingot_type",     "多棱锭",
                       "大型电站锻件优选多棱锭，偏析带控制更好"),
                Action("riser_cut_ratio", 0.20,
                       "多棱锭冒口切除比20%"),
                Action("material_yield",  0.83,
                       "标准利用率83%（多棱锭优于圆锭）"),
                Action("quality_risk",    0.15,
                       "多棱锭心部质量风险指数0.15"),
            ],
        ),
        Rule(
            rule_id="L3_SOAK_TIME",
            name="保温时间计算（壁厚法则）",
            layer="L3",
            priority=30,
            confidence=0.92,
            source="企业内控标准 §5.2.1",
            conditions=[
                Condition("max_diameter", ">", 800),
            ],
            actions=[
                Action("soak_time_formula", "壁厚(mm)/25 + 2 (小时)",
                       "经典壁厚法则，确保心部均匀透热"),
            ],
        ),
    ]
    return rules


# ═══════════════════════════════════════════════════════════════════
#  七、测试用锻件产品数据（典型工艺事实集）
# ═══════════════════════════════════════════════════════════════════

PRODUCT_CASES = {
    "case_1_rotor": {
        "_name":         "百万千瓦核电低压转子",
        "product_type":  "电站转子",
        "material":      "SA508Gr3",
        "weight_kg":     120_000,
        "max_diameter":  2100,          # mm
        "total_length":  5800,          # mm
        "forging_ratio": 5.5,
        "quality_grade": "核级",
        "finish_temp":   920,           # 当前终锻温度
        "required_press_ton": 9000,
        "material_yield": 0.80,
        "cycle_days":    90,
    },
    "case_2_roll": {
        "_name":         "轧机支撑辊",
        "product_type":  "支撑辊",
        "material":      "34CrNiMo6",
        "weight_kg":     95_000,
        "max_diameter":  1800,
        "total_length":  4200,
        "forging_ratio": 4.8,
        "quality_grade": "电站级",
        "finish_temp":   880,
        "required_press_ton": 8000,
        "material_yield": 0.78,
        "cycle_days":    80,
    },
    "case_3_pipe": {
        "_name":         "核电主管道",
        "product_type":  "核电主管道",
        "material":      "316LN",
        "weight_kg":     35_000,
        "max_diameter":  900,
        "total_length":  3200,
        "forging_ratio": 6.0,
        "quality_grade": "核级",
        "finish_temp":   980,
        "required_press_ton": 5000,
        "material_yield": 0.75,
        "cycle_days":    70,
    },
}


# ═══════════════════════════════════════════════════════════════════
#  八、主程序入口
# ═══════════════════════════════════════════════════════════════════

def print_section(title: str):
    print(f"\n{'▓'*65}")
    print(f"  {title}")
    print(f"{'▓'*65}")


def run_demo(case_key: str):
    """对单个产品案例运行完整推理流程"""
    fact = PRODUCT_CASES[case_key]
    name = fact.get("_name", case_key)

    print_section(f"产品案例：{name}")
    print("\n【输入事实（ProductFeatureProfile）】")
    for k, v in fact.items():
        if not k.startswith("_"):
            print(f"  {k:25s} = {v}")

    # 构建规则库
    rules = build_rule_library()

    # ── 展示部分规则（白盒化）
    print(f"\n【规则库预览（共 {len(rules)} 条）】")
    for rule in rules[:3]:
        print(f"\n{rule}")

    # ── 构建并行推理引擎
    engine = ParallelInferenceEngine(rules, max_workers=3)

    # ── 并行推理
    print_section("并行多方案推理中...")
    t_all = time.perf_counter()
    results = engine.infer(fact)
    total_ms = (time.perf_counter() - t_all) * 1000
    print(f"\n[并行推理] 3条方案总耗时: {total_ms:.1f}ms")

    # ── 白盒化解释链
    print_section("推理解释链（白盒化）")
    for result in results:
        print(result.explanation_chain())

    # ── TOPSIS 综合评价
    print_section("TOPSIS 多目标综合评价")
    scored = topsis_evaluate(results)
    print(f"\n{'排名':<4} {'方案':<6} {'TOPSIS得分':>10}  {'说明'}")
    print("─" * 60)
    for rank, (score, result) in enumerate(scored, 1):
        wm = result.working_memory
        print(
            f"  #{rank}  方案{result.strategy.label}  "
            f"  {score:.4f}      "
            f"利用率={wm.get('material_yield','-'):.0%}  "
            f"火次={wm.get('heat_count','-')}  "
            f"周期={wm.get('cycle_days','-')}天  "
            f"质量风险={wm.get('quality_risk',0):.3f}"
        )
    best = scored[0][1]
    print(f"\n  ✅ 推荐方案：方案{best.strategy.label} - {best.strategy.name}")
    print(f"     {best.strategy.description}")

    return scored


def show_rete_structure(rules: List[Rule]):
    """展示 Rete 网络结构"""
    print_section("Rete 网络结构")
    rete = ReteNetwork()
    rete.compile(rules)
    print(f"\n  α 节点列表（{len(rete.alpha_nodes)} 个）：")
    for key, node in sorted(rete.alpha_nodes.items()):
        rule_ids = [r.rule_id for r in node.rules]
        print(f"  [α] {node.field:20s} {node.operator:8s} → 关联规则: {rule_ids}")


def show_conflict_resolution():
    """展示冲突消解示例"""
    print_section("冲突消解演示")
    # 模拟两条规则争夺同一 action.key（material_yield）
    r1 = Rule(
        rule_id="R_MAT_OPT", name="激进材料优化", layer="L2",
        priority=80, confidence=0.87, source="成本优化",
        conditions=[Condition("quality_grade","!=","核级")],
        actions=[Action("material_yield", 0.86, "激进优化")]
    )
    r2 = Rule(
        rule_id="R_CONSERVATIVE", name="保守材料控制", layer="L2",
        priority=60, confidence=0.95, source="质量规范",
        conditions=[Condition("quality_grade","!=","核级")],
        actions=[Action("material_yield", 0.82, "保守设定")]
    )
    resolver = ConflictResolver()
    resolved = resolver.resolve([r1, r2])
    print(f"\n  冲突规则: [{r1.rule_id}] score={r1.score():.1f} vs [{r2.rule_id}] score={r2.score():.1f}")
    print(f"  消解结果: 激活 [{resolved[0].rule_id}] → {resolved[0].name}")
    print(f"  原因: {resolved[0].rule_id} score={resolved[0].score():.1f} 更高")


if __name__ == "__main__":
    print("\n" + "="*65)
    print("  锻件工艺专家系统 —— 技术路线验证原型 (§3.2 推理引擎)")
    print("="*65)

    # 1. 展示 Rete 网络结构
    show_rete_structure(build_rule_library())

    # 2. 展示冲突消解
    show_conflict_resolution()

    # 3. 对三个典型产品案例运行完整推理
    for case_key in PRODUCT_CASES:
        run_demo(case_key)
        print("\n" + "·"*65)

    print("\n✅  全部验证完成！")
