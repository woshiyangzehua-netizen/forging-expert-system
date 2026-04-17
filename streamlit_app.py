from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

from forging_expert_system import (
    Action,
    Condition,
    ConflictResolver,
    ParallelInferenceEngine,
    PRODUCT_CASES,
    ReteNetwork,
    Rule,
    STRATEGIES,
    build_rule_library,
    topsis_evaluate,
)


st.set_page_config(
    page_title="锻件工艺专家系统技术路线验证",
    page_icon="⚙️",
    layout="wide",
)


st.markdown(
    """
    <style>
    :root {
        --bg: #f5f1e8;
        --card: rgba(255,255,255,0.82);
        --card-strong: rgba(250,245,235,0.96);
        --text: #1d2a33;
        --muted: #55626c;
        --line: rgba(29,42,51,0.12);
        --accent: #b55b2d;
        --ok: #2d7a51;
    }
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(213,166,74,0.18), transparent 28%),
            radial-gradient(circle at right 20%, rgba(47,111,115,0.12), transparent 26%),
            linear-gradient(180deg, #fcfaf5 0%, var(--bg) 100%);
        color: var(--text);
    }
    .hero {
        padding: 1.4rem 1.5rem;
        border: 1px solid var(--line);
        border-radius: 26px;
        background: linear-gradient(135deg, rgba(255,255,255,0.88), rgba(248,241,230,0.95));
        box-shadow: 0 18px 60px rgba(48, 57, 64, 0.08);
        margin-bottom: 1rem;
    }
    .hero h1 { margin: 0; font-size: 2rem; color: #142028; }
    .hero p { margin: 0.5rem 0 0 0; color: var(--muted); line-height: 1.6; }
    .pillars, .step-grid, .focus-grid {
        display: grid;
        gap: 0.75rem;
    }
    .pillars { grid-template-columns: repeat(4, minmax(0, 1fr)); margin: 1rem 0 0.2rem 0; }
    .step-grid { grid-template-columns: repeat(5, minmax(0, 1fr)); }
    .focus-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); margin-top: 0.8rem; }
    .pillar, .focus-card, .section-card, .metric-box, .recommend, .slide-card, .report-card {
        border: 1px solid var(--line);
        background: var(--card);
        box-shadow: 0 10px 35px rgba(48, 57, 64, 0.05);
    }
    .pillar, .focus-card, .slide-card, .report-card { border-radius: 20px; padding: 1rem; }
    .section-card { border-radius: 22px; background: var(--card-strong); padding: 1rem 1.1rem; margin-bottom: 1rem; }
    .pillar .num, .mode-tag, .kicker {
        font-size: 0.82rem; color: var(--accent); letter-spacing: 0.08em; text-transform: uppercase; font-weight: 700;
    }
    .pillar h3, .focus-card h3, .slide-card h3, .report-card h3, .recommend h3 { margin: 0.45rem 0; }
    .pillar p, .caption-text, .slide-card p, .report-card p, .focus-card p { margin: 0; color: var(--muted); line-height: 1.55; font-size: 0.94rem; }
    .step { padding: 1rem; border-radius: 18px; border: 1px solid var(--line); background: rgba(255,255,255,0.75); }
    .step b { display: block; color: #152228; margin-bottom: 0.4rem; }
    .step span { color: var(--muted); line-height: 1.5; font-size: 0.92rem; }
    .metric-box { border-radius: 18px; padding: 0.9rem 1rem; height: 100%; }
    .metric-label { color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { color: #132028; font-size: 1.45rem; font-weight: 700; margin-top: 0.25rem; }
    .metric-note { margin-top: 0.35rem; color: var(--muted); font-size: 0.9rem; }
    .recommend { border-radius: 24px; padding: 1.2rem; background: linear-gradient(135deg, rgba(236,247,240,0.95), rgba(255,255,255,0.88)); }
    .recommend h3 { color: var(--ok); }
    .slide-card { border-radius: 24px; background: linear-gradient(135deg, rgba(255,255,255,0.88), rgba(244,238,226,0.96)); min-height: 220px; }
    .big-score { font-size: 2.5rem; font-weight: 800; color: #17333a; line-height: 1; margin: 0.3rem 0; }
    .kicker { display: inline-block; border-radius: 999px; padding: 0.25rem 0.7rem; background: rgba(181,91,45,0.08); margin-bottom: 0.5rem; }
    @media (max-width: 1100px) {
        .pillars, .step-grid, .focus-grid { grid-template-columns: 1fr 1fr; }
    }
    @media (max-width: 720px) {
        .pillars, .step-grid, .focus-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DISPLAY_LABELS = {
    "product_type": "产品类型",
    "material": "材料牌号",
    "weight_kg": "锻件重量(kg)",
    "max_diameter": "最大直径(mm)",
    "total_length": "总长度(mm)",
    "forging_ratio": "锻造比",
    "quality_grade": "质量等级",
    "finish_temp": "当前终锻温度(°C)",
    "required_press_ton": "设备需求吨位(t)",
    "material_yield": "材料利用率",
    "cycle_days": "生产周期(天)",
    "route_template": "工艺模板",
    "heat_count": "火次",
    "process_seq": "工序序列",
    "heat_temp_range": "加热温度窗口(°C)",
    "finish_temp_min": "终锻温度下限(°C)",
    "deformation_rate": "单火次建议变形量",
    "recommended_press": "推荐设备",
    "ingot_type": "锭型",
    "riser_cut_ratio": "冒口切除比",
    "quality_risk": "质量风险指数",
    "soak_time_formula": "保温时间公式",
    "process_flag": "约束标志",
    "heat_1_ops": "第1火工序",
    "heat_2_ops": "第2火工序",
    "heat_3_ops": "第3火工序",
    "heat_4_ops": "第4火工序",
}

PRODUCT_TYPE_OPTIONS = ["电站转子", "支承辊", "核电主管道"]
PRODUCT_TYPE_ALIASES = {
    "支撑辊": "支承辊",
}
MATERIAL_OPTIONS = ["SA508Gr3", "34CrNiMo6", "316LN"]
QUALITY_GRADE_OPTIONS = ["核级", "电站级"]


def format_value(key: str, value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if key in {"material_yield", "deformation_rate", "riser_cut_ratio"}:
            return f"{value:.0%}"
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if isinstance(value, tuple) and len(value) == 2:
        return f"{value[0]} ~ {value[1]}"
    if isinstance(value, list):
        return " → ".join(str(item) for item in value)
    return str(value)


def numeric_display(value: float, as_percent: bool = False, digits: int = 3) -> str:
    if as_percent:
        return f"{value:.0%}"
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def canonicalize_choice(value: Any, options: List[str], aliases: Dict[str, str] | None = None) -> str:
    text = str(value)
    if aliases:
        text = aliases.get(text, text)
    if text in options:
        return text
    return options[0]


def layer_summary(rules: List[Rule]) -> pd.DataFrame:
    counter = Counter(rule.layer for rule in rules)
    return pd.DataFrame([{"层级": layer, "规则数": count} for layer, count in sorted(counter.items())])


def alpha_summary(rules: List[Rule]) -> Tuple[pd.DataFrame, ReteNetwork]:
    rete = ReteNetwork()
    rete.compile(rules)
    rows = []
    for key, node in sorted(rete.alpha_nodes.items()):
        rows.append(
            {
                "Alpha节点": key,
                "字段": node.field,
                "操作符": node.operator,
                "关联规则数": len(node.rules),
                "关联规则": ", ".join(rule.rule_id for rule in node.rules),
            }
        )
    return pd.DataFrame(rows), rete


def case_options() -> Dict[str, str]:
    return {key: PRODUCT_CASES[key]["_name"] for key in PRODUCT_CASES}


def build_sidebar_input() -> Dict[str, Any]:
    st.sidebar.subheader("模式与输入")
    mode = st.sidebar.radio("页面模式", ["汇报大屏版", "工艺试用与报告版"], help="前者偏讲解展示，后者偏业务试用、记录与导出。")
    source = st.sidebar.radio("输入来源", ["典型案例", "手工录入"])

    if source == "典型案例":
        options = case_options()
        case_key = st.sidebar.selectbox("选择演示案例", list(options.keys()), format_func=lambda x: options[x], index=0)
        fact = deepcopy(PRODUCT_CASES[case_key])
    else:
        case_key = "custom_case"
        fact = {
            "_name": "自定义锻件案例",
            "product_type": "电站转子",
            "material": "SA508Gr3",
            "weight_kg": 80000,
            "max_diameter": 1600,
            "total_length": 4200,
            "forging_ratio": 4.5,
            "quality_grade": "电站级",
            "finish_temp": 930,
            "required_press_ton": 7000,
            "material_yield": 0.8,
            "cycle_days": 70,
        }

    st.sidebar.caption("可以调整输入，让观众直观看到推荐方案如何变化。")
    fact["_name"] = st.sidebar.text_input("案例名称", value=fact.get("_name", case_key))
    fact["product_type"] = canonicalize_choice(fact["product_type"], PRODUCT_TYPE_OPTIONS, PRODUCT_TYPE_ALIASES)
    fact["material"] = canonicalize_choice(fact["material"], MATERIAL_OPTIONS)
    fact["quality_grade"] = canonicalize_choice(fact["quality_grade"], QUALITY_GRADE_OPTIONS)

    fact["product_type"] = st.sidebar.selectbox("产品类型", PRODUCT_TYPE_OPTIONS, index=PRODUCT_TYPE_OPTIONS.index(fact["product_type"]))
    fact["material"] = st.sidebar.selectbox("材料牌号", MATERIAL_OPTIONS, index=MATERIAL_OPTIONS.index(fact["material"]))
    fact["quality_grade"] = st.sidebar.selectbox("质量等级", QUALITY_GRADE_OPTIONS, index=QUALITY_GRADE_OPTIONS.index(fact["quality_grade"]))
    fact["weight_kg"] = st.sidebar.number_input("锻件重量(kg)", min_value=1000, value=int(fact["weight_kg"]), step=1000)
    fact["max_diameter"] = st.sidebar.number_input("最大直径(mm)", min_value=100, value=int(fact["max_diameter"]), step=50)
    fact["total_length"] = st.sidebar.number_input("总长度(mm)", min_value=100, value=int(fact["total_length"]), step=100)
    fact["forging_ratio"] = st.sidebar.number_input("锻造比", min_value=1.0, value=float(fact["forging_ratio"]), step=0.1)
    fact["finish_temp"] = st.sidebar.number_input("当前终锻温度(°C)", min_value=600, value=int(fact["finish_temp"]), step=10)
    fact["required_press_ton"] = st.sidebar.number_input("设备需求吨位(t)", min_value=1000, value=int(fact["required_press_ton"]), step=500)
    fact["material_yield"] = st.sidebar.slider("材料利用率", min_value=0.50, max_value=0.95, value=float(fact["material_yield"]), step=0.01)
    fact["cycle_days"] = st.sidebar.slider("计划周期(天)", min_value=20, max_value=140, value=int(fact["cycle_days"]), step=5)
    return {"mode": mode, "source": source, "case_key": case_key, "fact": fact}


def to_fact_table(fact: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([
        {"字段": DISPLAY_LABELS.get(key, key), "原始键": key, "数值": format_value(key, value)}
        for key, value in fact.items() if not key.startswith("_")
    ])


def build_result_table(results) -> pd.DataFrame:
    rows = []
    for result in results:
        wm = result.working_memory
        rows.append({
            "方案": f"{result.strategy.label} - {result.strategy.name}",
            "说明": result.strategy.description,
            "材料利用率": wm.get("material_yield", 0.0),
            "火次": wm.get("heat_count", 0),
            "质量风险": wm.get("quality_risk", 0.0),
            "周期(天)": wm.get("cycle_days", 0),
            "综合置信度": result.confidence,
            "耗时(ms)": round(result.elapsed_ms, 1),
        })
    return pd.DataFrame(rows)


def build_rank_table(scored: List[Tuple[float, Any]]) -> pd.DataFrame:
    rows = []
    for rank, (score, result) in enumerate(scored, start=1):
        wm = result.working_memory
        rows.append({
            "排名": rank,
            "方案": f"{result.strategy.label} - {result.strategy.name}",
            "TOPSIS分数": score,
            "材料利用率": wm.get("material_yield", 0.0),
            "火次": wm.get("heat_count", 0),
            "质量风险": wm.get("quality_risk", 0.0),
            "周期(天)": wm.get("cycle_days", 0),
            "综合置信度": result.confidence,
        })
    return pd.DataFrame(rows)


def delta_table(base_fact: Dict[str, Any], result) -> pd.DataFrame:
    rows = []
    for key, new_value in result.working_memory.items():
        if key.startswith("_"):
            continue
        old_value = base_fact.get(key)
        if old_value != new_value:
            rows.append({"字段": DISPLAY_LABELS.get(key, key), "输入值": format_value(key, old_value), "推荐值": format_value(key, new_value)})
    return pd.DataFrame(rows)


def extract_key_outputs(result) -> pd.DataFrame:
    keys = ["route_template", "process_seq", "heat_count", "heat_1_ops", "heat_2_ops", "heat_3_ops", "heat_4_ops", "heat_temp_range", "finish_temp_min", "recommended_press", "soak_time_formula", "quality_risk", "material_yield", "cycle_days", "process_flag"]
    return pd.DataFrame([
        {"输出项": DISPLAY_LABELS.get(key, key), "值": format_value(key, result.working_memory[key])}
        for key in keys if key in result.working_memory
    ])


def rules_to_df(rules: List[Rule]) -> pd.DataFrame:
    rows = []
    for rule in rules:
        rows.append({
            "规则ID": rule.rule_id,
            "名称": rule.name,
            "层级": rule.layer,
            "优先级": rule.priority,
            "置信度": rule.confidence,
            "条件": " AND ".join(str(cond) for cond in rule.conditions),
            "动作": "; ".join(f"{act.key}={act.value}" for act in rule.actions),
        })
    return pd.DataFrame(rows)


def build_rule_catalog_df(rules: List[Rule]) -> pd.DataFrame:
    rows = []
    for rule in rules:
        rows.append({
            "规则ID": rule.rule_id,
            "层级": rule.layer,
            "业务含义": rule.name,
            "条件数": len(rule.conditions),
            "动作数": len(rule.actions),
            "条件表达": " AND ".join(str(cond) for cond in rule.conditions),
            "输出字段": ", ".join(action.key for action in rule.actions),
            "优先级": rule.priority,
            "置信度": rule.confidence,
        })
    return pd.DataFrame(rows)


def build_inference_trace(base_fact: Dict[str, Any], result) -> pd.DataFrame:
    wm = deepcopy(base_fact)
    rows = []
    for step, rule in enumerate(result.fired_rules, start=1):
        changed = []
        for action in rule.actions:
            before = wm.get(action.key)
            after = action.value
            if before != after:
                changed.append(
                    f"{DISPLAY_LABELS.get(action.key, action.key)}: "
                    f"{format_value(action.key, before)} -> {format_value(action.key, after)}"
                )
            wm[action.key] = after
        rows.append({
            "步骤": step,
            "规则ID": rule.rule_id,
            "层级": rule.layer,
            "规则名称": rule.name,
            "触发条件": " AND ".join(str(cond) for cond in rule.conditions),
            "数据变化": "；".join(changed) if changed else "无字段变化",
        })
    return pd.DataFrame(rows)


def build_evaluation_criteria_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"指标": "material_yield", "业务含义": "材料利用率", "方向": "越大越好", "权重": "30%"},
        {"指标": "heat_count", "业务含义": "火次", "方向": "越小越好", "权重": "25%"},
        {"指标": "quality_risk", "业务含义": "质量风险指数", "方向": "越小越好", "权重": "25%"},
        {"指标": "cycle_days", "业务含义": "生产周期", "方向": "越小越好", "权重": "15%"},
        {"指标": "confidence", "业务含义": "综合置信度", "方向": "越大越好", "权重": "5%"},
    ])


def build_business_data_relation_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"业务环节": "预定义规则", "业务问题": "专家经验如何结构化沉淀", "数据对象": "Rule / Condition / Action", "系统产物": "规则库、层级、优先级、置信度"},
        {"业务环节": "案例输入", "业务问题": "当前锻件是什么特征与约束", "数据对象": "fact / ProductFeatureProfile", "系统产物": "产品类型、材料、尺寸、质量等级、设备需求"},
        {"业务环节": "推理过程", "业务问题": "哪些规则命中并改写工艺方案", "数据对象": "Agenda / fired_rules / working_memory", "系统产物": "工艺模板、火次、参数、过程标志"},
        {"业务环节": "结果输出", "业务问题": "形成了哪些候选工艺路线", "数据对象": "InferenceResult", "系统产物": "A/B/C 多策略方案"},
        {"业务环节": "评价筛选", "业务问题": "哪套方案最值得推荐", "数据对象": "TOPSIS score / ranking", "系统产物": "推荐方案与排序结果"},
    ])


def build_conflict_demo_df() -> pd.DataFrame:
    r1 = Rule("R_MAT_OPT", "激进材料优化", "L2", [Condition("quality_grade", "!=", "核级")], [Action("material_yield", 0.86, "激进优化")], 0.87, 80, "成本优化")
    r2 = Rule("R_CONSERVATIVE", "保守材料控制", "L2", [Condition("quality_grade", "!=", "核级")], [Action("material_yield", 0.82, "保守设定")], 0.95, 60, "质量规范")
    winner = ConflictResolver().resolve([r1, r2])[0]
    return pd.DataFrame([
        {"规则ID": r1.rule_id, "名称": r1.name, "score": round(r1.score(), 1), "设置值": 0.86, "是否胜出": "是" if winner.rule_id == r1.rule_id else "否"},
        {"规则ID": r2.rule_id, "名称": r2.name, "score": round(r2.score(), 1), "设置值": 0.82, "是否胜出": "是" if winner.rule_id == r2.rule_id else "否"},
    ])


def build_action_map(results) -> pd.DataFrame:
    rows = []
    for result in results:
        for rule in result.fired_rules:
            for action in rule.actions:
                rows.append({
                    "方案": result.strategy.label,
                    "规则ID": rule.rule_id,
                    "层级": rule.layer,
                    "输出键": action.key,
                    "输出值": format_value(action.key, action.value),
                    "解释": action.explanation,
                })
    return pd.DataFrame(rows)


def render_business_process_view(fact, rules, results, scored, best_result):
    st.markdown("### 业务过程与数据关系")
    st.caption("下面这部分按业务人员的阅读顺序组织：先看规则，再看输入，再看推理，再看结果，最后看评价与筛选。")
    st.dataframe(build_business_data_relation_df(), use_container_width=True, hide_index=True)

    section_tabs = st.tabs(["1. 预定义规则", "2. 案例输入", "3. 推理过程", "4. 结果输出", "5. 评价与筛选"])

    with section_tabs[0]:
        st.markdown("#### 规则库是什么")
        st.caption("这里展示系统预先定义好的知识规则，它们是业务经验与规范的结构化表达。")
        st.dataframe(layer_summary(rules), use_container_width=True, hide_index=True)
        st.dataframe(build_rule_catalog_df(rules), use_container_width=True, hide_index=True)

    with section_tabs[1]:
        st.markdown("#### 案例输入是什么")
        st.caption("这里是当前测试案例进入系统时的事实对象，也就是推理的起点。")
        st.dataframe(to_fact_table(fact), use_container_width=True, hide_index=True)
        st.code(json.dumps({k: v for k, v in fact.items() if not k.startswith("_")}, ensure_ascii=False, indent=2), language="json")

    with section_tabs[2]:
        st.markdown("#### 推理过程是什么")
        st.caption("系统会按规则命中顺序逐步改写工作内存，下面能看到每一步是由哪条规则触发、改了哪些字段。")
        trace_df = build_inference_trace(fact, best_result)
        st.dataframe(trace_df, use_container_width=True, hide_index=True)
        st.dataframe(rules_to_df(best_result.fired_rules), use_container_width=True, hide_index=True)

    with section_tabs[3]:
        st.markdown("#### 结果是什么")
        st.caption("并行策略会形成多套候选结果，推荐方案是其中最优的一套。")
        st.dataframe(format_result_df(build_result_table(results)), use_container_width=True, hide_index=True)
        st.markdown("#### 推荐方案的关键输出")
        st.dataframe(extract_key_outputs(best_result), use_container_width=True, hide_index=True)

    with section_tabs[4]:
        st.markdown("#### 评价与筛选是什么")
        st.caption("系统使用 TOPSIS 对候选方案做多目标评价，下面可以看到评价指标、方向、权重以及最终排序。")
        st.dataframe(build_evaluation_criteria_df(), use_container_width=True, hide_index=True)
        st.dataframe(format_result_df(build_rank_table(scored)), use_container_width=True, hide_index=True)


def format_result_df(df: pd.DataFrame) -> pd.DataFrame:
    view = df.copy()
    if "材料利用率" in view:
        view["材料利用率"] = view["材料利用率"].map(lambda x: numeric_display(x, as_percent=True))
    if "质量风险" in view:
        view["质量风险"] = view["质量风险"].map(lambda x: numeric_display(x, digits=3))
    if "综合置信度" in view:
        view["综合置信度"] = view["综合置信度"].map(lambda x: numeric_display(x, digits=4))
    return view


def build_report_payload(fact: Dict[str, Any], scored: List[Tuple[float, Any]]) -> Dict[str, Any]:
    ranking = []
    for score, result in scored:
        ranking.append({
            "label": result.strategy.label,
            "name": result.strategy.name,
            "score": score,
            "confidence": result.confidence,
            "elapsed_ms": result.elapsed_ms,
            "working_memory": {key: result.working_memory[key] for key in result.working_memory if not str(key).startswith("_")},
        })
    best = scored[0][1]
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "case_name": fact.get("_name", "未命名案例"),
        "input_fact": {key: value for key, value in fact.items() if not key.startswith("_")},
        "recommended_strategy": {"label": best.strategy.label, "name": best.strategy.name, "description": best.strategy.description, "confidence": best.confidence},
        "ranking": ranking,
    }


def build_markdown_report(fact: Dict[str, Any], scored: List[Tuple[float, Any]]) -> str:
    best_score, best = scored[0]
    lines = [
        f"# 锻件工艺推荐报告: {fact.get('_name', '未命名案例')}",
        "",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 一、输入事实",
    ]
    for key, value in fact.items():
        if not key.startswith("_"):
            lines.append(f"- {DISPLAY_LABELS.get(key, key)}: {format_value(key, value)}")
    lines.extend(["", "## 二、推荐结论", f"- 推荐方案: {best.strategy.label} - {best.strategy.name}", f"- 方案描述: {best.strategy.description}", f"- TOPSIS分数: {best_score}", f"- 综合置信度: {best.confidence}", "", "## 三、推荐输出"])
    for _, row in extract_key_outputs(best).iterrows():
        lines.append(f"- {row['输出项']}: {row['值']}")
    lines.extend(["", "## 四、候选方案排名"])
    for rank, (score, result) in enumerate(scored, start=1):
        wm = result.working_memory
        lines.append(f"- #{rank} {result.strategy.label} - {result.strategy.name}: score={score}, 材料利用率={format_value('material_yield', wm.get('material_yield'))}, 火次={wm.get('heat_count', '-')}, 周期={wm.get('cycle_days', '-')}, 风险={format_value('quality_risk', wm.get('quality_risk'))}")
    lines.extend(["", "## 五、命中规则链"])
    for rule in best.fired_rules:
        lines.append(f"- [{rule.rule_id}] {rule.name} ({rule.layer}, conf={rule.confidence})")
    return "\n".join(lines)


def build_briefing_script(fact: Dict[str, Any], scored: List[Tuple[float, Any]]) -> str:
    best_score, best = scored[0]
    wm = best.working_memory
    lines = [
        f"讲解主题: {fact.get('_name', '未命名案例')} 的锻件工艺专家系统验证",
        "",
        "开场怎么讲:",
        f"这套系统的目标不是替代工艺设计员，而是把专家经验结构化，形成可追溯、可比较、可推荐的工艺推理流程。当前案例是{fact.get('_name', '该案例')}。",
        "",
        "技术路线怎么讲:",
        "技术路线分成五步。先把锻件特征建模成事实对象，再把专家知识表达成规则库，再用 Rete 网络快速筛选候选规则，然后做冲突消解，最后并行生成多种候选方案并用 TOPSIS 综合推荐。",
        "",
        "当前输入怎么讲:",
        f"当前输入中，产品类型是{fact.get('product_type')}，材料是{fact.get('material')}，质量等级是{fact.get('quality_grade')}，最大直径是{fact.get('max_diameter')}毫米，计划周期是{fact.get('cycle_days')}天。",
        "",
        "结论怎么讲:",
        f"系统最终推荐方案是 {best.strategy.label} - {best.strategy.name}，TOPSIS 分数为 {best_score}，综合置信度为 {best.confidence}。这个方案的核心取舍是 {best.strategy.description}。",
        "",
        "输出怎么讲:",
        f"落到工艺输出，系统给出了工艺模板 {format_value('route_template', wm.get('route_template'))}，火次 {format_value('heat_count', wm.get('heat_count'))}，材料利用率 {format_value('material_yield', wm.get('material_yield'))}，质量风险 {format_value('quality_risk', wm.get('quality_risk'))}，周期 {format_value('cycle_days', wm.get('cycle_days'))} 天。",
        "",
        "价值怎么讲:",
        "这套方案的价值在于，系统不是只给一个答案，而是同时保留材料导向、质量导向和工期导向三种方案，让工艺和制造团队在同一页面上协同判断。",
        "",
        "收尾怎么讲:",
        "所以这次验证说明，锻件工艺专家系统在技术上已经具备可实现路径，在业务上也具备展示、试用和继续扩展的基础。下一步可以继续接入更多规则、案例和报告模板。",
    ]
    return "\n".join(lines)


def build_printable_html_report(fact: Dict[str, Any], scored: List[Tuple[float, Any]]) -> str:
    best_score, best = scored[0]
    fact_rows = []
    for key, value in fact.items():
        if not key.startswith("_"):
            fact_rows.append(f"<tr><th>{DISPLAY_LABELS.get(key, key)}</th><td>{format_value(key, value)}</td></tr>")

    output_rows = []
    for _, row in extract_key_outputs(best).iterrows():
        output_rows.append(f"<tr><th>{row['输出项']}</th><td>{row['值']}</td></tr>")

    rank_rows = []
    for rank, (score, result) in enumerate(scored, start=1):
        wm = result.working_memory
        rank_rows.append(f"<tr><td>{rank}</td><td>{result.strategy.label} - {result.strategy.name}</td><td>{score}</td><td>{format_value('material_yield', wm.get('material_yield'))}</td><td>{format_value('heat_count', wm.get('heat_count'))}</td><td>{format_value('quality_risk', wm.get('quality_risk'))}</td><td>{format_value('cycle_days', wm.get('cycle_days'))}</td></tr>")

    rule_items = []
    for rule in best.fired_rules:
        rule_items.append(f"<li><b>[{rule.rule_id}] {rule.name}</b> ({rule.layer}, conf={rule.confidence})</li>")

    return f"""<!doctype html>
<html lang='zh-CN'>
<head>
<meta charset='utf-8' />
<title>锻件工艺推荐报告</title>
<style>
body {{ font-family: 'Microsoft YaHei', sans-serif; margin: 32px; color: #1d2a33; background: #f7f3ea; }}
.page {{ max-width: 1000px; margin: 0 auto; background: #fff; border: 1px solid #ddd3c2; border-radius: 18px; padding: 28px; }}
h1, h2 {{ margin: 0 0 12px 0; }}
.meta {{ color: #5d6973; margin-bottom: 20px; }}
.card {{ border: 1px solid #e4dccd; border-radius: 14px; padding: 16px; margin: 16px 0; background: #fcfaf6; }}
.score {{ font-size: 34px; font-weight: 700; color: #17333a; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
th, td {{ border: 1px solid #ddd8ca; padding: 10px; text-align: left; vertical-align: top; }}
th {{ background: #f2ede2; width: 28%; }}
ul {{ margin: 10px 0 0 20px; }}
@media print {{ body {{ background: #fff; margin: 0; }} .page {{ border: none; border-radius: 0; }} }}
</style>
</head>
<body>
<div class='page'>
<h1>锻件工艺推荐报告</h1>
<div class='meta'>案例: {fact.get('_name', '未命名案例')} | 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
<div class='card'>
<h2>推荐结论</h2>
<div class='score'>{best.strategy.label} - {best.strategy.name}</div>
<p>{best.strategy.description}</p>
<p>TOPSIS 分数: {best_score} | 综合置信度: {best.confidence} | 推理耗时: {best.elapsed_ms:.1f} ms</p>
</div>
<div class='card'><h2>输入事实</h2><table>{''.join(fact_rows)}</table></div>
<div class='card'><h2>推荐输出</h2><table>{''.join(output_rows)}</table></div>
<div class='card'><h2>候选方案排名</h2><table><tr><th>排名</th><th>方案</th><th>TOPSIS分数</th><th>材料利用率</th><th>火次</th><th>质量风险</th><th>周期</th></tr>{''.join(rank_rows)}</table></div>
<div class='card'><h2>命中规则链</h2><ul>{''.join(rule_items)}</ul></div>
</div>
</body>
</html>"""


def render_header(mode: str):
    st.markdown(
        f"""
        <div class='hero'>
            <div class='mode-tag'>Mode / {mode}</div>
            <h1>锻件工艺专家系统技术路线验证</h1>
            <p>同一套专家推理内核，分别服务两类场景：一类用于技术路线汇报，另一类用于业务试用、案例录入、结果追踪和报告导出。</p>
            <div class='pillars'>
                <div class='pillar'><div class='num'>01 / Knowledge</div><h3>规则库表达</h3><p>把材料、产品类型、锻造比、温度和设备约束表达成 IF-AND-THEN 规则，形成可维护的专家知识库。</p></div>
                <div class='pillar'><div class='num'>02 / Matching</div><h3>Rete 快速匹配</h3><p>将条件拆分到 Alpha 节点，先按字段和操作符过滤，再汇聚为 Agenda，减少重复匹配成本。</p></div>
                <div class='pillar'><div class='num'>03 / Decision</div><h3>冲突消解</h3><p>针对同一输出项的多个候选规则，根据层级、优先级和置信度打分，选出当前最优规则。</p></div>
                <div class='pillar'><div class='num'>04 / Optimization</div><h3>多策略并行推理</h3><p>同时生成材料利用率导向、质量保证导向、工期导向三套方案，再通过多目标评价输出推荐结果。</p></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_common_summary(fact, rules, rete, best_result):
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='metric-box'><div class='metric-label'>案例</div><div class='metric-value'>{fact.get('_name', '案例')}</div><div class='metric-note'>{fact['product_type']} / {fact['material']}</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-box'><div class='metric-label'>规则总数</div><div class='metric-value'>{len(rules)}</div><div class='metric-note'>覆盖约束、路线、火次与参数</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-box'><div class='metric-label'>Alpha节点</div><div class='metric-value'>{len(rete.alpha_nodes)}</div><div class='metric-note'>预编译条件过滤网络</div></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='metric-box'><div class='metric-label'>推荐方案</div><div class='metric-value'>{best_result.strategy.label}</div><div class='metric-note'>{best_result.strategy.name}</div></div>", unsafe_allow_html=True)


def render_process_banner():
    st.markdown("### 技术实现流程")
    st.markdown(
        """
        <div class='section-card'>
            <div class='step-grid'>
                <div class='step'><b>1. 输入事实建模</b><span>把产品、材料、尺寸、设备和质量目标组织成统一事实对象，作为推理起点。</span></div>
                <div class='step'><b>2. 规则网络编译</b><span>将规则库预编译为 Rete 结构，生成字段级 Alpha 节点，加快条件筛选。</span></div>
                <div class='step'><b>3. Agenda 生成</b><span>把输入事实传播到网络中，形成当前案例触发的候选规则集合。</span></div>
                <div class='step'><b>4. 并行策略推理</b><span>针对三种工艺目标同时推理，得到不同偏好的路线、火次与参数方案。</span></div>
                <div class='step'><b>5. 多目标推荐</b><span>综合材料利用率、火次、风险、周期和置信度，输出最适合当前案例的推荐路线。</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_presentation_mode(fact, rules, layer_df, alpha_df, results, scored, best_result):
    render_process_banner()
    result_df = build_result_table(results)
    rank_df = build_rank_table(scored)
    delta_df = delta_table(fact, best_result)
    briefing_script = build_briefing_script(fact, scored)

    st.markdown("### 汇报聚焦视图")
    st.markdown(
        """
        <div class='section-card'>
            <div class='kicker'>Presentation Focus</div>
            <div class='focus-grid'>
                <div class='focus-card'><h3>为什么可行</h3><p>系统不是单一模型打分，而是由规则表达、匹配网络、冲突消解和多目标评价组成，技术路线完整且可解释。</p></div>
                <div class='focus-card'><h3>为什么可信</h3><p>每个输出都能追溯到触发规则、条件命中与动作解释，适合在 IT 与工艺之间建立一致认知。</p></div>
                <div class='focus-card'><h3>为什么有价值</h3><p>同一案例可同时生成质量、材料、工期三个视角的工艺方案，再自动推荐折中最优解。</p></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    slide_col1, slide_col2 = st.columns([1.15, 0.85])
    with slide_col1:
        st.markdown(f"<div class='slide-card'><div class='kicker'>Executive Slide</div><h3>推荐方案 {best_result.strategy.label} - {best_result.strategy.name}</h3><div class='big-score'>{scored[0][0]}</div><p>{best_result.strategy.description}</p><p style='margin-top:0.8rem;'>综合置信度 {best_result.confidence:.4f}，推理耗时 {best_result.elapsed_ms:.1f} ms。</p></div>", unsafe_allow_html=True)
    with slide_col2:
        st.dataframe(format_result_df(rank_df), use_container_width=True, hide_index=True)

    st.markdown("### 可视化对比")
    st.bar_chart(result_df.set_index("方案")[["材料利用率", "火次", "质量风险", "周期(天)"]])

    left, right = st.columns([1.0, 1.1])
    with left:
        st.markdown("### 案例画像")
        st.dataframe(to_fact_table(fact), use_container_width=True, hide_index=True)
        st.markdown("### 关键变化")
        if delta_df.empty:
            st.info("当前推荐方案没有改写输入事实中的关键字段。")
        else:
            st.dataframe(delta_df, use_container_width=True, hide_index=True)
    with right:
        st.markdown("### 推荐输出")
        st.dataframe(extract_key_outputs(best_result), use_container_width=True, hide_index=True)

    st.markdown("### 汇报讲稿")
    g1, g2 = st.columns([1.05, 0.95])
    with g1:
        st.code(briefing_script, language="markdown")
    with g2:
        st.markdown("- 适合 5 到 8 分钟现场讲解。\n- 先讲结论，再讲技术路线，再讲可信性。\n- 对管理层多讲价值，对 IT 多讲结构，对工艺人员多讲规则和输出。")
        st.download_button("下载汇报讲稿", data=briefing_script, file_name=f"forging_briefing_{fact.get('_name','case')}.md".replace(" ", "_"), mime="text/markdown", use_container_width=True)

    st.markdown("### 技术依据")
    tech1, tech2 = st.columns([0.9, 1.1])
    with tech1:
        st.dataframe(layer_df, use_container_width=True, hide_index=True)
        st.dataframe(build_conflict_demo_df(), use_container_width=True, hide_index=True)
    with tech2:
        st.dataframe(alpha_df, use_container_width=True, hide_index=True)

    st.markdown("### 汇报备注")
    st.markdown("- 对管理层：先讲推荐方案和价值，再回到为什么能做、为什么可信。\n- 对 IT 团队：重点展示事实结构、Alpha 节点、动作输出和解释链。\n- 对工艺设计员：重点展示案例输入、规则命中、火次分配和关键工艺参数。")


def render_trial_and_report_mode(fact, rules, alpha_df, results, scored, best_result):
    st.markdown("### 工艺试用与报告")
    result_df = build_result_table(results)
    rank_df = build_rank_table(scored)
    delta_df = delta_table(fact, best_result)
    payload = build_report_payload(fact, scored)
    md_report = build_markdown_report(fact, scored)
    html_report = build_printable_html_report(fact, scored)
    payload_json = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    csv_bytes = rank_df.to_csv(index=False).encode("utf-8-sig")

    st.markdown(f"<div class='report-card'><div class='kicker'>Trial Workspace</div><h3>业务试用结论</h3><p>当前案例推荐 <b>{best_result.strategy.label} - {best_result.strategy.name}</b>，适合直接用于方案比较、评审沟通与记录留档。</p></div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.0, 1.0])
    with col1:
        st.markdown("#### 输入与推荐变化")
        st.dataframe(to_fact_table(fact), use_container_width=True, hide_index=True)
        if delta_df.empty:
            st.info("当前推荐方案没有改写输入事实中的关键字段。")
        else:
            st.dataframe(delta_df, use_container_width=True, hide_index=True)
    with col2:
        st.markdown("#### 推荐输出")
        st.dataframe(extract_key_outputs(best_result), use_container_width=True, hide_index=True)

    st.markdown("#### 候选方案对比")
    st.dataframe(format_result_df(result_df), use_container_width=True, hide_index=True)
    st.dataframe(format_result_df(rank_df), use_container_width=True, hide_index=True)

    st.markdown("#### 报告导出")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("下载 Markdown 报告", data=md_report, file_name=f"forging_report_{fact.get('_name','case')}.md".replace(" ", "_"), mime="text/markdown", use_container_width=True)
    d2.download_button("下载 JSON 结果", data=payload_json.encode("utf-8"), file_name=f"forging_report_{fact.get('_name','case')}.json".replace(" ", "_"), mime="application/json", use_container_width=True)
    d3.download_button("下载方案排名 CSV", data=csv_bytes, file_name=f"forging_rank_{fact.get('_name','case')}.csv".replace(" ", "_"), mime="text/csv", use_container_width=True)
    d4.download_button("下载可打印 HTML 报告", data=html_report.encode("utf-8"), file_name=f"forging_report_{fact.get('_name','case')}.html".replace(" ", "_"), mime="text/html", use_container_width=True)
    st.caption("HTML 报告可直接在浏览器中打开后打印，或另存为 PDF。")

    st.markdown("#### 报告预览")
    preview_tabs = st.tabs(["摘要", "Markdown", "JSON", "HTML", "命中规则", "动作输出"])
    with preview_tabs[0]:
        st.markdown(f"**案例名称**: {fact.get('_name', '-')}\n\n**推荐方案**: {best_result.strategy.label} - {best_result.strategy.name}\n\n**推荐理由**: {best_result.strategy.description}\n\n**TOPSIS分数**: {scored[0][0]}\n\n**综合置信度**: {best_result.confidence}")
    with preview_tabs[1]:
        st.code(md_report, language="markdown")
    with preview_tabs[2]:
        st.code(payload_json, language="json")
    with preview_tabs[3]:
        st.code(html_report, language="html")
    with preview_tabs[4]:
        tabs = st.tabs([f"方案 {result.strategy.label}" for result in results])
        for tab, result in zip(tabs, results):
            with tab:
                st.text(result.explanation_chain())
                st.dataframe(rules_to_df(result.fired_rules), use_container_width=True, hide_index=True)
    with preview_tabs[5]:
        st.dataframe(build_action_map(results), use_container_width=True, hide_index=True)

    with st.expander("查看网络与规则摘要"):
        st.dataframe(alpha_df, use_container_width=True, hide_index=True)
        st.dataframe(rules_to_df(rules), use_container_width=True, hide_index=True)


ui = build_sidebar_input()
mode = ui["mode"]
fact = ui["fact"]

rules = build_rule_library()
layer_df = layer_summary(rules)
alpha_df, rete = alpha_summary(rules)
results = ParallelInferenceEngine(rules, max_workers=3).infer(fact)
scored = topsis_evaluate(results)
best_result = scored[0][1]

render_header(mode)
render_common_summary(fact, rules, rete, best_result)
render_business_process_view(fact, rules, results, scored, best_result)

if mode == "汇报大屏版":
    render_presentation_mode(fact, rules, layer_df, alpha_df, results, scored, best_result)
else:
    render_trial_and_report_mode(fact, rules, alpha_df, results, scored, best_result)
