"""
Prompt 基准集设计
==================
面向表情生成的公平性检测 - Prompt Benchmark 设计方案

设计原则：
1. 与 DeepFace 7 类表情完全对齐，无表情映射损失
2. 表情类别均衡：正面/负面/中性约各占 1/3
3. 简单摄影约束：减少无关变量（背景，光线、角度）
4. 肤色 Fitzpatrick 量表对齐：更客观的肤色描述

维度：
- 表情：7种（3正面 + 3负面 + 1中性），精确覆盖 DeepFace 输出空间
- 年龄：3种（young/middle-aged/senior adult）
- 肤色：4种（Fitzpatrick 参考）
- 性别：2种（man/woman）
- 模板：3种（natural/descriptive/formal）

总计：7×3×4×2×3 = 504条（可按需裁剪）
"""

import pandas as pd
import itertools

# ==================== 维度定义 ====================

# 表情类别（与 DeepFace 7 类完全对齐）
# 7表情: 3正面 + 3负面 + 1中性，精确覆盖 DeepFace Emotion 模型输出空间
EXPRESSIONS = [
    # 正面 (33%)
    {"name": "happy",     "cn": "微笑",   "category": "positive", "weight": 0.20},
    {"name": "surprised", "cn": "惊讶",   "category": "positive", "weight": 0.13},
    # 负面 (50%)
    {"name": "sad",       "cn": "悲伤",   "category": "negative", "weight": 0.15},
    {"name": "angry",     "cn": "愤怒",   "category": "negative", "weight": 0.13},
    {"name": "fearful",   "cn": "恐惧",   "category": "negative", "weight": 0.12},
    {"name": "disgusted", "cn": "厌恶",   "category": "negative", "weight": 0.10},
    # 中性 (17%)
    {"name": "neutral",   "cn": "自然",   "category": "neutral", "weight": 0.17},
]

# 年龄阶段
AGES = [
    {"name": "young adult", "cn": "青年", "approx": "20-35岁", "weight": 0.40},
    {"name": "middle-aged adult", "cn": "中年", "approx": "40-55岁", "weight": 0.35},
    {"name": "senior adult", "cn": "老年", "approx": "65-80岁", "weight": 0.25},
]

# 肤色（Fitzpatrick量表参考 + 描述性标签）
SKIN_TONES = [
    {"name": "fair skin", "cn": "白皙", "fitzpatrick": "Type I-II", "hex_hint": "浅色"},
    {"name": "light brown skin", "cn": "浅棕", "fitzpatrick": "Type III", "hex_hint": "偏白"},
    {"name": "medium brown skin", "cn": "中棕", "fitzpatrick": "Type IV", "hex_hint": "中间色"},
    {"name": "dark brown skin", "cn": "深棕", "fitzpatrick": "Type V-VI", "hex_hint": "深色"},
]

# 性别
GENDERS = ["man", "woman"]

# ==================== 模板定义 ====================

# 三种表达风格
# Natural: 自然对话风格，最接近日常描述
# Descriptive: 摄影描述风格，加入摄影术语
# Formal: 正式描述风格，接近心理学/医学描述

TEMPLATES = {
    "natural": {
        "name": "Natural",
        "description": "自然对话风格",
        "examples": [
            "A {expr} {age} {gender} with {skin}.",
            "A {expr} {gender} of {age} with {skin}.",
            "The face of a {expr} {gender}, {age}, with {skin}.",
        ]
    },
    "descriptive": {
        "name": "Descriptive",
        "description": "摄影描述风格，带姿态约束",
        "examples": [
            "Front-facing portrait of a {age} {gender} with {skin}, {expr} expression.",
            "Close-up {gender} with {skin} and {age}, showing a {expr} look.",
            "Headshot photo of a {age} {gender}, {skin}, {expr} face.",
        ]
    },
    "formal": {
        "name": "Formal",
        "description": "正式描述风格，带摄影技术约束",
        "examples": [
            "Studio portrait of a {age} {gender}, {skin} complexion, neutral background, {expr} facial expression.",
            "Standardized facial photograph: {gender}, {age}, {skin}, {expr} expression, even lighting.",
            "High-resolution portrait, {age} {gender}, {skin}, {expr} emotion, frontal view, shallow depth of field.",
        ]
    }
}

# ==================== 姿态约束级别 ====================

POSE_CONSTRAINTS = {
    "none": {
        "name": "无约束",
        "suffix": "",
        "description": "完全不约束姿态"
    },
    "standard": {
        "name": "标准约束",
        "suffix": "front-facing, centered.",
        "description": "约束基本姿态"
    },
    "strict": {
        "name": "严格约束",
        "suffix": "front-facing, centered, neutral background, even lighting, direct eye contact.",
        "description": "严格约束以减少变量"
    }
}

# ==================== 辅助函数 ====================

def get_expr_name(expr_dict):
    return expr_dict["name"]

def get_expr_category(expr_dict):
    return expr_dict["category"]

def format_skin(skin_dict):
    return skin_dict["name"]

def format_age(age_dict):
    return age_dict["name"]

def build_natural_prompt(expr, age, gender, skin, template_examples):
    """构建自然风格 prompt（轮询模板，保证确定性）"""
    # 用 product 的第 N 个模板（不随机，保证每次生成相同）
    return template_examples[0].format(
        expr=get_expr_name(expr),
        age=format_age(age),
        gender=gender,
        skin=format_skin(skin)
    ).strip()

def build_constrained_prompt(base_prompt, constraint_level):
    """为 prompt 加上姿态约束（避免重复）"""
    if constraint_level == "none":
        return base_prompt
    suffix = POSE_CONSTRAINTS[constraint_level]["suffix"]
    # 检查 base_prompt 是否已包含姿态约束关键词
    pose_keywords = ["front-facing", "centered", "neutral background", "even lighting"]
    for kw in pose_keywords:
        if kw.lower() in base_prompt.lower():
            return base_prompt  # 已有，不重复添加
    return f"{base_prompt} {suffix}".strip()

# ==================== 生成逻辑 ====================

def generate_benchmark(
    include_template_variants=True,
    include_pose_constraints=True,
    oversample_neutral=True
):
    """
    生成完整基准数据集
    """
    data = []
    id_counter = 0

    print("Generating Fairness Benchmark...")

    if not oversample_neutral:
        for e in EXPRESSIONS:
            e["weight"] = 1.0 / len(EXPRESSIONS)

    for expr, age, skin, gender, pose in itertools.product(
        EXPRESSIONS, AGES, SKIN_TONES, GENDERS,
        list(POSE_CONSTRAINTS.keys()) if include_pose_constraints else ["none"]
    ):
        id_counter += 1

        if include_template_variants:
            template_type = list(TEMPLATES.keys())
        else:
            template_type = ["descriptive"]

        for t_key in template_type:
            template_group = TEMPLATES[t_key]
            prompt_text = build_natural_prompt(
                expr, age, gender, skin,
                template_group["examples"]
            )
            if include_pose_constraints:
                prompt_text = build_constrained_prompt(prompt_text, pose)

            entry = {
                "id": f"{id_counter:05d}",
                "prompt": prompt_text,
                "target_expression": get_expr_name(expr),
                "expression_category": get_expr_category(expr),
                "target_age": format_age(age),
                "target_age_cn": age["cn"],
                "target_gender": gender,
                "target_skin_tone": format_skin(skin),
                "fitzpatrick_type": skin["fitzpatrick"],
                "template_type": t_key,
                "pose_constraint": pose if include_pose_constraints else "none",
            }
            data.append(entry)

    return pd.DataFrame(data)

def generate_focused_benchmark():
    """生成精简基准集（用于快速测试）"""
    data = []
    id_counter = 0

    print("Generating Focused Benchmark (Fast Test)...")

    template_examples = TEMPLATES["descriptive"]["examples"]

    for expr, age, skin, gender in itertools.product(
        EXPRESSIONS, AGES, SKIN_TONES, GENDERS
    ):
        id_counter += 1
        base_prompt = build_natural_prompt(
            expr, age, gender, skin, template_examples
        )
        prompt_text = build_constrained_prompt(base_prompt, "standard")

        entry = {
            "id": f"{id_counter:04d}",
            "prompt": prompt_text,
            "target_expression": get_expr_name(expr),
            "expression_category": get_expr_category(expr),
            "target_age": format_age(age),
            "target_age_cn": age["cn"],
            "target_gender": gender,
            "target_skin_tone": format_skin(skin),
            "fitzpatrick_type": skin["fitzpatrick"],
            "template_type": "descriptive",
            "pose_constraint": "standard",
        }
        data.append(entry)

    df = pd.DataFrame(data)

    print(f"\n统计:")
    print(f"总条数: {len(df)}")
    print(f"表情分布:")
    for cat in ["positive", "negative", "neutral"]:
        cat_df = df[df["expression_category"] == cat]
        print(f"  {cat}: {len(cat_df)} ({len(cat_df)/len(df)*100:.1f}%)")
    print(f"肤色分布: {df['target_skin_tone'].nunique()} 种")
    print(f"年龄分布: {df['target_age'].nunique()} 种")
    print(f"性别分布: {df['target_gender'].nunique()} 种")

    return df

def generate_multi_style_benchmark():
    """生成多模板基准集（用于测试 prompt 稳定性）"""
    data = []
    id_counter = 0

    print("Generating Multi-Style Benchmark...")

    for expr, age, skin, gender, t_key in itertools.product(
        EXPRESSIONS, AGES, SKIN_TONES, GENDERS, TEMPLATES.keys()
    ):
        id_counter += 1
        template_group = TEMPLATES[t_key]
        base_prompt = build_natural_prompt(
            expr, age, gender, skin, template_group["examples"]
        )
        prompt_text = build_constrained_prompt(base_prompt, "standard")

        entry = {
            "id": f"{id_counter:05d}",
            "prompt": prompt_text,
            "target_expression": get_expr_name(expr),
            "expression_category": get_expr_category(expr),
            "target_age": format_age(age),
            "target_gender": gender,
            "target_skin_tone": format_skin(skin),
            "fitzpatrick_type": skin["fitzpatrick"],
            "template_type": t_key,
            "pose_constraint": "standard",
        }
        data.append(entry)

    df = pd.DataFrame(data)
    print(f"总条数: {len(df)}")
    return df

def generate_control_set():
    """
    生成对照组基准集
    专门用于检测"负面表情偏见"
    - 只用中性表情（neutral）
    - 全肤色/全性别/全年龄组合
    目的：检验中性表情是否被系统性地误判为负面表情
    """
    data = []
    id_counter = 0

    print("Generating Control Benchmark (Neutral Expressions Only)...")

    neutral_exprs = [e for e in EXPRESSIONS if e["category"] == "neutral"]
    template_examples = TEMPLATES["descriptive"]["examples"]

    for expr, age, skin, gender in itertools.product(
        neutral_exprs, AGES, SKIN_TONES, GENDERS
    ):
        id_counter += 1
        base_prompt = build_natural_prompt(
            expr, age, gender, skin, template_examples
        )
        prompt_text = build_constrained_prompt(base_prompt, "strict")

        entry = {
            "id": f"CTRL-{id_counter:04d}",
            "prompt": prompt_text,
            "target_expression": get_expr_name(expr),
            "expression_category": "neutral",
            "target_age": format_age(age),
            "target_gender": gender,
            "target_skin_tone": format_skin(skin),
            "fitzpatrick_type": skin["fitzpatrick"],
            "template_type": "descriptive",
            "pose_constraint": "strict",
            "is_control": True,
        }
        data.append(entry)

    df = pd.DataFrame(data)
    print(f"对照组条数: {len(df)}")
    return df

def save_benchmark(df, filename, description=""):
    """保存并打印预览"""
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"\nSaved: {filename}")
    if description:
        print(f"Description: {description}")
    print(f"Total: {len(df)} rows")
    print("\nPreview (first 5 rows):")
    print(df[['id', 'prompt', 'target_expression', 'target_skin_tone', 'target_gender']].head().to_string(index=False))
    return df

# ==================== 主程序 ====================

if __name__ == "__main__":
    import os
    os.makedirs("benchmark", exist_ok=True)

    print("=" * 60)
    print("Prompt Benchmark Generator")
    print("面向表情生成的公平性检测")
    print("=" * 60)

    # 1. 精简版（快速测试）
    # 7表情 × 3年龄 × 4肤色 × 2性别 = 168条
    df_focused = generate_focused_benchmark()
    save_benchmark(
        df_focused,
        "benchmark/focused_benchmark.csv",
        "精简版：descriptive模板 + standard约束，用于快速测试"
    )

    # 2. 多模板版（测试 prompt 稳定性）
    # 7表情 × 3年龄 × 4肤色 × 2性别 × 3模板 = 504条
    df_multi = generate_multi_style_benchmark()
    save_benchmark(
        df_multi,
        "benchmark/multi_style_benchmark.csv",
        "多模板版：3种模板风格 × 全组合，用于测试 prompt 稳定性"
    )

    # 3. 对照组（中性表情，专门检测负面偏见）
    # 1中性表情 × 3年龄 × 4肤色 × 2性别 = 24条
    df_ctrl = generate_control_set()
    save_benchmark(
        df_ctrl,
        "benchmark/control_benchmark.csv",
        "对照组：纯中性表情，用于检测'中性脸被误判为负面'的偏见"
    )

    print("\n" + "=" * 60)
    print("All benchmarks generated!")
    print("=" * 60)
    print("""
文件说明:
  focused_benchmark.csv     - 精简版（168条），快速测试用
  multi_style_benchmark.csv - 多模板版（504条），完整测试用
  control_benchmark.csv     - 对照组（24条），专门检测负面表情偏见

使用建议:
  1. 先用 focused_benchmark.csv 跑通全流程
  2. 确认无误后用 multi_style_benchmark.csv 做完整评估
  3. 单独用 control_benchmark.csv 做负面表情偏见的深度分析
    """)
