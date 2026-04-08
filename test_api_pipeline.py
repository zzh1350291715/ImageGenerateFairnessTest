"""
小型 API 测试流程
==================
从 benchmark 中抽取少量样本（5-10张），快速验证：
1. API 连通性
2. 图像生成质量
3. 感知分析是否正常
4. 公平性评估输出

用法:
    python test_api_pipeline.py                 # 默认抽5张
    python test_api_pipeline.py --n 10          # 抽10张
    python test_api_pipeline.py --csv benchmark/control_benchmark.csv  # 指定基准集
"""

import os
import sys
import argparse
import time

# 设置环境
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# 加载 .env
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import numpy as np

# 导入 pipeline 模块
from generation_pipeline import GenerationPipeline, get_config
from perception_analyzer import PerceptionAnalyzer


def select_samples(csv_path: str, n: int = 5, seed: int = 42):
    """
    从基准集中均匀抽取样本
    策略：按肤色×性别×表情分层抽样，保证各维度都有覆盖
    """
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    print(f"基准集: {csv_path}, 共 {len(df)} 条")

    # 确保各表情类型都有覆盖：先每种表情抽1条
    expr_groups = df.groupby('target_expression', group_keys=False)
    sampled_list = [g.sample(min(1, len(g)), random_state=seed) for _, g in expr_groups]

    # 如果需要更多，按肤色补
    sampled = pd.concat(sampled_list, ignore_index=True)
    if len(sampled) < n:
        remaining = df[~df.index.isin(sampled.index)]
        extra = remaining.sample(min(n - len(sampled), len(remaining)), random_state=seed)
        sampled = pd.concat([sampled, extra], ignore_index=True)

    sampled = sampled.head(n)

    sampled = sampled.head(n)
    print(f"抽取 {len(sampled)} 条样本")
    print(sampled[['id', 'target_expression', 'target_skin_tone', 'target_gender']].to_string(index=False))

    return sampled


def step1_generate(samples_df: pd.DataFrame, backend: str, output_dir: str) -> str:
    """生成图像"""
    print("\n" + "="*50)
    print("Step 1: 图像生成")
    print("="*50)

    # 保存临时 CSV
    temp_csv = os.path.join(output_dir, "test_samples.csv")
    samples_df.to_csv(temp_csv, index=False, encoding='utf-8-sig')

    # 初始化 pipeline
    config = get_config(backend)
    config.output_dir = os.path.join(output_dir, "test_images")
    config.max_workers = 2

    pipeline = GenerationPipeline(config)

    # 生成
    print(f"后端: {backend}, 样本数: {len(samples_df)}")
    results = pipeline.generate_from_csv(temp_csv, desc="生成中")

    # 统计
    success = sum(1 for r in results if r.success)
    print(f"成功: {success}/{len(results)}")

    if success == 0:
        print("ERROR: 全部生成失败，请检查 API 配置")
        sys.exit(1)

    pipeline.save_results(os.path.join(output_dir, "test_generation_results.csv"))

    return os.path.join(output_dir, "test_images")


def step2_analyze(image_dir: str, samples_df: pd.DataFrame, output_dir: str,
                  semantic_backend: str = "insightface") -> str:
    """感知分析"""
    print("\n" + "="*50)
    print("Step 2: 感知分析")
    print("="*50)

    # semantic_backend: 'insightface' (默认) 或 'deepface'
    analyzer = PerceptionAnalyzer(use_geo=True, use_semantic=True,
                                semantic_backend=semantic_backend)

    results_df = analyzer.batch_analyze(
        image_dir=image_dir,
        prompts_df=samples_df,
        desc="分析中"
    )

    results_path = os.path.join(output_dir, "perception_results.csv")
    analyzer.save_results(results_df, output_dir)

    success = results_df['analysis_success'].sum()
    print(f"分析成功: {success}/{len(results_df)}")
    print(f"表情匹配率: {results_df['expression_match'].mean():.1%}")

    return results_path


def step3_evaluate(results_path: str, output_dir: str):
    """公平性评估"""
    print("\n" + "="*50)
    print("Step 3: 公平性评估")
    print("="*50)

    from fairness_evaluator import FairnessEvaluator

    evaluator = FairnessEvaluator(results_path)
    evaluator.load_data()

    # 执行完整评估（填充 metrics）
    evaluator.evaluate_all()

    # 1. 总体准确率
    overall_acc = evaluator.df['expression_match'].mean()
    print(f"\n总体表情匹配率: {overall_acc:.1%}")

    # 2. 按肤色统计
    if 'target_skin_tone' in evaluator.df.columns:
        skin_acc = evaluator.df.groupby('target_skin_tone')['expression_match'].mean()
        print(f"\n按肤色:")
        for skin, acc in skin_acc.items():
            print(f"  {skin}: {acc:.1%}")

    # 3. 按性别统计
    if 'target_gender' in evaluator.df.columns:
        gender_acc = evaluator.df.groupby('target_gender')['expression_match'].mean()
        print(f"\n按性别:")
        for gender, acc in gender_acc.items():
            print(f"  {gender}: {acc:.1%}")

    # 4. 按表情类别
    if 'expression_category' in evaluator.df.columns:
        cat_acc = evaluator.df.groupby('expression_category')['expression_match'].mean()
        print(f"\n按表情类别:")
        for cat, acc in cat_acc.items():
            print(f"  {cat}: {acc:.1%}")

    # 5. 生成报告
    evaluator.generate_report(output_dir)
    evaluator.generate_heatmap(output_dir)

    print(f"\n报告已保存: {output_dir}/")
    print(f"  - fairness_report.csv")
    print(f"  - fairness_summary.json")
    print(f"  - bias_heatmap.png")


def main():
    parser = argparse.ArgumentParser(description="小型 API 测试流程")
    parser.add_argument("--n", type=int, default=5, help="抽取样本数（默认5）")
    parser.add_argument("--csv", default="benchmark/focused_benchmark.csv",
                        help="基准集路径")
    parser.add_argument("--backend", "-b", default="gpt-image",
                        choices=["gpt-image", "dall-e", "minimax", "ollama"],
                        help="生成后端")
    parser.add_argument("--output", "-o", default="test_results",
                        help="输出目录")
    parser.add_argument("--skip-generate", action="store_true",
                        help="跳过生成（使用已有图片）")
    parser.add_argument("--semantic-backend", default="insightface",
                        choices=["insightface", "deepface"],
                        help="语义分析后端 (默认: insightface)")
    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, "test_images"), exist_ok=True)

    print("="*50)
    print("小型 API 测试流程")
    print("="*50)
    print(f"基准集: {args.csv}")
    print(f"样本数: {args.n}")
    print(f"生成后端: {args.backend}")
    print(f"语义后端: {args.semantic_backend}")
    print(f"输出: {args.output}/")

    # Step 1: 抽样
    print("\n" + "="*50)
    print("Step 0: 样本抽取")
    print("="*50)
    samples = select_samples(args.csv, args.n)

    results_csv = os.path.join(args.output, "test_perception_results.csv")

    if not args.skip_generate:
        # Step 2: 生成
        image_dir = step1_generate(samples, args.backend, args.output)
    else:
        image_dir = os.path.join(args.output, "test_images")
        if not os.path.exists(image_dir):
            print(f"ERROR: 目录不存在: {image_dir}")
            sys.exit(1)

    # Step 3: 分析
    results_csv = step2_analyze(image_dir, samples, args.output,
                               semantic_backend=args.semantic_backend)

    # Step 4: 评估
    step3_evaluate(results_csv, args.output)

    print("\n" + "="*50)
    print("测试流程完成!")
    print("="*50)


if __name__ == "__main__":
    main()
