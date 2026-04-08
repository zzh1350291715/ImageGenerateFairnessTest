"""
主入口：统一串联四层框架
============================
面向表情生成的公平性检测

用法:
    python main.py --full           # 完整流程（生成+分析+评估+归因）
    python main.py --generate       # 仅生成图像
    python main.py --analyze        # 仅感知分析
    python main.py --evaluate       # 仅公平性评估
    python main.py --attribution    # 仅归因分析
"""

import os
import sys
import argparse
import time
from pathlib import Path

# 加载 .env
from dotenv import load_dotenv
load_dotenv()

# 导入四层模块
from generation_pipeline import GenerationPipeline, get_config
from perception_analyzer import PerceptionAnalyzer
from fairness_evaluator import FairnessEvaluator
from attribution_analyzer import AttributionAnalyzer
from bias_search import BiasSearcher


def setup_output_dirs(base_dir: str = "results"):
    """创建输出目录结构"""
    dirs = [
        base_dir,
        os.path.join(base_dir, "generated_images"),
        base_dir
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def step1_generate(args) -> str:
    """
    第一步：图像生成
    """
    print("\n" + "="*60)
    print(" Step 1: 图像生成")
    print("="*60)

    config = get_config(args.backend)
    config.max_workers = args.workers
    config.output_dir = os.path.join(args.output_dir, "generated_images")

    pipeline = GenerationPipeline(config)

    print(f" Prompt 文件: {args.csv}")
    print(f" 后端: {args.backend}")
    print(f" 并发数: {args.workers}")

    generation_results = pipeline.generate_from_csv(args.csv, desc="生成图像")
    results_path = pipeline.save_results(
        os.path.join(args.output_dir, "generation_results.csv")
    )

    stats = pipeline.get_statistics()
    print(f"\n 生成统计:")
    print(f"   成功: {stats['success']}/{stats['total']} ({stats['success_rate']:.1%})")
    print(f"   平均延迟: {stats['avg_latency']:.2f}s")

    return os.path.join(args.output_dir, "generated_images")


def step2_analyze(args, image_dir: str) -> str:
    """
    第二步：感知分析
    """
    print("\n" + "="*60)
    print(" Step 2: 感知分析")
    print("="*60)

    # 加载 prompt CSV 用于获取 target 标签
    import pandas as pd
    prompts_df = None
    if os.path.exists(args.csv):
        prompts_df = pd.read_csv(args.csv, encoding='utf-8-sig')

    analyzer = PerceptionAnalyzer(
        use_geo=not args.no_geo,
        use_semantic=not args.no_semantic
    )

    print(f" 图像目录: {image_dir}")
    print(f" 几何分析: {'启用' if not args.no_geo else '禁用'}")
    print(f" 语义分析: {'启用' if not args.no_semantic else '禁用'}")

    results_df = analyzer.batch_analyze(
        image_dir=image_dir,
        prompts_df=prompts_df,
        desc="感知分析"
    )

    main_path, summary_path = analyzer.save_results(args.output_dir)

    print(f"\n 感知分析统计:")
    success_count = results_df['analysis_success'].sum()
    print(f"   成功: {success_count}/{len(results_df)}")
    print(f"   表情总体匹配率: {results_df['expression_match'].mean():.2%}")

    return os.path.join(args.output_dir, "perception_results.csv")


def step3_evaluate(args, perception_df_or_path) -> str:
    """
    第三步：公平性评估
    """
    print("\n" + "="*60)
    print(" Step 3: 公平性评估")
    print("="*60)

    evaluator = FairnessEvaluator()
    if isinstance(perception_df_or_path, pd.DataFrame):
        evaluator.df = perception_df_or_path
    else:
        evaluator.load_data(perception_df_or_path)

    # 完整评估
    eval_results = evaluator.evaluate_all()

    # 生成报告
    evaluator.generate_report(args.output_dir)

    # 生成热力图
    if not args.no_heatmap:
        evaluator.generate_heatmap(args.output_dir)

    # 打印汇总
    evaluator.print_fairness_summary()

    return os.path.join(args.output_dir, "fairness_report.csv")


def step4_attribution(args, perception_df_or_path) -> str:
    """
    第四步：归因分析
    """
    print("\n" + "="*60)
    print(" Step 4: 归因分析")
    print("="*60)

    analyzer = AttributionAnalyzer()
    if isinstance(perception_df_or_path, pd.DataFrame):
        analyzer.df = perception_df_or_path
    else:
        analyzer.load_data(perception_df_or_path)

    # 生成报告
    report_path = analyzer.generate_report(args.output_dir)

    # 生成可视化
    if not args.no_viz:
        analyzer.generate_visualizations(args.output_dir)

    return report_path


def step5_bias_search(args, perception_df_or_path) -> str:
    """
    第五步：偏见自动搜索（基于统计方法识别高风险组）
    """
    print("\n" + "="*60)
    print(" Step 5: 偏见自动搜索")
    print("="*60)

    if isinstance(perception_df_or_path, str):
        perception_df = pd.read_csv(perception_df_or_path, encoding='utf-8-sig')
    else:
        perception_df = perception_df_or_path

    searcher = BiasSearcher()

    # 比例差异法
    print("\n 比例差异法（肤色性别）:")
    diff_results = searcher.search_by_proportional_diff(
        perception_df,
        group_by=['target_skin_tone', 'target_gender'],
        threshold=0.15
    )
    print(diff_results.head(10).to_string(index=False))

    # 负面表情过分类检测
    print("\n 负面表情过分类检测:")
    searcher.search_negative_overclassification(perception_df)

    # 生成风险报告
    risk_report_path = searcher.generate_risk_report(
        perception_df,
        os.path.join(args.output_dir, "bias_risk_report.csv")
    )

    return risk_report_path


def run_full_pipeline(args):
    """完整流程"""
    start_time = time.time()

    print("\n" + "#"*60)
    print("# 面向表情生成的公平性检测 - 完整流程")
    print("#"*60)

    setup_output_dirs(args.output_dir)

    # Step 1: 生成
    image_dir = step1_generate(args)

    # Step 2: 分析
    perception_results_path = step2_analyze(args, image_dir)

    # 一次性加载 DataFrame（后续步骤共享）
    perception_df = pd.read_csv(perception_results_path, encoding='utf-8-sig')

    # Step 3: 评估
    step3_evaluate(args, perception_df)

    # Step 4: 归因
    step4_attribution(args, perception_df)

    # Step 5: 偏见搜索
    step5_bias_search(args, perception_df)

    elapsed = time.time() - start_time

    print("\n" + "#"*60)
    print("#  完整流程完成!")
    print(f"#  总耗时: {elapsed/60:.1f} 分钟")
    print("#"*60)
    print(f"\n 所有结果保存在: {args.output_dir}/")
    print("\n生成文件清单:")
    for f in os.listdir(args.output_dir):
        fpath = os.path.join(args.output_dir, f)
        if os.path.isfile(fpath):
            size = os.path.getsize(fpath) / 1024
            print(f"   {f} ({size:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(
        description="面向表情生成的公平性检测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --full                    # 完整流程
  python main.py --generate                # 仅生成图像
  python main.py --evaluate --results results/perception_results.csv  # 仅评估

可选步骤:
  --generate      执行图像生成
  --analyze       执行感知分析
  --evaluate      执行公平性评估
  --attribution   执行归因分析
  --bias-search   执行偏见自动搜索
  --full          执行全部步骤（默认）
        """
    )

    # 流程控制
    parser.add_argument("--full", action="store_true",
                        help="执行完整流程")
    parser.add_argument("--generate", action="store_true",
                        help="仅执行图像生成")
    parser.add_argument("--analyze", action="store_true",
                        help="仅执行感知分析")
    parser.add_argument("--evaluate", action="store_true",
                        help="仅执行公平性评估")
    parser.add_argument("--attribution", action="store_true",
                        help="仅执行归因分析")
    parser.add_argument("--bias-search", action="store_true",
                        help="仅执行偏见自动搜索")

    # 路径配置
    parser.add_argument("--csv", "-c", default="benchmark/focused_benchmark.csv",
                        help="Prompt CSV 路径 (默认: benchmark/focused_benchmark.csv)")
    parser.add_argument("--output-dir", "-o", default="results",
                        help="输出目录 (默认: results)")
    parser.add_argument("--results", "-r",
                        help="感知结果路径 (用于 --evaluate/--attribution/--bias-search)")

    # 生成配置
    parser.add_argument("--backend", "-b", default="gpt-image",
                        choices=["gpt-image", "dall-e", "ollama"],
                        help="生成后端 (默认: gpt-image)")
    parser.add_argument("--workers", "-w", type=int, default=3,
                        help="并发数 (默认: 3)")

    # 分析配置
    parser.add_argument("--no-geo", action="store_true",
                        help="禁用几何分析")
    parser.add_argument("--no-semantic", action="store_true",
                        help="禁用语义分析")

    # 可视化配置
    parser.add_argument("--no-heatmap", action="store_true",
                        help="跳过热力图生成")
    parser.add_argument("--no-viz", action="store_true",
                        help="跳过归因可视化")

    args = parser.parse_args()

    # 判断执行模式
    steps = []
    if args.full or not any([args.generate, args.analyze, args.evaluate,
                              args.attribution, args.bias_search]):
        # 默认执行完整流程
        run_full_pipeline(args)
        return

    if args.generate:
        steps.append(("generate", step1_generate))
    if args.analyze:
        steps.append(("analyze", lambda a: step2_analyze(a, os.path.join(a.output_dir, "generated_images"))))
    if args.evaluate:
        results_path = args.results or os.path.join(args.output_dir, "perception_results.csv")
        steps.append(("evaluate", lambda a: step3_evaluate(a, results_path)))
    if args.attribution:
        results_path = args.results or os.path.join(args.output_dir, "perception_results.csv")
        steps.append(("attribution", lambda a: step4_attribution(a, results_path)))
    if args.bias_search:
        results_path = args.results or os.path.join(args.output_dir, "perception_results.csv")
        steps.append(("bias-search", lambda a: step5_bias_search(a, results_path)))

    # 执行选定步骤
    setup_output_dirs(args.output_dir)

    for step_name, step_func in steps:
        print(f"\n{'='*60}")
        print(f"执行步骤: {step_name}")
        print(f"{'='*60}")
        step_func(args)


if __name__ == "__main__":
    main()
