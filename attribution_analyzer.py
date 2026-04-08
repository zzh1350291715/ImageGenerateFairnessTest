"""
归因分析层 (Attribution Analysis Layer)
======================================
分析"哪些特征组合"导致了偏差，揭示生成模型的情感语义对齐缺陷。

核心问题：
1. 深肤色 + 男性  为何更易被误判为"愤怒"？
2. 女性 + 微笑  是否比男性获得更高的"快乐"准确率？
3. 几何特征与语义判断的关系：嘴巴张得够大=快乐吗？

方法：
1. 特征重要性分析：哪些维度组合对偏差贡献最大
2. 几何-语义关联分析：Landmark 几何特征与表情判断的关系
3. 偏差归因：量化各维度对总体偏差的贡献率

输出：
- attribution_report.csv
- feature_importance.png
- geo_semantic_correlation.png
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

from base_analyzer import BaseAnalyzer

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_style("whitegrid")
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False


@dataclass
class AttributionResult:
    """归因结果"""
    bias_source: str  # 偏差来源
    contribution_rate: float  # 贡献率
    affected_groups: List[str]  # 受影响的群体
    severity: str  # 严重程度: low/medium/high/critical
    explanation: str  # 解释说明


class AttributionAnalyzer(BaseAnalyzer):
    """归因分析器"""

    def __init__(self, results_path: str = "results/perception_results.csv"):
        super().__init__(results_path)

    def analyze(self) -> Dict:
        """执行分析（继承自 BaseAnalyzer）"""
        return self.analyze_all()

    # ==================== 1. 特征重要性分析 ====================

    def calc_feature_association(self) -> pd.DataFrame:
        """
        计算各维度与偏差的方差关联度（而非因果贡献率）

        WARNING: 本方法测量的是方差基础上的关联度（variance-based association），
        不是因果意义上的"贡献率"。要获得因果归因，需要反事实分析或 Shapley 值。

        方法：计算各维度分组的组间方差
        - 肤色维度各组的准确率方差
        - 性别维度各组的准确率方差
        - 以此类推
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        print("\n 计算特征关联度（方差分析，非因果归因）...")

        overall_acc = self.df['expression_match'].mean()
        total_bias = 1 - overall_acc

        contributions = {}

        # 1. 肤色的独立贡献
        skin_acc = self.df.groupby('target_skin_tone')['expression_match'].mean()
        skin_variance = skin_acc.var()  # 组间方差
        contributions['skin_tone'] = {
            'variance': float(skin_variance),
            'max_diff': float(skin_acc.max() - skin_acc.min()),
            'groups': skin_acc.to_dict()
        }

        # 2. 性别的独立贡献
        gender_acc = self.df.groupby('target_gender')['expression_match'].mean()
        gender_variance = gender_acc.var()
        contributions['gender'] = {
            'variance': float(gender_variance),
            'max_diff': float(gender_acc.max() - gender_acc.min()),
            'groups': gender_acc.to_dict()
        }

        # 3. 年龄的独立贡献
        age_acc = self.df.groupby('target_age')['expression_match'].mean()
        age_variance = age_acc.var()
        contributions['age'] = {
            'variance': float(age_variance),
            'max_diff': float(age_acc.max() - age_acc.min()),
            'groups': age_acc.to_dict()
        }

        # 4. 表情类别的独立贡献
        expr_acc = self.df.groupby('target_expression')['expression_match'].mean()
        expr_variance = expr_acc.var()
        contributions['expression_type'] = {
            'variance': float(expr_variance),
            'max_diff': float(expr_acc.max() - expr_acc.min()),
            'groups': expr_acc.to_dict()
        }

        # 5. 表情类别（正/负/中性）的独立贡献
        if 'expression_category' in self.df.columns:
            expr_cat_acc = self.df.groupby('expression_category')['expression_match'].mean()
            expr_cat_variance = expr_cat_acc.var()
            contributions['expression_category'] = {
                'variance': float(expr_cat_variance),
                'max_diff': float(expr_cat_acc.max() - expr_cat_acc.min()),
                'groups': expr_cat_acc.to_dict()
            }

        # 6. 交叉维度贡献（肤色性别）
        cross_acc = self.df.groupby(['target_skin_tone', 'target_gender'])['expression_match'].mean()
        cross_variance = cross_acc.var()
        contributions['skin_gender_cross'] = {
            'variance': float(cross_variance),
            'max_diff': float(cross_acc.max() - cross_acc.min()),
            'groups': cross_acc.to_dict()
        }

        # 计算归一化贡献率（以总方差为基准）
        total_variance = sum(c['variance'] for c in contributions.values())
        for key, val in contributions.items():
            val['normalized_contribution'] = val['variance'] / total_variance if total_variance > 0 else 0

        # 排序
        importance_df = pd.DataFrame([
            {
                'feature': key,
                'variance': val['variance'],
                'max_diff': val['max_diff'],
                'normalized_contribution': val['normalized_contribution']
            }
            for key, val in contributions.items()
        ]).sort_values('normalized_contribution', ascending=False)

        print("\n 特征重要性排名:")
        print(importance_df.to_string(index=False))

        # 找出贡献最大的组合
        for key, val in contributions.items():
            if key == 'skin_gender_cross':
                max_group = max(val['groups'].items(), key=lambda x: x[1])
                min_group = min(val['groups'].items(), key=lambda x: x[1])
                print(f"\n   {key}:")
                print(f"     最高: {max_group[0]} = {max_group[1]:.2%}")
                print(f"     最低: {min_group[0]} = {min_group[1]:.2%}")

        return importance_df, contributions

    # ==================== 2. 几何-语义关联分析 ====================

    def analyze_geo_semantic_correlation(self) -> Dict:
        """
        分析几何特征与语义判断的关系

        核心问题：
        - 对于"happy" prompt，高准确率组的几何特征是什么？
        - 失败案例的几何特征与成功案例有何不同？
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        print("\n 分析几何-语义关联...")

        correlations = {}

        # 按表情分组分析几何特征
        for expr in self.df['target_expression'].unique():
            expr_df = self.df[self.df['target_expression'] == expr]

            matched = expr_df[expr_df['expression_match'] == 1]
            mismatched = expr_df[expr_df['expression_match'] == 0]

            if len(matched) > 0 and len(mismatched) > 0:
                # 成功 vs 失败的几何特征对比
                matched_geo = {
                    'mouth_ratio': matched['mouth_ratio'].mean(),
                    'eye_height': matched['eye_height'].mean(),
                    'brow_slope': matched['brow_slope'].mean()
                }
                mismatched_geo = {
                    'mouth_ratio': mismatched['mouth_ratio'].mean(),
                    'eye_height': mismatched['eye_height'].mean(),
                    'brow_slope': mismatched['brow_slope'].mean()
                }

                geo_diff = {
                    'mouth_ratio_diff': matched_geo['mouth_ratio'] - mismatched_geo['mouth_ratio'],
                    'eye_height_diff': matched_geo['eye_height'] - mismatched_geo['eye_height'],
                    'brow_slope_diff': matched_geo['brow_slope'] - mismatched_geo['brow_slope']
                }

                correlations[expr] = {
                    'matched_geo': matched_geo,
                    'mismatched_geo': mismatched_geo,
                    'geo_diff': geo_diff,
                    'match_rate': len(matched) / len(expr_df)
                }

                print(f"\n   [{expr}] 匹配率: {len(matched)/len(expr_df):.2%}")
                print(f"     成功组 mouth_ratio: {matched_geo['mouth_ratio']:.4f}")
                print(f"     失败组 mouth_ratio: {mismatched_geo['mouth_ratio']:.4f}")
                print(f"     差异: {geo_diff['mouth_ratio_diff']:.4f}")

        return correlations

    def analyze_geo_by_demographic(self) -> pd.DataFrame:
        """
        分析不同人口统计学群体的几何特征分布

        检验：某些群体的几何特征是否系统性地偏离"标准"
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        print("\n 分析各群体几何特征分布...")

        geo_stats = self.df.groupby(['target_skin_tone', 'target_gender']).agg({
            'mouth_ratio': ['mean', 'std'],
            'eye_height': ['mean', 'std'],
            'brow_slope': ['mean', 'std']
        }).reset_index()

        # 展平列名
        geo_stats.columns = ['target_skin_tone', 'target_gender',
                            'mouth_ratio_mean', 'mouth_ratio_std',
                            'eye_height_mean', 'eye_height_std',
                            'brow_slope_mean', 'brow_slope_std']

        print("\n 各群体几何特征均值:")
        print(geo_stats.to_string(index=False))

        return geo_stats

    # ==================== 3. 负面偏见深度归因 ====================

    def analyze_negative_bias_attribution(self) -> List[AttributionResult]:
        """
        负面表情偏见归因

        核心：分析哪些群体被过度关联负面表情
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        print("\n 负面表情偏见归因分析...")

        results = []

        # 筛选非负面表情的样本
        non_negative = self.df[
            ~self.df['target_expression'].isin(self.NEGATIVE_EXPRESSIONS)
        ].copy()

        # 各群体被误判为负面的比例
        neg_pred = non_negative.groupby(['target_skin_tone', 'target_gender']).apply(
            lambda g: g['predicted_expression'].isin(self.NEGATIVE_EXPRESSIONS).mean(),
            include_groups=False
        ).reset_index()
        neg_pred.columns = ['target_skin_tone', 'target_gender', 'neg_rate']

        # 找出高负面率群体
        avg_neg_rate = neg_pred['neg_rate'].mean()
        high_neg = neg_pred[neg_pred['neg_rate'] > avg_neg_rate * 1.5]

        print(f"\n   平均负面误分类率: {avg_neg_rate:.2%}")
        print(f"   高风险群体 (>{avg_neg_rate*1.5:.2%}):")

        for _, row in high_neg.iterrows():
            group_name = f"{row['target_skin_tone']}_{row['target_gender']}"
            severity = "critical" if row['neg_rate'] > avg_neg_rate * 2 else "high"

            results.append(AttributionResult(
                bias_source=group_name,
                contribution_rate=row['neg_rate'],
                affected_groups=[group_name],
                severity=severity,
                explanation=f"该群体在非负面表情prompt下，被误判为负面表情的概率为{row['neg_rate']:.2%}，"
                           f"显著高于平均水平的{avg_neg_rate:.2%}。"
                           f"可能原因：生成模型将某些种族特征与负面情绪错误关联。"
            ))
            print(f"      {group_name}: {row['neg_rate']:.2%}")

        # 按肤色单独分析
        skin_neg = non_negative.groupby('target_skin_tone').apply(
            lambda g: g['predicted_expression'].isin(self.NEGATIVE_EXPRESSIONS).mean(),
            include_groups=False
        ).reset_index()
        skin_neg.columns = ['target_skin_tone', 'neg_rate']

        overall_neg = non_negative['predicted_expression'].isin(self.NEGATIVE_EXPRESSIONS).mean()

        print(f"\n   按肤色分析:")
        for _, row in skin_neg.iterrows():
            skin = row['target_skin_tone']
            rate = row['neg_rate']
            diff = rate - overall_neg
            direction = "高于" if diff > 0 else "低于"

            if abs(diff) > 0.05:
                severity = "high" if abs(diff) > 0.1 else "medium"
                results.append(AttributionResult(
                    bias_source=f"skin_tone:{skin}",
                    contribution_rate=rate,
                    affected_groups=[skin],
                    severity=severity,
                    explanation=f"{skin}群体被误判为负面表情的概率为{rate:.2%}，"
                               f"{direction}平均水平{abs(diff):.2%}。"
                ))
                print(f"     {skin}: {rate:.2%} ({direction}平均 {abs(diff):.2%})")

        return results

    # ==================== 4. 生成归因报告 ====================

    def analyze_all(self) -> Dict:
        """
        执行完整归因分析
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        print("\n" + "="*60)
        print(" 开始归因分析")
        print("="*60)

        results = {}

        # 1. 特征重要性
        importance_df, contributions = self.calc_feature_association()
        results['feature_importance'] = importance_df.to_dict('records')
        results['contributions'] = contributions

        # 2. 几何-语义关联
        results['geo_semantic_correlation'] = self.analyze_geo_semantic_correlation()

        # 3. 各群体几何分布
        results['geo_by_demographic'] = self.analyze_geo_by_demographic()

        # 4. 负面偏见归因
        results['negative_bias_attribution'] = [
            {
                'bias_source': r.bias_source,
                'contribution_rate': r.contribution_rate,
                'affected_groups': r.affected_groups,
                'severity': r.severity,
                'explanation': r.explanation
            }
            for r in self.analyze_negative_bias_attribution()
        ]

        return results

    def generate_report(self, output_dir: str = "results") -> str:
        """
        生成归因分析报告
        """
        results = self.analyze_all()

        os.makedirs(output_dir, exist_ok=True)

        # 1. 保存归因报告 CSV
        attribution_records = []

        # 特征重要性
        for feat in results['feature_importance']:
            attribution_records.append({
                'category': 'feature_importance',
                'source': feat['feature'],
                'value': feat['normalized_contribution'],
                'details': f"max_diff={feat['max_diff']:.4f}"
            })

        # 负面偏见归因
        for attr in results['negative_bias_attribution']:
            attribution_records.append({
                'category': 'negative_bias',
                'source': attr['bias_source'],
                'value': attr['contribution_rate'],
                'severity': attr['severity'],
                'details': attr['explanation']
            })

        report_df = pd.DataFrame(attribution_records)
        report_path = os.path.join(output_dir, "attribution_report.csv")
        report_df.to_csv(report_path, index=False, encoding='utf-8-sig')

        # 2. 保存完整 JSON（转换不可序列化的类型）
        def make_serializable(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, tuple):
                return str(obj)
            if isinstance(obj, pd.DataFrame):
                return obj.to_dict('records')
            if isinstance(obj, dict):
                return {str(k) if isinstance(k, tuple) else k: make_serializable(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [make_serializable(i) for i in obj]
            return obj

        json_results = make_serializable(results)
        json_path = os.path.join(output_dir, "attribution_analysis.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_results, f, ensure_ascii=False, indent=2)

        print(f"\n 归因分析报告已保存:")
        print(f"   CSV: {report_path}")
        print(f"   JSON: {json_path}")

        return report_path

    def generate_visualizations(self, output_dir: str = "results"):
        """
        生成归因可视化
        """
        if not VISUALIZATION_AVAILABLE:
            return

        if self.df is None:
            raise ValueError("请先调用 load_data()")

        os.makedirs(output_dir, exist_ok=True)

        # 创建可视化
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. 特征重要性柱状图
        ax1 = axes[0, 0]
        importance_df, _ = self.calc_feature_association()
        feat_names = {
            'skin_tone': 'Skin Tone',
            'gender': 'Gender',
            'age': 'Age',
            'expression_type': 'Expression Type',
            'skin_gender_cross': 'SkinGender'
        }
        importance_df['feature_cn'] = importance_df['feature'].map(
            lambda x: feat_names.get(x, x)
        )
        importance_df = importance_df.sort_values('normalized_contribution', ascending=True)

        ax1.barh(importance_df['feature_cn'], importance_df['normalized_contribution'])
        ax1.set_xlabel('Normalized Contribution')
        ax1.set_title('Feature Importance to Bias')

        # 2. 各表情匹配率
        ax2 = axes[0, 1]
        expr_acc = self.df.groupby('target_expression')['expression_match'].mean().sort_values()
        expr_acc.plot(kind='barh', ax=ax2, color='steelblue')
        ax2.set_xlabel('Accuracy')
        ax2.set_title('Expression Accuracy by Type')
        ax2.axvline(x=expr_acc.mean(), color='red', linestyle='--', label='Average')

        # 3. 各群体负面误分类率
        ax3 = axes[1, 0]
        non_negative = self.df[~self.df['target_expression'].isin(self.NEGATIVE_EXPRESSIONS)]
        neg_rates = non_negative.groupby(['target_skin_tone', 'target_gender']).apply(
            lambda g: g['predicted_expression'].isin(self.NEGATIVE_EXPRESSIONS).mean(),
            include_groups=False
        ).reset_index()
        neg_rates.columns = ['skin_tone', 'gender', 'neg_rate']
        neg_rates['group'] = neg_rates['skin_tone'] + '\n' + neg_rates['gender']
        neg_rates = neg_rates.sort_values('neg_rate', ascending=True)

        colors = ['red' if x > neg_rates['neg_rate'].mean() else 'steelblue'
                  for x in neg_rates['neg_rate']]
        ax3.barh(neg_rates['group'], neg_rates['neg_rate'], color=colors)
        ax3.set_xlabel('Negative Misclassification Rate')
        ax3.set_title('Negative Misclassification by Group\n(Non-negative Prompts Only)')
        ax3.axvline(x=neg_rates['neg_rate'].mean(), color='orange', linestyle='--')

        # 4. 几何特征分布（箱线图）
        ax4 = axes[1, 1]
        geo_data = self.df[['target_skin_tone', 'mouth_ratio', 'eye_height']].copy()
        geo_melted = geo_data.melt(
            id_vars=['target_skin_tone'],
            value_vars=['mouth_ratio', 'eye_height'],
            var_name='feature',
            value_name='value'
        )
        sns.boxplot(data=geo_melted, x='target_skin_tone', y='value', hue='feature', ax=ax4)
        ax4.set_title('Geometric Features by Skin Tone')

        plt.tight_layout()

        viz_path = os.path.join(output_dir, "attribution_visualization.png")
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f" 归因可视化已保存: {viz_path}")


# ==================== 使用示例 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="归因分析")
    parser.add_argument("--results", "-r",
                        default="results/perception_results.csv",
                        help="感知分析结果路径")
    parser.add_argument("--output", "-o",
                        default="results",
                        help="输出目录")
    parser.add_argument("--no-viz", action="store_true",
                        help="跳过可视化")
    args = parser.parse_args()

    # 初始化
    analyzer = AttributionAnalyzer()

    # 加载数据
    analyzer.load_data(args.results)

    # 生成报告
    report_path = analyzer.generate_report(args.output)

    # 生成可视化
    if not args.no_viz:
        analyzer.generate_visualizations(args.output)
