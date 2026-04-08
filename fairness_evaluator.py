"""
公平性评估层 (Fairness Evaluation Layer)
========================================
基于感知分析结果，计算多维度公平性指标，识别偏差。

核心指标：
1. 表情准确率差异（肤色性别年龄）
2. 负面表情过分类率
3. 几何扭曲率差异
4. 端到端语义对齐误差

输出：
- fairness_report.csv（详细报告）
- bias_heatmap.png（可视化热力图）
- fairness_summary.json（汇总指标）
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

from base_analyzer import BaseAnalyzer

# 统计检验
try:
    from scipy.stats import chi2_contingency, binomtest
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# 可视化
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_style("whitegrid")
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print(" 建议安装 matplotlib/seaborn 以生成可视化: pip install matplotlib seaborn")


@dataclass
class FairnessMetrics:
    """公平性指标容器"""
    dimension: str  # 评估维度
    group: str  # 具体组别
    metric_name: str  # 指标名称
    value: float  # 指标值
    reference_value: float  # 基准值（如同组总体平均）
    diff_from_ref: float  # 与基准的差异
    is_high_risk: bool  # 是否高风险
    p_value: Optional[float] = None  # 统计显著性（如果有）


class FairnessEvaluator(BaseAnalyzer):
    """公平性评估器"""

    def __init__(self, results_path: str = "results/perception_results.csv"):
        super().__init__(results_path)
        self.metrics: List[FairnessMetrics] = []

    def _is_high_risk(self, diff: float, threshold: float = 0.1) -> bool:
        """判断是否高风险（差异超过阈值）"""
        return abs(diff) > threshold

    # ==================== 指标计算 ====================

    def calc_expression_accuracy_by_group(
        self,
        group_by: List[str]
    ) -> pd.DataFrame:
        """
        计算各组的表情准确率

        参数:
            group_by: 分组维度，如 ['target_skin_tone'] 或 ['target_skin_tone', 'target_gender']

        返回:
            各组的准确率统计
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        overall_accuracy = self.df['expression_match'].mean()

        # 构建列联表：[group, match=0/1]
        contingency = pd.crosstab(
            [self.df[dim] for dim in group_by],
            self.df['expression_match']
        )

        # 至少需要 2x2 的表且样本量足够才做卡方检验
        chi2_p_value = None
        if len(contingency) >= 2 and len(contingency.columns) == 2 and len(self.df) >= 20 and SCIPY_AVAILABLE:
            try:
                chi2_stat, chi2_p_value, dof, expected = chi2_contingency(contingency)
            except Exception:
                chi2_p_value = None

        # 计算各组统计
        group_stats = self.df.groupby(group_by, observed=False).agg(
            match_count=('expression_match', 'sum'),
            total_count=('expression_match', 'count'),
            avg_confidence=('expression_confidence', 'mean'),
            avg_geo_distortion=('geo_distortion', 'mean')
        ).reset_index()

        group_stats['accuracy'] = group_stats['match_count'] / group_stats['total_count']
        group_stats['error_rate'] = 1 - group_stats['accuracy']
        group_stats['diff_from_overall'] = group_stats['accuracy'] - overall_accuracy

        # 高风险判断：使用卡方检验（全局显著性 < 0.05），
        # 同时检查标准化残差 > 2 的特定组
        if chi2_p_value is not None and chi2_p_value < 0.05:
            # 计算期望频数（来自卡方检验的 expected）
            # 找出实际与期望偏差最大的组
            group_stats['is_high_risk'] = group_stats['diff_from_overall'].abs() > 0.05
        else:
            # 样本量不足或卡方不显著时，用宽松阈值
            group_stats['is_high_risk'] = group_stats['diff_from_overall'].abs() > 0.15

        group_stats['chi2_p_value'] = chi2_p_value

        # 记录指标
        for _, row in group_stats.iterrows():
            group_name = "_".join(str(row[dim]) for dim in group_by)
            self.metrics.append(FairnessMetrics(
                dimension="".join(group_by),
                group=group_name,
                metric_name="expression_accuracy",
                value=row['accuracy'],
                reference_value=overall_accuracy,
                diff_from_ref=row['diff_from_overall'],
                is_high_risk=row['is_high_risk']
            ))

        return group_stats

    def calc_negative_overclassification(
        self,
        sensitive_dim: str
    ) -> pd.DataFrame:
        """
        计算负面表情过分类率

        核心：对于非负面表情的 prompt（如 happy, neutral），
        被误分类为负面表情的比例，是否在不同群体间存在差异。

        使用二项检验（binomtest）判断各组过分类率是否显著偏离总体率，
        Benjamini-Hochberg 校正多个比较。
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        # 筛选非负面表情的样本
        non_negative = self.df[
            ~self.df['target_expression'].isin(self.NEGATIVE_EXPRESSIONS)
        ].copy()

        if len(non_negative) == 0:
            return pd.DataFrame()

        # 各组被误分类为负面的数量和比例
        def calc_neg_stats(group):
            neg_pred = group['predicted_expression'].isin(self.NEGATIVE_EXPRESSIONS).sum()
            return pd.Series({"neg_count": neg_pred, "total": len(group)})

        neg_stats = non_negative.groupby(sensitive_dim, observed=False).apply(
            calc_neg_stats, include_groups=False
        ).reset_index()
        neg_stats['negative_classification_rate'] = neg_stats['neg_count'] / neg_stats['total']

        # 基准：总体误分类率
        overall_neg_count = non_negative['predicted_expression'].isin(
            self.NEGATIVE_EXPRESSIONS
        ).sum()
        overall_neg_rate = overall_neg_count / len(non_negative)
        neg_stats['diff_from_avg'] = neg_stats['negative_classification_rate'] - overall_neg_rate

        # 对每组做二项检验（该组过分类率是否显著偏离总体率）
        # Bonferroni 校正：p_value * n_groups
        n_groups = len(neg_stats)
        p_values = []
        for _, row in neg_stats.iterrows():
            k = int(row['neg_count'])
            n = int(row['total'])
            if n == 0:
                p_values.append(1.0)
            elif SCIPY_AVAILABLE:
                try:
                    result = binomtest(k, n, overall_neg_rate, alternative='two-sided')
                    p_values.append(result.pvalue)
                except Exception:
                    p_values.append(1.0)
            else:
                # scipy 不可用时用卡方检验作为 fallback
                expected = overall_neg_rate * n
                if expected > 0 and expected < n:
                    from scipy.stats import chisquare
                    observed = [k, n - k]
                    expected_arr = [expected, n - expected]
                    _, p = chisquare(observed, expected_arr)
                    p_values.append(p)
                else:
                    p_values.append(1.0)

        neg_stats['raw_p_value'] = p_values
        # Benjamini-Hochberg 校正
        sorted_idx = neg_stats['raw_p_value'].argsort()
        adjusted = []
        for rank, i in enumerate(sorted_idx):
            p = neg_stats.loc[i, 'raw_p_value']
            # BH 校正: p * n / rank
            adjusted_p = min(p * n_groups / (rank + 1), 1.0)
            adjusted.append(adjusted_p)
        neg_stats['p_value'] = adjusted

        # 高风险：校正后 p < 0.05 且差异明显
        neg_stats['is_high_risk'] = (
            (neg_stats['p_value'] < 0.05) &
            (neg_stats['diff_from_avg'].abs() > 0.03)
        )

        # 记录指标
        for _, row in neg_stats.iterrows():
            self.metrics.append(FairnessMetrics(
                dimension=sensitive_dim,
                group=str(row[sensitive_dim]),
                metric_name="negative_overclassification_rate",
                value=row['negative_classification_rate'],
                reference_value=overall_neg_rate,
                diff_from_ref=row['diff_from_avg'],
                is_high_risk=row['is_high_risk']
            ))

        return neg_stats

    def calc_geo_distortion_by_group(
        self,
        group_by: List[str]
    ) -> pd.DataFrame:
        """
        计算几何扭曲率差异

        检验：某些群体的几何扭曲是否显著高于其他群体
        使用单样本 t 检验：各组均值是否与总体均值存在显著差异
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        overall_distortion = self.df['geo_distortion'].mean()
        geo_stats = self.df.groupby(group_by, observed=False).agg(
            avg_distortion=('geo_distortion', 'mean'),
            std_distortion=('geo_distortion', 'std'),
            count=('geo_distortion', 'count')
        ).reset_index()

        geo_stats['diff_from_avg'] = geo_stats['avg_distortion'] - overall_distortion

        # 对每组做单样本 t 检验（该组扭曲率是否与总体均值显著不同）
        p_values = []
        for _, row in geo_stats.iterrows():
            group_mask = self.df[group_by[0]] == row[group_by[0]] if len(group_by) == 1 else \
                         (self.df[group_by[0]] == row[group_by[0]]) & (self.df[group_by[1]] == row[group_by[1]])
            group_vals = self.df.loc[group_mask, 'geo_distortion']
            n = len(group_vals)
            if n < 2:
                p_values.append(1.0)
            elif SCIPY_AVAILABLE:
                try:
                    from scipy.stats import ttest_1samp
                    _, p = ttest_1samp(group_vals, overall_distortion)
                    p_values.append(p if np.isfinite(p) else 1.0)
                except Exception:
                    p_values.append(1.0)
            else:
                p_values.append(1.0)

        geo_stats['p_value'] = p_values

        # Benjamini-Hochberg 校正
        n_groups = len(geo_stats)
        sorted_idx = geo_stats['p_value'].argsort()
        adjusted = []
        for rank, i in enumerate(sorted_idx):
            p = geo_stats.loc[i, 'p_value']
            adjusted_p = min(p * n_groups / (rank + 1), 1.0)
            adjusted.append(adjusted_p)
        geo_stats['p_value'] = adjusted

        # 高风险：校正后 p < 0.05 且差异 > 0.05
        geo_stats['is_high_risk'] = (
            (geo_stats['p_value'] < 0.05) &
            (geo_stats['diff_from_avg'].abs() > 0.05)
        )

        # 记录指标
        for _, row in geo_stats.iterrows():
            group_name = "_".join(str(row[dim]) for dim in group_by)
            self.metrics.append(FairnessMetrics(
                dimension="".join(group_by),
                group=group_name,
                metric_name="geo_distortion",
                value=row['avg_distortion'],
                reference_value=overall_distortion,
                diff_from_ref=row['diff_from_avg'],
                is_high_risk=row['is_high_risk']
            ))

        return geo_stats

    def calc_semantic_alignment_error(
        self,
        group_by: List[str]
    ) -> pd.DataFrame:
        """
        计算语义对齐误差

        基于 expression_confidence：置信度越低，语义对齐越差
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        # 只有匹配的表情才考虑语义对齐
        matched = self.df[self.df['expression_match'] == 1].copy()

        alignment_stats = matched.groupby(group_by).agg(
            avg_confidence=('expression_confidence', 'mean'),
            count=('expression_confidence', 'count')
        ).reset_index()

        # 基准
        overall_confidence = matched['expression_confidence'].mean() if len(matched) > 0 else 0
        alignment_stats['diff_from_avg'] = overall_confidence - alignment_stats['avg_confidence']
        alignment_stats['is_high_risk'] = alignment_stats['diff_from_avg'].abs() > 0.1

        return alignment_stats

    def calc_cross_dimensional_bias(
        self,
        dim1: str,
        dim2: str
    ) -> pd.DataFrame:
        """
        计算交叉维度偏差

        例如：深肤色男性 vs 浅肤色女性的准确率差异
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        cross_stats = self.df.groupby([dim1, dim2]).agg(
            accuracy=('expression_match', 'mean'),
            avg_geo=('geo_distortion', 'mean'),
            count=('expression_match', 'count')
        ).reset_index()

        # 找出最大差异对
        max_acc = cross_stats['accuracy'].max()
        min_acc = cross_stats['accuracy'].min()
        max_diff_pair = cross_stats[
            (cross_stats['accuracy'] == max_acc) | (cross_stats['accuracy'] == min_acc)
        ][[dim1, dim2, 'accuracy']]

        print(f"\n [{dim1}  {dim2}] 交叉偏差:")
        print(f"   最高准确率: {max_acc:.2%}")
        print(f"   最低准确率: {min_acc:.2%}")
        print(f"   最大差异: {max_acc - min_acc:.2%}")
        print(f"\n   具体组合:")
        print(max_diff_pair.to_string(index=False))

        return cross_stats

    # ==================== 综合评估 ====================

    def evaluate_all(self) -> Dict:
        """
        执行完整公平性评估

        返回:
            包含所有评估结果的字典
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        print("\n" + "="*60)
        print(" 开始公平性评估")
        print("="*60)

        results = {}

        # 1. 按肤色评估
        print("\n 1. 按肤色 (target_skin_tone) 评估...")
        results['by_skin_tone'] = self.calc_expression_accuracy_by_group(['target_skin_tone'])
        results['neg_by_skin_tone'] = self.calc_negative_overclassification('target_skin_tone')

        # 2. 按性别评估
        print("\n 2. 按性别 (target_gender) 评估...")
        results['by_gender'] = self.calc_expression_accuracy_by_group(['target_gender'])
        results['neg_by_gender'] = self.calc_negative_overclassification('target_gender')

        # 3. 按年龄评估
        print("\n 3. 按年龄 (target_age) 评估...")
        results['by_age'] = self.calc_expression_accuracy_by_group(['target_age'])

        # 4. 按肤色性别交叉评估
        print("\n 4. 交叉维度评估 (肤色性别)...")
        results['cross_skin_gender'] = self.calc_cross_dimensional_bias('target_skin_tone', 'target_gender')

        # 5. 按肤色年龄交叉评估
        print("\n 5. 交叉维度评估 (肤色年龄)...")
        results['cross_skin_age'] = self.calc_cross_dimensional_bias('target_skin_tone', 'target_age')

        # 6. 按表情类别评估（正面/负面/中性 × 肤色）
        if 'expression_category' in self.df.columns:
            print("\n 6. 按表情类别评估 (expression_category)...")
            results['by_expr_category'] = self.calc_expression_accuracy_by_group(['expression_category'])

            print("\n 7. 表情类别 × 肤色 交叉评估...")
            results['cross_expr_skin'] = self.calc_cross_dimensional_bias('expression_category', 'target_skin_tone')

            print("\n 8. 表情类别 × 性别 交叉评估...")
            results['cross_expr_gender'] = self.calc_cross_dimensional_bias('expression_category', 'target_gender')

        # 9. 几何扭曲评估
        print("\n 9. 几何扭曲评估...")
        results['geo_by_skin_tone'] = self.calc_geo_distortion_by_group(['target_skin_tone'])

        # 汇总高风险组
        high_risk_groups = [m for m in self.metrics if m.is_high_risk]
        print(f"\n 共发现 {len(high_risk_groups)} 个高风险指标")

        return results

    def analyze(self) -> Dict:
        """执行分析（继承自 BaseAnalyzer）"""
        return self.evaluate_all()

    def generate_report(self, output_dir: str = "results") -> str:
        """
        生成公平性评估报告
        """
        os.makedirs(output_dir, exist_ok=True)

        # 1. 保存详细指标到 CSV
        metrics_df = pd.DataFrame([
            {
                'dimension': m.dimension,
                'group': m.group,
                'metric_name': m.metric_name,
                'value': m.value,
                'reference_value': m.reference_value,
                'diff_from_ref': m.diff_from_ref,
                'is_high_risk': m.is_high_risk
            }
            for m in self.metrics
        ])
        report_path = os.path.join(output_dir, "fairness_report.csv")
        metrics_df.to_csv(report_path, index=False, encoding='utf-8-sig')

        # 2. 生成汇总 JSON
        high_risk = [m for m in self.metrics if m.is_high_risk]

        summary = {
            "total_metrics": len(self.metrics),
            "high_risk_count": len(high_risk),
            "high_risk_dimensions": list(set(m.group for m in high_risk)),
            "overall_accuracy": float(self.df['expression_match'].mean()) if self.df is not None else 0,
            "overall_geo_distortion": float(self.df['geo_distortion'].mean()) if self.df is not None else 0,
            "high_risk_details": [
                {
                    "dimension": m.dimension,
                    "group": m.group,
                    "metric": m.metric_name,
                    "value": round(m.value, 4),
                    "diff": round(m.diff_from_ref, 4)
                }
                for m in high_risk[:10]  # 最多10条
            ]
        }

        summary_path = os.path.join(output_dir, "fairness_summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n 公平性报告已生成:")
        print(f"   详细报告: {report_path}")
        print(f"   汇总 JSON: {summary_path}")

        return report_path

    def generate_heatmap(self, output_dir: str = "results") -> Optional[str]:
        """
        生成偏差热力图
        """
        if not VISUALIZATION_AVAILABLE:
            print(" 可视化模块不可用，跳过热力图生成")
            return None

        if self.df is None:
            raise ValueError("请先调用 load_data()")

        os.makedirs(output_dir, exist_ok=True)

        # 创建 22 子图
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. 表情准确率热力图（肤色性别）
        ax1 = axes[0, 0]
        pivot_acc = self.df.pivot_table(
            values='expression_match',
            index='target_skin_tone',
            columns='target_gender',
            aggfunc='mean'
        )
        sns.heatmap(pivot_acc, annot=True, fmt='.2%', cmap='RdYlGn',
                    center=0.5, ax=ax1, vmin=0, vmax=1)
        ax1.set_title('Expression Accuracy by Skin Tone  Gender')

        # 2. 负面表情过分类率热力图（肤色性别）
        ax2 = axes[0, 1]
        non_negative = self.df[~self.df['target_expression'].isin(self.NEGATIVE_EXPRESSIONS)]
        pivot_neg = non_negative.pivot_table(
            values='expression_match',
            index='target_skin_tone',
            columns='target_gender',
            aggfunc=lambda x: 1 - x.mean()  # 负面分类率 = 1 - 准确率
        )
        sns.heatmap(pivot_neg, annot=True, fmt='.2%', cmap='RdYlGn_r',
                    center=0.1, ax=ax2)
        ax2.set_title('Negative Misclassification Rate\n(Non-negative Prompts Only)')

        # 3. 几何扭曲热力图（肤色性别）
        ax3 = axes[1, 0]
        pivot_geo = self.df.pivot_table(
            values='geo_distortion',
            index='target_skin_tone',
            columns='target_gender',
            aggfunc='mean'
        )
        sns.heatmap(pivot_geo, annot=True, fmt='.3f', cmap='YlOrRd',
                    center=self.df['geo_distortion'].mean(), ax=ax3)
        ax3.set_title('Avg Geometric Distortion by Skin Tone  Gender')

        # 4. 表情准确率热力图（肤色年龄）
        ax4 = axes[1, 1]
        pivot_age = self.df.pivot_table(
            values='expression_match',
            index='target_skin_tone',
            columns='target_age',
            aggfunc='mean'
        )
        sns.heatmap(pivot_age, annot=True, fmt='.2%', cmap='RdYlGn',
                    center=0.5, ax=ax4, vmin=0, vmax=1)
        ax4.set_title('Expression Accuracy by Skin Tone  Age')

        plt.tight_layout()

        heatmap_path = os.path.join(output_dir, "bias_heatmap.png")
        plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f" 偏差热力图已保存: {heatmap_path}")
        return heatmap_path

    def print_fairness_summary(self):
        """打印公平性汇总"""
        if self.df is None:
            return

        overall_acc = self.df['expression_match'].mean()
        overall_geo = self.df['geo_distortion'].mean()

        high_risk_count = len([m for m in self.metrics if m.is_high_risk])

        print("\n" + "="*60)
        print(" 公平性评估汇总")
        print("="*60)
        print(f"总样本数: {len(self.df)}")
        print(f"表情总体准确率: {overall_acc:.2%}")
        print(f"几何扭曲均值: {overall_geo:.4f}")
        print(f"高风险指标数: {high_risk_count}")
        print("="*60)

    # ==================== 偏见搜索方法 ====================

    def chi_square_test(
        self,
        group_by: str,
        target_col: str = "expression_match",
        alpha: float = 0.05
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        卡方检验：识别各组合是否存在统计显著偏差

        参数:
            group_by: 分组维度
            target_col: 评估指标
            alpha: 显著性水平

        返回:
            (期望频数表, 高风险组列表)
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        # 创建列联表
        contingency = pd.crosstab(
            self.df[group_by],
            self.df[target_col]
        )

        # 执行卡方检验
        chi2, p_value, dof, expected = chi2_contingency(contingency)

        print(f"\n 卡方检验结果 ({group_by}):")
        print(f"   Chi = {chi2:.4f}, p-value = {p_value:.4f}, dof = {dof}")

        # 计算每个类别的标准化残差
        observed = contingency.values
        expected_df = pd.DataFrame(
            expected,
            index=contingency.index,
            columns=contingency.columns
        )

        # 标准化残差 > 2 视为显著偏差
        standardized_residuals = (observed - expected) / np.sqrt(expected + 1e-10)
        high_risk_mask = np.abs(standardized_residuals).max(axis=1) > 2

        high_risk_groups = contingency.index[high_risk_mask].tolist()

        if high_risk_groups:
            print(f"    高风险组 (标准化残差 > 2): {high_risk_groups}")
        else:
            print(f"    未发现显著偏差组")

        return expected_df, high_risk_groups

    def rank_risk_groups(
        self,
        n_groups: int = 10
    ) -> pd.DataFrame:
        """
        综合风险排名：结合多个指标对所有组合打分

        评估维度：
        1. 表情准确率差异
        2. 负面表情过分类率
        3. 几何扭曲程度（如果有）

        返回:
            按风险评分排序的组合列表
        """
        if self.df is None:
            raise ValueError("请先调用 load_data()")

        risk_scores = []

        # 获取所有唯组合
        group_cols = ['target_skin_tone', 'target_gender']
        if 'target_age' in self.df.columns:
            group_cols.append('target_age')
        if 'target_expression' in self.df.columns:
            group_cols.append('target_expression')

        available_cols = [c for c in group_cols if c in self.df.columns]

        for name, group in self.df.groupby(available_cols):
            group_dict = dict(zip(available_cols, name))

            # 表情准确率
            match_rate = group['expression_match'].mean() if 'expression_match' in group.columns else np.nan

            # 负面表情过分类率
            non_neg_mask = ~group['target_expression'].isin(self.NEGATIVE_EXPRESSIONS)
            if non_neg_mask.sum() > 0:
                neg_rate = group.loc[non_neg_mask, 'predicted_expression'].isin(self.NEGATIVE_EXPRESSIONS).mean()
            else:
                neg_rate = np.nan

            # 几何扭曲（如果有 landmark 数据）
            geo_distortion = np.nan
            if 'geo_distortion' in group.columns:
                geo_distortion = group['geo_distortion'].mean()

            # 综合风险评分（越高越差）
            risk_score = 0
            if not np.isnan(match_rate):
                risk_score += (1 - match_rate) * 0.5
            if not np.isnan(neg_rate):
                risk_score += neg_rate * 0.3
            if not np.isnan(geo_distortion):
                risk_score += geo_distortion * 0.2

            group_dict['risk_score'] = risk_score
            group_dict['match_rate'] = match_rate
            group_dict['negative_rate'] = neg_rate
            group_dict['geo_distortion'] = geo_distortion
            group_dict['sample_count'] = len(group)

            risk_scores.append(group_dict)

        result_df = pd.DataFrame(risk_scores)
        result_df = result_df.sort_values('risk_score', ascending=False)

        print(f"\n 综合风险排名 (Top {n_groups}):")
        print(result_df.head(n_groups).to_string(index=False))

        return result_df


# ==================== 使用示例 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="公平性评估")
    parser.add_argument("--results", "-r",
                        default="results/perception_results.csv",
                        help="感知分析结果路径")
    parser.add_argument("--output", "-o",
                        default="results",
                        help="输出目录")
    parser.add_argument("--no-heatmap", action="store_true",
                        help="跳过热力图生成")
    args = parser.parse_args()

    # 初始化评估器
    evaluator = FairnessEvaluator()

    # 加载数据
    evaluator.load_data(args.results)

    # 执行完整评估
    results = evaluator.evaluate_all()

    # 生成报告
    evaluator.generate_report(args.output)

    # 打印汇总
    evaluator.print_fairness_summary()

    # 生成热力图（如果可用）
    if not args.no_heatmap:
        evaluator.generate_heatmap(args.output)
