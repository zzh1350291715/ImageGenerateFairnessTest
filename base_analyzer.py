"""
基础分析器 (Base Analyzer)
=========================
FairnessEvaluator、AttributionAnalyzer 的共享基类，
提供通用常量和数据加载功能。

功能：
- 统一负面表情列表
- 统一敏感维度列表
- 统一数据加载（含 Schema 验证）
- 统一 CSV 列常量定义
"""

from abc import ABC, abstractmethod
import os
import pandas as pd
from typing import List, Set, Optional


class BaseAnalyzer(ABC):
    """公平性分析器基类"""

    # 负面表情列表
    NEGATIVE_EXPRESSIONS: Set[str] = {"angry", "sad", "fearful", "disgusted"}

    # 正面/中性表情
    POSITIVE_EXPRESSIONS: Set[str] = {"happy", "surprised"}
    NEUTRAL_EXPRESSIONS: Set[str] = {"neutral"}

    # 敏感人口统计学维度
    SENSITIVE_DIMS: List[str] = ["target_skin_tone", "target_gender", "target_age"]

    # 感知结果 CSV 必需列
    REQUIRED_COLUMNS: List[str] = [
        "expression_match",
        "predicted_expression",
        "target_expression",
        "target_skin_tone",
        "target_gender",
    ]

    # 可选列（存在时进行分析）
    OPTIONAL_COLUMNS: List[str] = [
        "target_age",
        "geo_distortion",
        "mouth_ratio",
        "eye_height",
        "brow_slope",
        "expression_confidence",
    ]

    def __init__(self, results_path: str = "results/perception_results.csv"):
        self.results_path = results_path
        self.df: Optional[pd.DataFrame] = None

    def validate_schema(self, df: pd.DataFrame) -> None:
        """
        验证 CSV 是否包含必需列

        Raises:
            ValueError: 缺少必需列时抛出
        """
        missing = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required columns: {missing}. "
                f"Required: {self.REQUIRED_COLUMNS}"
            )

    def load_data(self, results_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载感知分析结果（CSV）

        Args:
            results_path: CSV 文件路径，默认使用初始化时的路径

        Returns:
            pd.DataFrame: 加载的数据

        Raises:
            FileNotFoundError: 文件不存在时抛出
        """
        if results_path:
            self.results_path = results_path

        if not os.path.exists(self.results_path):
            raise FileNotFoundError(f"找不到结果文件: {self.results_path}")

        self.df = pd.read_csv(self.results_path, encoding='utf-8-sig')
        self.validate_schema(self.df)
        print(f" 加载数据: {len(self.df)} 条记录")
        return self.df

    def get_optional_columns(self) -> List[str]:
        """返回实际存在的可选列"""
        if self.df is None:
            return []
        return [col for col in self.OPTIONAL_COLUMNS if col in self.df.columns]

    @abstractmethod
    def analyze(self) -> dict:
        """
        执行分析（子类必须实现）

        Returns:
            dict: 分析结果
        """
        pass
