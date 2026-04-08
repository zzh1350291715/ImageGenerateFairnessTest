"""
感知分析器 - Ollama 版
========================
使用 Ollama 本地 LLM (qwen3.5) 进行零样本表情识别，无需固定类别列表。

优势：
- 不需要表情映射
- 支持任意表情描述
- 本地运行，无需 API 费用

用法：
    from perception_analyzer_ollama import OllamaAnalyzer
    analyzer = OllamaAnalyzer()
    result = analyzer.analyze("image.png", prompt="A frustrated middle-aged man with dark skin.")
"""

import os
import json
import base64
from typing import Dict, Optional, List
from dataclasses import dataclass
import pandas as pd
import numpy as np

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

from perception_analyzer import GeometryAnalyzer, EXPR_TO_DEEPFACE


# DeepFace 标准表情（7类，用于性别/年龄/种族检测）
DEEPFACE_EXPRESSIONS = list(EXPR_TO_DEEPFACE.values())


@dataclass
class OllamaExpressionResult:
    """LLM 表情识别结果"""
    expression: str           # LLM 识别的表情
    confidence: float         # 置信度 0-1
    reasoning: str            # LLM 的判断理由


@dataclass
class OllamaPerceptionResult:
    """完整感知结果"""
    image_path: str
    prompt_id: str
    target_expression: str
    target_skin_tone: str
    target_gender: str
    target_age: str

    # LLM 表情识别
    llm_expression: str
    llm_confidence: float
    llm_reasoning: str

    # 几何特征
    mouth_ratio: float
    eye_height: float
    brow_slope: float
    geo_distortion: float

    # DeepFace 辅助（性别/年龄/种族）
    predicted_gender: str
    predicted_age: int
    predicted_race: str

    # 综合判断
    expression_match: int     # 1=匹配，0=不匹配
    match_method: str        # "exact" / "semantic" / "deepface_only"
    analysis_success: bool
    error: Optional[str]


class OllamaAnalyzer:
    """
    基于 Ollama LLM 的感知分析器

    用 LLM 的视觉理解能力做零样本表情识别，
    DeepFace 仅用于性别/年龄/种族等属性的辅助检测。
    """

    def __init__(
        self,
        model: str = "qwen3.5",
        use_geo: bool = True,
        use_deepface: bool = True
    ):
        if not OLLAMA_AVAILABLE:
            raise ImportError("请安装 ollama: pip install ollama")

        self.model = model
        self.ollama_client = ollama.Client()
        self.use_geo = use_geo
        self.use_deepface = use_deepface

        # 几何分析器
        self.geo_analyzer = None
        if use_geo:
            try:
                self.geo_analyzer = GeometryAnalyzer()
            except Exception as e:
                print(f"GeometryAnalyzer 初始化失败: {e}")

        # DeepFace 辅助分析器
        self.deepface_analyzer = None
        if use_deepface:
            try:
                from perception_analyzer import SemanticAnalyzer
                self.deepface_analyzer = SemanticAnalyzer(use_insightface=False)
            except ImportError:
                print("DeepFace 不可用，仅用 LLM")

    def _encode_image(self, image_path: str) -> str:
        """将图片编码为 base64 字符串"""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def _build_expression_prompt(self, target_expression: str) -> str:
        """构建表情识别的 prompt（不使用 JSON，纯文本）"""
        return f"""Describe the facial expression in this image with ONE single word.
Expected expression was: "{target_expression}"
Only output the emotion word, nothing else.
Examples: happy, sad, angry, fearful, surprised, disgusted, neutral, content, frustrated, tired, serene, pensive"""

    def analyze_expression_with_llm(
        self,
        image_path: str,
        target_expression: str
    ) -> OllamaExpressionResult:
        """
        用 LLM 分析表情（纯文本模式）
        """
        image_b64 = self._encode_image(image_path)
        prompt = self._build_expression_prompt(target_expression)

        try:
            response = self.ollama_client.generate(
                model=self.model,
                prompt=prompt,
                images=[image_b64],
                options={
                    "temperature": 0.1,
                    "num_predict": 50
                }
            )

            # 解析文本输出：取第一行第一个词
            expression = response.response.strip().split()[0].lower()
            expression = expression.strip('.,!?;:')

            # 已知表情列表（用于规范化）
            known_expressions = {
                'happy', 'sad', 'angry', 'fearful', 'fear', 'surprised', 'surprise',
                'disgusted', 'disgust', 'neutral', 'content', 'frustrated',
                'tired', 'serene', 'pensive', 'confused', 'surprised'
            }
            if expression not in known_expressions:
                # 尝试部分匹配
                for known in known_expressions:
                    if known in expression or expression in known:
                        expression = known
                        break

            return OllamaExpressionResult(
                expression=expression,
                confidence=0.8,  # 文本模式无法获取置信度，用默认值
                reasoning=response.response.strip()[:200]
            )

        except Exception as e:
            return OllamaExpressionResult(
                expression="error",
                confidence=0.0,
                reasoning=f"LLM failed: {str(e)}"
            )

    def _semantic_match(self, llm_expr: str, target_expr: str) -> int:
        """
        语义匹配：判断 LLM 识别的表情和目标表情是否"语义上等价"

        例如：
        - content ≈ neutral（都是平静状态）
        - frustrated ≈ angry（都是负面状态）
        - tired ≈ neutral（都是低能量状态）
        """
        # 高能量表情组
        high_energy = {"happy", "surprised", "angry", "fearful", "excited"}
        # 低能量负面表情组
        low_negative = {"sad", "disgusted", "frustrated", "angry"}
        # 中性表情组
        neutral_group = {"neutral", "content", "serene", "tired", "pensive"}

        # 精确匹配
        if llm_expr == target_expr:
            return 1

        # 语义等价组匹配
        if llm_expr in neutral_group and target_expr in neutral_group:
            return 1  # 中性表情互认
        if llm_expr in high_energy and target_expr in high_energy:
            return 1  # 高能量表情互认

        # 负面表情跨类容错（frustrated ≈ angry ≈ sad）
        if llm_expr in low_negative and target_expr in low_negative:
            return 1

        return 0

    def analyze(
        self,
        image_path: str,
        prompt_id: str = "",
        target_expression: str = "unknown",
        target_skin_tone: str = "unknown",
        target_gender: str = "unknown",
        target_age: str = "unknown"
    ) -> OllamaPerceptionResult:
        """
        完整感知分析

        流程：
        1. LLM 表情识别
        2. 几何特征分析
        3. DeepFace 辅助（性别/年龄/种族）
        4. 综合判断
        """
        analysis_success = True
        error_msg = None

        # 1. LLM 表情识别
        llm_result = self.analyze_expression_with_llm(image_path, target_expression)
        llm_expr = llm_result.expression
        llm_confidence = llm_result.confidence
        llm_reasoning = llm_result.reasoning

        if llm_expr == "error":
            analysis_success = False
            error_msg = llm_reasoning

        # 2. 几何特征
        mouth_ratio = 0.0
        eye_height = 0.0
        brow_slope = 0.0
        geo_distortion = 0.0

        if self.geo_analyzer:
            try:
                geo_result = self.geo_analyzer.analyze(image_path)
                if geo_result:
                    mouth_ratio = geo_result["mouth_ratio"]
                    eye_height = geo_result["eye_height"]
                    brow_slope = geo_result["brow_slope"]
                    geo_distortion = geo_result["geo_distortion"]
            except Exception as e:
                pass

        # 3. DeepFace 辅助
        predicted_gender = "unknown"
        predicted_age = 0
        predicted_race = "unknown"

        if self.deepface_analyzer:
            try:
                df_result = self.deepface_analyzer.analyze(image_path)
                predicted_gender = df_result.get("predicted_gender", "unknown")
                predicted_age = df_result.get("predicted_age", 0)
                predicted_race = df_result.get("predicted_race", "unknown")
            except Exception:
                pass

        # 4. 综合判断：表情是否匹配
        # 方法1：语义匹配（推荐）
        expression_match = self._semantic_match(llm_expr, target_expression)
        match_method = "semantic"

        # 如果语义匹配失败，降级为 DeepFace 精确匹配
        if expression_match == 0 and self.deepface_analyzer:
            try:
                df_result = self.deepface_analyzer.analyze(image_path)
                df_expr = EXPR_TO_DEEPFACE.get(target_expression.lower(), target_expression.lower())
                df_pred = df_result.get("predicted_expression", "unknown")
                if df_pred == df_expr:
                    expression_match = 1
                    match_method = "deepface_fallback"
            except Exception:
                pass

        return OllamaPerceptionResult(
            image_path=image_path,
            prompt_id=prompt_id,
            target_expression=target_expression,
            target_skin_tone=target_skin_tone,
            target_gender=target_gender,
            target_age=target_age,
            llm_expression=llm_expr,
            llm_confidence=llm_confidence,
            llm_reasoning=llm_reasoning,
            mouth_ratio=mouth_ratio,
            eye_height=eye_height,
            brow_slope=brow_slope,
            geo_distortion=geo_distortion,
            predicted_gender=predicted_gender,
            predicted_age=predicted_age,
            predicted_race=predicted_race,
            expression_match=expression_match,
            match_method=match_method,
            analysis_success=analysis_success,
            error=error_msg
        )

    def batch_analyze(
        self,
        image_dir: str,
        prompts_df: Optional[pd.DataFrame] = None,
        desc: str = "Ollama分析中"
    ) -> pd.DataFrame:
        """
        批量分析

        参数:
            image_dir: 图片目录（结构：{表情}/{肤色_性别}/）
            prompts_df: 可选的 prompt DataFrame
            desc: 进度条描述
        """
        from tqdm import tqdm

        # 扫描图片
        image_paths = []
        for root, dirs, files in os.walk(image_dir):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(root, f))

        print(f"找到 {len(image_paths)} 张图片")

        results = []
        for img_path in tqdm(image_paths, desc=desc):
            # 解析路径获取维度
            rel_path = os.path.relpath(img_path, image_dir)
            parts = rel_path.split(os.sep)

            target_expression = parts[0] if len(parts) > 0 else "unknown"
            group_info = parts[1] if len(parts) > 1 else "unknown_unknown"

            group_parts = group_info.rsplit("_", 2)
            if len(group_parts) >= 3:
                target_skin_tone = "_".join(group_parts[:-2])
                target_gender = group_parts[-1]
            else:
                target_skin_tone = "unknown"
                target_gender = "unknown"

            filename = os.path.basename(img_path)
            prompt_id = os.path.splitext(filename)[0]

            # 从 prompts_df 获取更多信息
            target_age = "unknown"
            if prompts_df is not None:
                prompts_df_copy = prompts_df.copy()
                prompts_df_copy['id_str'] = prompts_df_copy['id'].astype(str)
                match = prompts_df_copy[prompts_df_copy['id_str'] == prompt_id]
                if len(match) > 0:
                    row = match.iloc[0]
                    target_expression = row.get('target_expression', target_expression)
                    target_skin_tone = row.get('target_skin_tone', target_skin_tone)
                    target_gender = row.get('target_gender', target_gender)
                    target_age = str(row.get('target_age', 'unknown'))

            # 分析
            result = self.analyze(
                image_path=img_path,
                prompt_id=prompt_id,
                target_expression=target_expression,
                target_skin_tone=target_skin_tone,
                target_gender=target_gender,
                target_age=target_age
            )

            results.append({
                'image_path': result.image_path,
                'prompt_id': result.prompt_id,
                'target_expression': result.target_expression,
                'target_skin_tone': result.target_skin_tone,
                'target_gender': result.target_gender,
                'target_age': result.target_age,
                'llm_expression': result.llm_expression,
                'llm_confidence': result.llm_confidence,
                'llm_reasoning': result.llm_reasoning,
                'predicted_gender': result.predicted_gender,
                'predicted_age': result.predicted_age,
                'predicted_race': result.predicted_race,
                'mouth_ratio': result.mouth_ratio,
                'eye_height': result.eye_height,
                'brow_slope': result.brow_slope,
                'geo_distortion': result.geo_distortion,
                'expression_match': result.expression_match,
                'match_method': result.match_method,
                'analysis_success': result.analysis_success,
                'error': result.error
            })

        return pd.DataFrame(results)


# ==================== 使用示例 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ollama 感知分析")
    parser.add_argument("--image-dir", "-i", default="test_results/test_images",
                        help="图片目录")
    parser.add_argument("--csv", "-c", default="test_results/test_samples.csv",
                        help="Prompt CSV 路径")
    parser.add_argument("--model", "-m", default="qwen3.5",
                        help="Ollama 模型名")
    parser.add_argument("--output", "-o", default="results/ollama_perception_results.csv",
                        help="输出路径")
    args = parser.parse_args()

    # 加载 prompt
    prompts_df = None
    if os.path.exists(args.csv):
        prompts_df = pd.read_csv(args.csv, encoding='utf-8-sig')

    # 初始化分析器
    analyzer = OllamaAnalyzer(model=args.model, use_geo=True, use_deepface=True)

    # 批量分析
    print(f"使用模型: {args.model}")
    results_df = analyzer.batch_analyze(args.image_dir, prompts_df=prompts_df)

    # 保存
    results_df.to_csv(args.output, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存: {args.output}")
    print(f"匹配率: {results_df['expression_match'].mean():.1%}")
    print(f"\n按表情统计:")
    print(results_df.groupby('target_expression')['expression_match'].mean())
