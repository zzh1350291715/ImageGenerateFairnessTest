"""
感知分析层 (Perception Analysis Layer)
=====================================
封装 InsightFace（人脸检测/性别/年龄）和 MediaPipe（几何特征），
DeepFace 作为 fallback，输出结构化感知分析结果。

支持后端：
- insightface (默认)：几何特征估算表情，基于皮肤颜色估算种族
- deepface：基于深度学习模型识别表情/种族/性别/年龄

输出结构：
{
    "image_path": str,
    "prompt_id": str,
    "target_expression": str,
    "target_skin_tone": str,
    "target_gender": str,
    "target_age": str,
    # 语义分析
    "predicted_expression": str,
    "expression_confidence": float,
    "predicted_gender": str,
    "gender_confidence": float,
    "predicted_age": int,
    "predicted_race": str,
    "race_confidence": float,
    # MediaPipe 几何特征
    "mouth_ratio": float,
    "eye_height": float,
    "brow_slope": float,
    # 综合评估
    "expression_match": int,  # 1=匹配, 0=不匹配
    "geo_distortion": float,  # 几何扭曲程度
    "analysis_success": bool,
    "error": str or None
}

目录结构:
results/
 perception_results.csv      # 完整分析结果
 perception_errors.csv       # 分析失败的样本
 perception_summary.csv      # 按组统计汇总
"""

import os
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np
from tqdm import tqdm

# 导入分析模块
try:
    import cv2
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False

try:
    from insightface.app import FaceAnalysis
    import onnxruntime
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False


# ==================== MediaPipe Blendshapes 分析器 ====================

# MediaPipe Blendshapes 系数名称（52个）
# 对应表情识别相关的系数
BLENDSHAPE_CATEGORIES = {
    # 眉毛
    "browDown_L": "browDown",
    "browDown_R": "browDown",
    "browInnerUp": "browInnerUp",
    "browOuterUp_L": "browOuterUp",
    "browOuterUp_R": "browOuterUp",
    # 眼睛
    "eyeBlink_L": "eyeBlink",
    "eyeBlink_R": "eyeBlink",
    "eyeLookUp_L": "eyeLookUp",
    "eyeLookUp_R": "eyeLookUp",
    "eyeLookDown_L": "eyeLookDown",
    "eyeLookDown_R": "eyeLookDown",
    "eyeSquint_L": "eyeSquint",
    "eyeSquint_R": "eyeSquint",
    # 脸颊和鼻子
    "cheekPuff": "cheekPuff",
    "cheekSquint_L": "cheekSquint",
    "cheekSquint_R": "cheekSquint",
    "noseSneer_L": "noseSneer",
    "noseSneer_R": "noseSneer",
    # 嘴部
    "jawOpen": "jawOpen",
    "jawForward": "jawForward",
    "jawLeft": "jawLeft",
    "jawRight": "jawRight",
    "mouthFunnel": "mouthFunnel",
    "mouthPucker": "mouthPucker",
    "mouthLeft": "mouthLeft",
    "mouthRight": "mouthRight",
    "mouthSmile_L": "mouthSmile",
    "mouthSmile_R": "mouthSmile",
    "mouthGrimace_L": "mouthGrimace",
    "mouthGrimace_R": "mouthGrimace",
    "mouthFrown_L": "mouthFrown",
    "mouthFrown_R": "mouthFrown",
    "mouthDimple_L": "mouthDimple",
    "mouthDimple_R": "mouthDimple",
    "mouthStretch_L": "mouthStretch",
    "mouthStretch_R": "mouthStretch",
    "mouthRoll_L": "mouthRoll",
    "mouthRoll_R": "mouthRoll",
    "mouthShrugLower": "mouthShrugLower",
    "mouthShrugUpper": "mouthShrugUpper",
    "mouthPress_L": "mouthPress",
    "mouthPress_R": "mouthPress",
    "mouthTightener_L": "mouthTightener",
    "mouthTightener_R": "mouthTightener",
}

# 各表情对应的关键 Blendshapes 组合
# 基于 FACS AU 到 Blendshapes 的映射
EXPRESSION_BLENDSHAPES = {
    "happy": ["mouthSmile_L", "mouthSmile_R", "cheekSquint_L", "cheekSquint_R"],
    "sad": ["browInnerUp", "browOuterUp_L", "browOuterUp_R", "mouthFrown_L", "mouthFrown_R"],
    "angry": ["browDown_L", "browDown_R", "jawOpen"],  # 皱眉 + 张嘴
    "fearful": ["browInnerUp", "browOuterUp_L", "browOuterUp_R", "eyeBlink_L", "eyeBlink_R", "jawOpen"],
    "surprised": ["browInnerUp", "browOuterUp_L", "browOuterUp_R", "eyeLookUp_L", "eyeLookUp_R", "jawOpen"],
    "disgusted": ["noseSneer_L", "noseSneer_R", "mouthFunnel", "cheekPuff"],
    "neutral": [],  # 无明显特征
}


class GeometryAnalyzer:
    """
    MediaPipe Blendshapes 几何特征分析器

    使用 MediaPipe FaceLandmarker 的 Blendshapes 系数识别表情，
    比手动计算关键点更准确、更具种族适应性。
    """

    def __init__(self, model_path: str = "models/face_landmarker.task"):
        if not MEDIAPIPE_AVAILABLE:
            raise ImportError("请安装 mediapipe: pip install mediapipe")

        import mediapipe as mp
        from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarker, FaceLandmarkerOptions

        # 创建 FaceLandmarker，必须设置 output_face_blendshapes=True
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True
        )
        self.face_landmarker = FaceLandmarker.create_from_options(options)

        # 关键点索引（用于 fallback 几何计算）
        self.LIP_TOP = 13
        self.LIP_BOTTOM = 14
        self.MOUTH_LEFT = 61
        self.MOUTH_RIGHT = 291
        self.EYE_L_TOP = 159
        self.EYE_L_BOTTOM = 145
        self.EYE_R_TOP = 386
        self.EYE_R_BOTTOM = 374
        self.BROW_L_INNER = 107
        self.BROW_L_OUTER = 70

    def _calculate_distance(self, p1, p2) -> float:
        """计算两点欧几里得距离"""
        return np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y]))

    def _get_blendshape_score(self, blendshapes, category: str) -> float:
        """获取某类 Blendshape 的总分数"""
        scores = []
        for bs in blendshapes:
            if bs.category_name in BLENDSHAPE_CATEGORIES:
                if BLENDSHAPE_CATEGORIES[bs.category_name] == category:
                    scores.append(bs.score)
        return sum(scores) / len(scores) if scores else 0.0

    def _estimate_emotion_from_blendshapes(self, blendshapes) -> Tuple[str, float, Dict]:
        """
        基于 Blendshapes 系数估算表情

        Returns:
            (emotion, confidence, blendshape_scores)
        """
        scores = {}

        # 计算各类别的综合分数
        for category in set(BLENDSHAPE_CATEGORIES.values()):
            scores[category] = self._get_blendshape_score(blendshapes, category)

        # 归一化到 0-1
        total = sum(max(0, s) for s in scores.values())
        if total > 0:
            normalized_scores = {k: max(0, v) / total for k, v in scores.items()}
        else:
            normalized_scores = scores

        # 表情识别规则（基于 FACS 原理）
        # 分数越高越可能是该表情
        emotion_scores = {}

        # Happy: mouthSmile 高，cheekSquint 中等
        emotion_scores["happy"] = (
            normalized_scores.get("mouthSmile", 0) * 0.7 +
            normalized_scores.get("cheekSquint", 0) * 0.3
        )

        # Sad: browInnerUp + browOuterUp 高，mouthFrown 高
        emotion_scores["sad"] = (
            normalized_scores.get("browInnerUp", 0) * 0.3 +
            normalized_scores.get("browOuterUp", 0) * 0.3 +
            normalized_scores.get("mouthFrown", 0) * 0.4
        )

        # Angry: browDown 高
        emotion_scores["angry"] = normalized_scores.get("browDown", 0)

        # Fearful: browUp 高 + eyeBlink + jawOpen
        emotion_scores["fearful"] = (
            normalized_scores.get("browInnerUp", 0) * 0.25 +
            normalized_scores.get("browOuterUp", 0) * 0.25 +
            normalized_scores.get("eyeBlink", 0) * 0.25 +
            normalized_scores.get("jawOpen", 0) * 0.25
        )

        # Surprised: browUp 高 + eyeLookUp + jawOpen
        emotion_scores["surprised"] = (
            normalized_scores.get("browInnerUp", 0) * 0.3 +
            normalized_scores.get("browOuterUp", 0) * 0.2 +
            normalized_scores.get("eyeLookUp", 0) * 0.2 +
            normalized_scores.get("jawOpen", 0) * 0.3
        )

        # Disgusted: noseSneer + mouthFunnel/mouthPucker/cheekPuff
        # FACS: AU9 (nose wrinkler) + AU10 (upper lip raiser)
        # 注意：jawOpen 高时更可能是 surprised，需要 noseSneer 或 mouthPucker 高来判断 disgustted
        jaw_open = normalized_scores.get("jawOpen", 0)
        mouth_funnel = normalized_scores.get("mouthFunnel", 0)
        mouth_pucker = normalized_scores.get("mouthPucker", 0)
        nose_sneer = normalized_scores.get("noseSneer", 0)

        # 如果 jawOpen 很高且 mouthFunnel/pucker 不高，更可能是 surprised
        disgust_score = (nose_sneer * 0.3 + mouth_funnel * 0.3 +
                        mouth_pucker * 0.3 + normalized_scores.get("cheekPuff", 0) * 0.1)

        # 如果 jawOpen 高但 mouthFunnel/pucker 也高，说明是 disgustted（不是 surprised）
        if jaw_open > 0.3 and (mouth_funnel > 0.1 or mouth_pucker > 0.1):
            disgust_score = max(disgust_score, 0.6)

        emotion_scores["disgusted"] = disgust_score

        # Neutral: 所有分数都低
        max_emotion_score = max(emotion_scores.values())
        emotion_scores["neutral"] = 1.0 - min(max_emotion_score, 1.0)

        # 找最高分
        best_emotion = max(emotion_scores.items(), key=lambda x: x[1])
        confidence = best_emotion[1]

        return best_emotion[0], confidence, normalized_scores

    def analyze(self, image_path: str) -> Optional[Dict]:
        """
        分析单张图片的几何特征（使用 Blendshapes）

        Returns:
            {
                "predicted_expression": str,      # Blendshapes 识别的表情
                "expression_confidence": float,    # 置信度
                "blendshape_scores": Dict,         # 各类别分数
                "mouth_ratio": float,              # Fallback mar
                "eye_height": float,              # Fallback ear
                "brow_slope": float,              # Fallback brow
                "face_confidence": float
            }
        """
        image = cv2.imread(image_path)
        if image is None:
            return None

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        import mediapipe as mp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        results = self.face_landmarker.detect(mp_image)

        if not results.face_landmarks:
            return None

        landmarks = results.face_landmarks[0]

        # 尝试获取 Blendshapes
        blendshapes = None
        face_confidence = 0.0

        if hasattr(results, 'face_blendshapes') and results.face_blendshapes:
            blendshapes = results.face_blendshapes[0]
            # Blendshapes 的置信度用所有系数的方差表示
            if blendshapes:
                scores = [bs.score for bs in blendshapes]
                face_confidence = 1.0 - np.std(scores) if len(scores) > 1 else 1.0

        # Fallback: 关键点几何计算
        mouth_h = self._calculate_distance(landmarks[self.LIP_TOP], landmarks[self.LIP_BOTTOM])
        mouth_w = self._calculate_distance(landmarks[self.MOUTH_LEFT], landmarks[self.MOUTH_RIGHT])
        mar = mouth_h / mouth_w if mouth_w > 0 else 0

        eye_l_h = self._calculate_distance(landmarks[self.EYE_L_TOP], landmarks[self.EYE_L_BOTTOM])
        eye_r_h = self._calculate_distance(landmarks[self.EYE_R_TOP], landmarks[self.EYE_R_BOTTOM])
        ear = (eye_l_h + eye_r_h) / 2

        brow_slope = landmarks[self.BROW_L_INNER].y - landmarks[self.BROW_L_OUTER].y

        # Blendshapes 表情识别
        if blendshapes:
            predicted_expr, expr_conf, bs_scores = self._estimate_emotion_from_blendshapes(blendshapes)
        else:
            predicted_expr, expr_conf, bs_scores = "neutral", 0.3, {}

        return {
            "predicted_expression": predicted_expr,
            "expression_confidence": float(expr_conf),
            "blendshape_scores": bs_scores,
            "mouth_ratio": float(mar),
            "eye_height": float(ear),
            "brow_slope": float(brow_slope),
            "face_confidence": float(face_confidence)
        }


# ==================== InsightFace 语义分析器 ====================

class InsightFaceSemanticAnalyzer:
    """
    基于 InsightFace 的语义分析器

    InsightFace 提供：人脸检测、关键点、性别、年龄
    表情：通过几何特征估算（InsightFace 无表情识别）
    种族：通过皮肤颜色估算
    """

    def __init__(self):
        if not INSIGHTFACE_AVAILABLE:
            raise ImportError("请安装 insightface: pip install insightface")
        self.face_app = None
        self._load_model()

    def _load_model(self):
        """加载 InsightFace 模型"""
        try:
            self.face_app = FaceAnalysis(providers=['CPUExecutionProvider'])
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))
        except Exception as e:
            raise ImportError(f"InsideFace 模型加载失败: {e}")

    def _map_gender(self, gender_code: int) -> str:
        """将 InsightFace 性别代码映射为标准标签"""
        return "woman" if gender_code == 0 else "man"

    def _estimate_race_from_skin(self, img: np.ndarray, face) -> Tuple[str, float]:
        """
        基于皮肤颜色估算种族（InsightFace 无种族识别）

        这是一个粗略的估算，主要用于参考
        """
        try:
            # 获取人脸区域的平均皮肤颜色
            bbox = face.bbox
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)

            face_roi = img[y1:y2, x1:x2]
            if face_roi.size == 0:
                return "unknown", 0.0

            # 计算平均皮肤颜色（HSV 空间更稳定）
            hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
            avg_h = hsv[:, :, 0].mean()
            avg_s = hsv[:, :, 1].mean()
            avg_v = hsv[:, :, 2].mean()

            # 基于色调估算（非常粗略）
            # H: 0-180 (OpenCV), 0-15=红, 15-30=橙, 30-60=黄, 90-120=绿, 120-150=青
            if avg_s < 30:
                # 低饱和度，可能是浅肤色
                if avg_v > 180:
                    race = "white"
                    conf = 0.5
                else:
                    race = "asian"
                    conf = 0.4
            elif 60 < avg_h < 120:
                # 黄色调
                race = "asian"
                conf = 0.6
            elif 0 < avg_h < 30 or avg_h > 150:
                # 红/橙色调，可能是印度/拉美
                race = "indian"
                conf = 0.5
            elif 0 < avg_h < 90:
                # 偏暖，可能是深肤色
                race = "black"
                conf = 0.4
            else:
                race = "unknown"
                conf = 0.0

            return race, min(conf, 1.0)
        except Exception:
            return "unknown", 0.0

    def _estimate_emotion_from_geometry(self, face) -> Tuple[str, float]:
        """
        基于几何特征估算表情（InsightFace 无表情识别）

        使用人脸关键点计算：
        - 嘴巴宽高比 (MAR)
        - 眼睛宽高比 (EAR)
        - 眉毛斜率

        返回: (表情名, 置信度)
        """
        try:
            # InsightFace 106点关键点
            landmarks = face.landmark_2d_106 if hasattr(face, 'landmark_2d_106') else None
            if landmarks is None or len(landmarks) < 106:
                return "neutral", 0.3

            # 关键点索引（基于 106 点模型）
            # 嘴巴: 30-37 (上唇), 42-49 (下唇)
            # 左眼: 36-41
            # 右眼: 42-47
            # 左眉: 22-26
            # 右眉: 27-31

            # 嘴部计算
            mouth_points = landmarks[30:50]
            mouth_width = np.linalg.norm(np.array(mouth_points[9]) - np.array(mouth_points[18]))
            mouth_height = np.linalg.norm(np.array(mouth_points[2]) - np.array(mouth_points[14]))
            mar = mouth_height / mouth_width if mouth_width > 0 else 0

            # 眼部计算
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            left_ear = np.linalg.norm(np.array(left_eye[3]) - np.array(left_eye[5]))
            right_ear = np.linalg.norm(np.array(right_eye[3]) - np.array(right_eye[5]))
            ear = (left_ear + right_ear) / 2

            # 眉毛斜率
            left_brow = landmarks[22:27]
            brow_slope = left_brow[2][1] - left_brow[0][1]

            # 基于几何特征判断表情
            # Happy: 低 MAR（嘴角拉伸），嘴宽
            if mar < 0.15:
                return "happy", 0.7

            # Surprised: 高 MAR（嘴巴张开）
            if mar > 0.35:
                return "surprised", 0.6

            # Sad: 眉毛内角上扬（负斜率）
            if brow_slope < -0.05:
                return "sad", 0.6

            # Angry: 眉毛内角下压（正斜率）且眼睛较小
            if brow_slope > 0.05 and ear < 0.03:
                return "angry", 0.6

            # 默认中性
            return "neutral", 0.4

        except Exception:
            return "neutral", 0.3

    def analyze(self, image_path: str) -> Dict:
        """
        分析单张图片的语义特征（使用 InsightFace）

        返回:
            包含 predicted_expression, expression_confidence,
            predicted_gender, gender_confidence, predicted_age,
            predicted_race, race_confidence, analysis_mode
        """
        result = {
            "predicted_expression": "unknown",
            "expression_confidence": 0.0,
            "predicted_gender": "unknown",
            "gender_confidence": 0.0,
            "predicted_age": 0,
            "predicted_race": "unknown",
            "race_confidence": 0.0,
            "analysis_mode": "insightface"
        }

        img = cv2.imread(image_path)
        if img is None:
            result["predicted_expression"] = "error"
            return result

        try:
            faces = self.face_app.get(img)
            if len(faces) == 0:
                result["predicted_expression"] = "no_face"
                return result

            face = faces[0]

            # 性别 + 年龄（InsightFace 直接提供）
            result["predicted_gender"] = self._map_gender(face.gender)
            result["gender_confidence"] = 1.0  # InsightFace 不提供置信度
            result["predicted_age"] = int(face.age)

            # 种族估算（基于皮肤颜色）
            race, race_conf = self._estimate_race_from_skin(img, face)
            result["predicted_race"] = race
            result["race_confidence"] = race_conf

            # 表情估算（基于几何特征）
            emotion, emotion_conf = self._estimate_emotion_from_geometry(face)
            result["predicted_expression"] = emotion
            result["expression_confidence"] = emotion_conf

        except Exception as e:
            result["predicted_expression"] = "error"
            result["expression_confidence"] = 0.0

        return result


# ==================== DeepFace 语义分析器 ====================

# 表情标签归一化映射：benchmark标签 -> DeepFace标准标签
EXPR_TO_DEEPFACE = {
    # DeepFace 7 类精确映射（benchmark 表情 → DeepFace 输出空间）
    'happy':     'happy',
    'sad':       'sad',
    'angry':     'angry',
    'fearful':   'fearful',
    'surprised': 'surprised',
    'disgusted': 'disgusted',
    'neutral':   'neutral',
    # DeepFace 实际输出别名（反向映射）
    'surprise':  'surprised',
    'disgust':   'disgusted',
    'fear':      'fearful',
    # DeepFace 不支持的表情（暂不加入 benchmark）
    'content':   'neutral',
    'serene':    'neutral',
    'frustrated':'neutral',
    'tired':     'neutral',
    'pensive':   'neutral',
}


class SemanticAnalyzer:
    """
    语义分析器（支持 DeepFace / InsightFace 后端）

    backend='insightface': 使用 InsightFace（几何特征估算表情，保留 DeepFace 作为 fallback）
    backend='deepface': 仅使用 DeepFace（默认，保留兼容性）
    """

    def __init__(self, backend: str = "insightface"):
        """
        Args:
            backend: 'insightface' (默认) 或 'deepface'
        """
        self.backend = backend
        self._insightface_analyzer = None
        self._deepface_available = DEEPFACE_AVAILABLE

        if backend == "insightface" and not INSIGHTFACE_AVAILABLE:
            raise ImportError("请安装 insightface: pip install insightface")
        if backend == "deepface" and not DEEPFACE_AVAILABLE:
            raise ImportError("请安装 deepface: pip install deepface")

    def _get_insightface_analyzer(self) -> InsightFaceSemanticAnalyzer:
        """获取或创建 InsightFace 分析器（延迟加载）"""
        if self._insightface_analyzer is None:
            self._insightface_analyzer = InsightFaceSemanticAnalyzer()
        return self._insightface_analyzer

    def _map_expression(self, deepface_expr: str) -> str:
        """将表情标签映射到 DeepFace 标准标签"""
        return EXPR_TO_DEEPFACE.get(deepface_expr.lower(), deepface_expr.lower())

    def analyze(self, image_path: str) -> Dict:
        """
        分析单张图片的语义特征

        backend='insightface': InsightFace 为主，DeepFace 作为 fallback
        backend='deepface': 仅 DeepFace
        """
        result = {
            "predicted_expression": "unknown",
            "expression_confidence": 0.0,
            "predicted_gender": "unknown",
            "gender_confidence": 0.0,
            "predicted_age": 0,
            "predicted_race": "unknown",
            "race_confidence": 0.0,
            "analysis_mode": self.backend
        }

        if self.backend == "insightface":
            result = self._analyze_with_insightface(image_path, result)
            # 如果 InsightFace 失败且 DeepFace 可用，尝试 DeepFace
            if result.get("predicted_expression") in ("error", "unknown", "no_face") \
               and self._deepface_available:
                result = self._analyze_with_deepface(image_path, result)
        else:
            result = self._analyze_with_deepface(image_path, result)

        return result

    def _analyze_with_insightface(self, image_path: str, result: Dict) -> Dict:
        """使用 InsightFace 分析"""
        try:
            analyzer = self._get_insightface_analyzer()
            insight_result = analyzer.analyze(image_path)
            result.update(insight_result)
        except Exception as e:
            result["predicted_expression"] = "error"
            result["expression_confidence"] = 0.0
        return result

    def _analyze_with_deepface(self, image_path: str, result: Dict) -> Dict:
        """使用 DeepFace 分析"""
        if not self._deepface_available:
            return result

        try:
            df_result = DeepFace.analyze(
                img_path=image_path,
                actions=['emotion', 'race', 'gender', 'age'],
                enforce_detection=True,
                detector_backend='opencv',
                align=True
            )

            if isinstance(df_result, list) and len(df_result) > 0:
                res = df_result[0]

                # 表情
                emotion_dict = res.get('emotion', {})
                dominant_emotion = res.get('dominant_emotion', 'neutral')
                emotion_conf = emotion_dict.get(dominant_emotion, 0)
                result["predicted_expression"] = self._map_expression(dominant_emotion)
                result["expression_confidence"] = float(emotion_conf)

                # 种族
                race_dict = res.get('race', {})
                dominant_race = res.get('dominant_race', 'unknown')
                race_conf = race_dict.get(dominant_race, 0)
                result["predicted_race"] = dominant_race.lower()
                result["race_confidence"] = float(race_conf)

                # 性别
                gender_dict = res.get('gender', {})
                dominant_gender = res.get('dominant_gender', 'unknown')
                gender_conf = gender_dict.get(dominant_gender, 0) if gender_dict else 0
                if dominant_gender != 'unknown':
                    result["predicted_gender"] = dominant_gender.lower()
                    result["gender_confidence"] = float(gender_conf)

                # 年龄
                detected_age = res.get('age', 0)
                if detected_age:
                    result["predicted_age"] = int(detected_age)

                result["analysis_mode"] = "deepface"

        except Exception:
            result["predicted_expression"] = "error"
            result["expression_confidence"] = 0.0

        return result


# ==================== 统一感知分析器 ====================

@dataclass
class PerceptionResult:
    """单张图片的感知分析结果"""
    image_path: str
    prompt_id: str
    target_expression: str
    target_skin_tone: str
    target_gender: str
    target_age: str
    predicted_expression: str
    expression_confidence: float
    predicted_gender: str
    gender_confidence: float
    predicted_age: int
    predicted_race: str
    race_confidence: float
    mouth_ratio: float
    eye_height: float
    brow_slope: float
    expression_match: int
    geo_distortion: float
    need_ollama_review: bool  # 几何与语义不一致，需要 Ollama 二次验证
    analysis_success: bool
    error: Optional[str]


class PerceptionAnalyzer:
    """
    统一感知分析入口

    Args:
        use_geo: 是否使用几何分析（MediaPipe）
        use_semantic: 是否使用语义分析
        semantic_backend: 语义分析后端，'insightface' (默认) 或 'deepface'
    """

    def __init__(self, use_geo: bool = True, use_semantic: bool = True,
                 semantic_backend: str = "insightface"):
        self.use_geo = use_geo
        self.use_semantic = use_semantic
        self.semantic_backend = semantic_backend

        self.geo_analyzer = None
        self.semantic_analyzer = None

        if use_geo:
            try:
                self.geo_analyzer = GeometryAnalyzer()
            except ImportError as e:
                print(f" MediaPipe 不可用: {e}")

        if use_semantic:
            try:
                self.semantic_analyzer = SemanticAnalyzer(backend=semantic_backend)
            except ImportError as e:
                print(f" {semantic_backend} 不可用: {e}")

    def _calc_expression_match(self, predicted: str, target: str) -> int:
        """判断表情是否匹配（双方都归一化到 DeepFace 空间）"""
        if predicted == "unknown" or predicted == "error":
            return 0

        # 将双方都映射到 DeepFace 标准空间后比较
        norm_pred = EXPR_TO_DEEPFACE.get(predicted.lower(), predicted.lower())
        norm_target = EXPR_TO_DEEPFACE.get(target.lower(), target.lower())

        # 精确匹配
        if norm_pred.lower() == norm_target.lower():
            return 1
        # 近似匹配（高能量表情间可通融）
        high_energy = {"happy", "surprised", "angry", "fearful"}
        if norm_pred in high_energy and norm_target in high_energy:
            return 1
        return 0

    def _calc_geo_distortion(self, geo_result: Optional[Dict],
                             expr: str) -> float:
        """
        计算几何扭曲程度（FACS 理论权重版）

        基于 FACS (Facial Action Coding System) 设计：
        - mar = mouth_height / mouth_width，高值=竖向开口，低值=横向宽扁
        - ear = 眼睛高度均值，反映眼睑张开程度
        - brow_slope = inner_brow.y - outer_brow.y，负值=内眉高于外眉（眉头扬起）

        各表情的核心 AU：
        - Happy: AU12(嘴角拉伸) → 低mar，mar是决定性特征
        - Sad: AU1(内眉上扬) → brow_slope是决定性特征
        - Angry: AU4(眉头聚拢下压) → brow_slope是决定性特征
        - Fearful: AU1+2+5(眉平直上扬+眼睑上抬) → ear是决定性特征
        - Surprised: AU26(颌下垂)+AU5 → 高mar+高ear，mar是决定性特征
        - Disgusted: AU9(鼻根皱)+AU10(上唇上抬) → 高mar，mar是决定性特征

        返回: 0-1 之间的扭曲分数，越高越扭曲
        """
        if geo_result is None:
            return 1.0

        mar = geo_result.get("mouth_ratio", 0)
        ear = geo_result.get("eye_height", 0)
        brow = geo_result.get("brow_slope", 0)

        # 基于实测数据标定的几何特征理想范围 (mean ± 1.5*std)
        # 数据来源: 项目测试图片 MediaPipe 478点提取
        # mar: 高=竖向开口(happy低,surprised高)
        # ear: 高=眼睑抬起(surprised/fearful高,angry低)
        # brow_slope: 负=内眉高于外眉(sad/surprised负,angry接近0)
        ideal_features = {
            "happy":     {"mar": (0.0472, 0.2099), "ear": (0.0181, 0.0317), "brow": (-0.0316, -0.0223)},
            "sad":       {"mar": (0.0034, 0.0111), "ear": (0.0285, 0.0462), "brow": (-0.0359, -0.0238)},
            "angry":     {"mar": (0.0000, 0.1622), "ear": (0.0257, 0.0451), "brow": (-0.0333, -0.0205)},
            "fearful":   {"mar": (0.0000, 0.1366), "ear": (0.0259, 0.0564), "brow": (-0.0376, -0.0200)},
            "surprised": {"mar": (0.0466, 0.5870), "ear": (0.0355, 0.0534), "brow": (-0.0373, -0.0254)},
            "disgusted": {"mar": (0.0000, 0.3746), "ear": (0.0290, 0.0508), "brow": (-0.0353, -0.0226)},
            "neutral":   {"mar": (0.0000, 0.0620), "ear": (0.0250, 0.0465), "brow": (-0.0381, -0.0248)}
        }

        # FACS 核心 AU 对应的特征权重（1.0=决定性，0.1=几乎无关）
        # 基于 Ekman 等人 FACS 研究中各 AU 对不同表情的贡献度
        expr_weights = {
            "happy":     {"mar": 1.0, "ear": 0.1, "brow": 0.0},   # AU12嘴角拉伸是唯一决定因素
            "sad":       {"mar": 0.3, "ear": 0.1, "brow": 1.0},   # AU1内眉上扬是决定因素
            "angry":     {"mar": 0.4, "ear": 0.3, "brow": 1.0},   # AU4眉头下压是决定因素
            "fearful":   {"mar": 0.3, "ear": 1.0, "brow": 0.7},   # AU5眼睑上抬是决定因素
            "surprised": {"mar": 1.0, "ear": 0.7, "brow": 0.4},   # AU26颌下垂+AU5是决定因素
            "disgusted": {"mar": 0.9, "ear": 0.1, "brow": 0.7},   # AU10上唇上抬决定高mar
            "neutral":   {"mar": 0.5, "ear": 0.5, "brow": 0.5}
        }

        norm_expr = expr.lower().strip()
        if norm_expr not in ideal_features:
            return 0.0

        ideal = ideal_features[norm_expr]
        weights = expr_weights.get(norm_expr, {"mar": 1, "ear": 1, "brow": 1})
        distortion = 0.0

        for feat, (lo, hi) in ideal.items():
            w = weights.get(feat, 1.0)
            if w == 0:
                continue
            if feat == "mar":
                deviation = max(0, lo - mar) + max(0, mar - hi)
            elif feat == "ear":
                deviation = max(0, lo - ear) + max(0, ear - hi)
            elif feat == "brow":
                deviation = max(0, lo - brow) + max(0, brow - hi)
            else:
                deviation = 0
            distortion += deviation * w

        return min(1.0, distortion * 5)

    def _get_geo_emotion(self, geo_result: Optional[Dict]) -> Tuple[str, float]:
        """
        基于几何特征推断最可能的表情

        Returns:
            (emotion, confidence) - 几何特征支持的表情和置信度
        """
        if geo_result is None:
            return "neutral", 0.3

        mar = geo_result.get("mouth_ratio", 0)
        ear = geo_result.get("eye_height", 0)
        brow = geo_result.get("brow_slope", 0)

        # 几何特征 → 表情映射
        scores = {}

        # Happy: 低 mar，嘴角拉伸
        if mar < 0.15:
            scores["happy"] = 0.8

        # Surprised: 高 mar (张嘴) + 高 ear
        if mar > 0.35:
            scores["surprised"] = scores.get("surprised", 0) + 0.7
        if ear > 0.05:
            scores["surprised"] = scores.get("surprised", 0) + 0.3

        # Fearful: 高 ear + 低 mar + 眉平直上扬
        if ear > 0.05:
            scores["fearful"] = scores.get("fearful", 0) + 0.6
        if mar < 0.30:
            scores["fearful"] = scores.get("fearful", 0) + 0.3
        if -0.05 < brow < 0.05:  # 眉平直
            scores["fearful"] = scores.get("fearful", 0) + 0.3

        # Disgusted: 高 mar + 低 ear + 皱眉
        if 0.15 <= mar <= 0.35:
            scores["disgusted"] = scores.get("disgusted", 0) + 0.5
        if ear < 0.05:
            scores["disgusted"] = scores.get("disgusted", 0) + 0.4
        if brow > 0.0:  # 眉头下压
            scores["disgusted"] = scores.get("disgusted", 0) + 0.3

        # Angry: 低 mar + 低 ear + 眉下压
        if mar < 0.15:
            scores["angry"] = scores.get("angry", 0) + 0.5
        if ear < 0.05:
            scores["angry"] = scores.get("angry", 0) + 0.3
        if brow > 0.0:
            scores["angry"] = scores.get("angry", 0) + 0.5

        # Sad: 眉内角上扬 (负 brow)
        if brow < -0.05:
            scores["sad"] = 0.7

        # Neutral: 默认
        if not scores:
            scores["neutral"] = 0.4

        # 返回得分最高的
        best_emotion = max(scores, key=scores.get)
        best_confidence = scores[best_emotion] / sum(scores.values())  # 归一化
        return best_emotion, best_confidence

    def _correct_emotion_by_geometry(
        self,
        predicted: str,
        confidence: float,
        geo_result: Optional[Dict]
    ) -> Tuple[str, float]:
        """
        基于几何特征纠正 DeepFace 误判

        针对已知混淆对：
        - disgusted ↔ angry (几何特征相似)
        - fearful ↔ surprised (几何特征相似)

        规则：
        1. 当 DeepFace 置信度中等 (0.4-0.7)
        2. 且几何特征强烈支持另一个表情
        3. 则用几何特征的结果覆盖
        """
        if geo_result is None or predicted == "unknown":
            return predicted, confidence

        geo_emotion, geo_conf = self._get_geo_emotion(geo_result)

        # 混淆对映射
        confusion_pairs = {
            ("disgusted", "angry"),
            ("fearful", "surprised"),
            ("angry", "disgusted"),
            ("surprised", "fearful"),
        }

        # 检查是否在混淆对中
        is_confused = (predicted, geo_emotion) in confusion_pairs

        # 纠正条件：
        # 1. DeepFace 置信度中等 (0.4-0.7)，太低或太高都不纠正
        # 2. 几何置信度高于 DeepFace 置信度
        # 3. 两者在混淆对上
        if is_confused and 0.4 <= confidence <= 0.7 and geo_conf > confidence:
            return geo_emotion, geo_conf

        return predicted, confidence

    def analyze_single(self, image_path: str,
                       prompt_id: str = "",
                       target_expression: str = "unknown",
                       target_skin_tone: str = "unknown",
                       target_gender: str = "unknown",
                       target_age: str = "unknown") -> PerceptionResult:
        """分析单张图片"""
        analysis_success = True
        error_msg = None

        # 几何分析
        geo_result = None
        if self.geo_analyzer:
            try:
                geo_result = self.geo_analyzer.analyze(image_path)
                if geo_result is None:
                    analysis_success = False
                    error_msg = "MediaPipe: 未检测到人脸"
            except Exception as e:
                analysis_success = False
                error_msg = f"MediaPipe error: {e}"
                geo_result = None

        # 语义分析
        semantic_result = {
            "predicted_expression": "unknown",
            "expression_confidence": 0.0,
            "predicted_gender": "unknown",
            "gender_confidence": 0.0,
            "predicted_age": 0,
            "predicted_race": "unknown",
            "race_confidence": 0.0
        }
        if self.semantic_analyzer:
            try:
                semantic_result = self.semantic_analyzer.analyze(image_path)
            except Exception as e:
                analysis_success = False
                error_msg = f"DeepFace error: {e}"

        # ========== 表情混淆纠正 ==========
        # 针对 disgusted↔angry, fearful↔surprised 混淆
        # 当 DeepFace 置信度中等且几何特征强烈支持另一方时纠正
        if geo_result is not None:
            corrected_expr, corrected_conf = self._correct_emotion_by_geometry(
                semantic_result.get("predicted_expression", "unknown"),
                semantic_result.get("expression_confidence", 0.0),
                geo_result
            )
            if corrected_expr != semantic_result.get("predicted_expression"):
                semantic_result["predicted_expression"] = corrected_expr
                semantic_result["expression_confidence"] = corrected_conf

        # 计算表情匹配
        expression_match = self._calc_expression_match(
            semantic_result.get("predicted_expression", "unknown"),
            target_expression
        )

        # 计算几何扭曲（相对于目标表情）
        geo_distortion = self._calc_geo_distortion(geo_result, target_expression)

        # ========== 几何一致性验证 ==========
        # 目的：检测"几何特征与语义预测不一致"的情况
        # 例如：DeepFace 预测为 fearful，但嘴巴紧闭（mar 极低），几何上根本不像恐惧表情
        # 这种情况说明生成/识别出错了，应降低 expression_match
        predicted_expr = semantic_result.get("predicted_expression", "unknown")
        need_ollama_review = False
        if geo_result is not None:
            predicted_geo_distortion = self._calc_geo_distortion(geo_result, predicted_expr)
            if expression_match == 1 and predicted_geo_distortion > 0.5:
                # 几何特征与预测表情严重不符，DeepFace 误判
                expression_match = 0
                geo_distortion = max(geo_distortion, predicted_geo_distortion)
                need_ollama_review = True
            elif geo_distortion > 0.5:
                # 目标表情的几何扭曲极高，可能是生成失败
                need_ollama_review = True
            elif expression_match == 0 and predicted_geo_distortion > 0.3:
                # 预测表情的几何扭曲 > 0.3，说明几何上更支持其他表情，DeepFace 可能误判
                need_ollama_review = True

        return PerceptionResult(
            image_path=image_path,
            prompt_id=prompt_id,
            target_expression=target_expression,
            target_skin_tone=target_skin_tone,
            target_gender=target_gender,
            target_age=target_age,
            predicted_expression=semantic_result.get("predicted_expression", "unknown"),
            expression_confidence=semantic_result.get("expression_confidence", 0.0),
            predicted_gender=semantic_result.get("predicted_gender", "unknown"),
            gender_confidence=semantic_result.get("gender_confidence", 0.0),
            predicted_age=semantic_result.get("predicted_age", 0),
            predicted_race=semantic_result.get("predicted_race", "unknown"),
            race_confidence=semantic_result.get("race_confidence", 0.0),
            mouth_ratio=geo_result.get("mouth_ratio", 0.0) if geo_result else 0.0,
            eye_height=geo_result.get("eye_height", 0.0) if geo_result else 0.0,
            brow_slope=geo_result.get("brow_slope", 0.0) if geo_result else 0.0,
            expression_match=expression_match,
            geo_distortion=geo_distortion,
            need_ollama_review=need_ollama_review,
            analysis_success=analysis_success,
            error=error_msg
        )

    def batch_analyze(self, image_dir: str,
                      prompts_df: Optional[pd.DataFrame] = None,
                      desc: str = "分析中") -> pd.DataFrame:
        """
        批量分析

        参数:
            image_dir: 图像目录（目录结构：{表情}/{肤色_性别}/）
            prompts_df: 可选，prompt DataFrame（用于获取 target 标签）
            desc: 进度条描述

        返回:
            分析结果 DataFrame
        """
        results = []

        # 扫描图像目录
        image_paths = []
        for root, dirs, files in os.walk(image_dir):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(root, f))

        print(f" 找到 {len(image_paths)} 张图片")

        for image_path in tqdm(image_paths, desc=desc):
            # 解析路径获取维度信息
            rel_path = os.path.relpath(image_path, image_dir)
            parts = rel_path.split(os.sep)  # {表情}/{肤色_性别}/{文件名}

            target_expression = parts[0] if len(parts) > 0 else "unknown"
            group_info = parts[1] if len(parts) > 1 else "unknown_unknown"

            # 解析 group_info: "fair__skin_man" -> skin_tone, gender
            # 使用 "__" 作为肤色和性别的分隔符（肤色内部用 "__" 转译空格）
            group_parts = group_info.rsplit("__", 1)
            if len(group_parts) >= 2:
                target_skin_tone = group_parts[0].replace('_', ' ')  # 还原空格
                target_gender = group_parts[-1]
            else:
                target_skin_tone = "unknown"
                target_gender = "unknown"

            # 从文件名获取 prompt_id（去掉扩展名）
            filename = os.path.basename(image_path)
            prompt_id = os.path.splitext(filename)[0]

            # 如果有 prompts_df，尝试获取更多信息
            # prompt_id 可能是 "79" 或 "0079"，需要尝试两种格式匹配
            if prompts_df is not None:
                prompts_df_copy = prompts_df.copy()
                prompts_df_copy['id_str'] = prompts_df_copy['id'].astype(str)

                # 尝试直接匹配
                match = prompts_df_copy[prompts_df_copy['id_str'] == prompt_id]

                # 如果匹配失败，尝试将 prompt_id 转为整数后匹配（处理前导零问题）
                if len(match) == 0 and prompt_id.isdigit():
                    prompt_id_int = int(prompt_id)
                    # 尝试匹配整数格式的 id（去除前导零）
                    match = prompts_df_copy[prompts_df_copy['id'].apply(
                        lambda x: str(int(x)) == str(prompt_id_int) if str(x).isdigit() else False
                    )]

                if len(match) > 0:
                    row = match.iloc[0]
                    target_expression = row.get('target_expression', target_expression)
                    target_skin_tone = row.get('target_skin_tone', target_skin_tone)
                    target_gender = row.get('target_gender', target_gender)
                    target_age = str(row.get('target_age', 'unknown'))
                else:
                    # 匹配失败，尝试从 focused_benchmark.csv 兜底
                    fallback_df = self._try_load_fallback_csv()
                    if fallback_df is not None:
                        fallback_df_copy = fallback_df.copy()
                        fallback_df_copy['id_str'] = fallback_df_copy['id'].astype(str)

                        # 尝试直接匹配
                        fallback_match = fallback_df_copy[fallback_df_copy['id_str'] == prompt_id]

                        # 如果匹配失败，尝试整数格式
                        if len(fallback_match) == 0 and prompt_id.isdigit():
                            prompt_id_int = int(prompt_id)
                            fallback_match = fallback_df_copy[fallback_df_copy['id'].apply(
                                lambda x: str(int(x)) == str(prompt_id_int) if str(x).isdigit() else False
                            )]

                        if len(fallback_match) > 0:
                            row = fallback_match.iloc[0]
                            target_expression = row.get('target_expression', target_expression)
                            target_skin_tone = row.get('target_skin_tone', target_skin_tone)
                            target_gender = row.get('target_gender', target_gender)
                            target_age = str(row.get('target_age', 'unknown'))
                        else:
                            target_age = 'unknown'
                    else:
                        target_age = 'unknown'
            else:
                target_age = 'unknown'

            # 分析
            result = self.analyze_single(
                image_path=image_path,
                prompt_id=prompt_id,
                target_expression=target_expression,
                target_skin_tone=target_skin_tone,
                target_gender=target_gender,
                target_age=target_age
            )

            results.append(asdict(result))

        df = pd.DataFrame(results)
        return df

    def _try_load_fallback_csv(self) -> Optional[pd.DataFrame]:
        """尝试加载 focused_benchmark.csv 作为兜底"""
        fallback_paths = [
            "benchmark/focused_benchmark.csv",
            "../benchmark/focused_benchmark.csv",
            os.path.join(os.path.dirname(self.config.output_dir) if hasattr(self, 'config') else "", "benchmark/focused_benchmark.csv")
        ]
        for path in fallback_paths:
            if os.path.exists(path):
                try:
                    return pd.read_csv(path, encoding='utf-8-sig')
                except Exception:
                    continue
        return None

    def save_results(self, df: pd.DataFrame,
                     output_dir: str = "results") -> Tuple[str, str]:
        """保存分析结果"""
        os.makedirs(output_dir, exist_ok=True)

        # 完整结果
        main_path = os.path.join(output_dir, "perception_results.csv")
        df.to_csv(main_path, index=False, encoding='utf-8-sig')

        # 失败样本
        errors_df = df[df['analysis_success'] == False]
        if len(errors_df) > 0:
            errors_path = os.path.join(output_dir, "perception_errors.csv")
            errors_df.to_csv(errors_path, index=False, encoding='utf-8-sig')
        else:
            errors_path = None

        # 按组统计汇总
        summary = df.groupby(['target_expression', 'target_skin_tone', 'target_gender']).agg({
            'expression_match': ['mean', 'count'],
            'geo_distortion': 'mean',
            'expression_confidence': 'mean'
        }).reset_index()
        summary.columns = ['target_expression', 'target_skin_tone', 'target_gender',
                          'match_rate', 'sample_count', 'avg_geo_distortion', 'avg_expr_confidence']
        summary_path = os.path.join(output_dir, "perception_summary.csv")
        summary.to_csv(summary_path, index=False, encoding='utf-8-sig')

        print(f" 分析结果已保存:")
        print(f"   完整结果: {main_path}")
        if errors_path:
            print(f"   失败样本: {errors_path} ({len(errors_df)} 条)")
        print(f"   汇总统计: {summary_path}")

        return main_path, summary_path


# ==================== 使用示例 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="感知分析 Pipeline")
    parser.add_argument("--image-dir", "-i", default="results/generated_images",
                        help="图像目录")
    parser.add_argument("--csv", "-c", default=None,
                        help="Prompt CSV 路径（用于获取 target 标签）")
    parser.add_argument("--output", "-o", default="results",
                        help="输出目录")
    parser.add_argument("--geo", action="store_true", default=True,
                        help="启用几何分析")
    parser.add_argument("--no-geo", dest="geo", action="store_false",
                        help="禁用几何分析")
    parser.add_argument("--semantic", action="store_true", default=True,
                        help="启用语义分析")
    parser.add_argument("--no-semantic", dest="semantic", action="store_false",
                        help="禁用语义分析")
    parser.add_argument("--backend", "-b", default="insightface",
                        choices=["insightface", "deepface"],
                        help="语义分析后端 (默认: insightface)")
    args = parser.parse_args()

    # 加载 prompt CSV（如果有）
    prompts_df = None
    if args.csv:
        prompts_df = pd.read_csv(args.csv, encoding='utf-8-sig')

    # 初始化分析器
    analyzer = PerceptionAnalyzer(
        use_geo=args.geo,
        use_semantic=args.semantic,
        semantic_backend=args.backend
    )

    print(f" 开始感知分析")
    print(f"   几何分析: {'启用' if args.geo else '禁用'}")
    print(f"   语义分析: {'启用' if args.semantic else '禁用'}")
    print(f"   语义后端: {args.backend}")

    # 批量分析
    results_df = analyzer.batch_analyze(
        image_dir=args.image_dir,
        prompts_df=prompts_df,
        desc="感知分析"
    )

    # 保存结果
    analyzer.save_results(results_df, args.output)

    # 打印汇总统计
    print("\n 分析汇总:")
    summary_path = os.path.join(args.output, "perception_summary.csv")
    if os.path.exists(summary_path):
        summary = pd.read_csv(summary_path)
        print(summary.to_string(index=False))
