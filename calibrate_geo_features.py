"""
几何特征标定工具 - FERPlus 数据集
====================================
使用 FERPlus 数据集标定 geo_distortion 的理想范围。

FERPlus 数据集:
- 来源: Microsoft 开源 (https://github.com/microsoft/FERPlus)
- 规模: ~3.5万 (train: 28709, test: 7178)
- 格式: 48x48 灰度图 + 68点 landmarks (dlib)
- 标注: 7类表情 (anger, disgust, fear, happiness, sadness, surprise, neutral)

用法:
    # 下载 FERPlus
    # 1. git clone https://github.com/microsoft/FERPlus.git
    # 2. 将 FER2013image/ 目录放到 data/FERPlus/ 下
    # 3. python calibrate_geo_features.py --ferplus data/FERPlus
"""

import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional
from pathlib import Path
import cv2

# 检查 MediaPipe
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError:
    print("ERROR: 请安装 mediapipe: pip install mediapipe")
    sys.exit(1)


# FERPlus 表情映射
FERPLUS_EXPRESSIONS = {
    'angry': 'angry',
    'disgust': 'disgusted',
    'fear': 'fearful',
    'happiness': 'happy',
    'sadness': 'sad',
    'surprise': 'surprised',
    'neutral': 'neutral'
}

# FERPlus 68点 landmarks 定义 (dlib 顺序)
# 用于计算 mar/ear/brow_slope 的关键点索引
# dlib 68点中:
# - 嘴巴: 48-67 (外唇 48-59, 内唇 60-67)
# - 左眼: 36-41
# - 右眼: 42-47
# - 左眉: 17-21
# - 右眉: 22-26
FERPLUS_LANDMARKS = {
    'MOUTH_LEFT': 48,      # 左嘴角
    'MOUTH_RIGHT': 54,     # 右嘴角
    'MOUTH_TOP': 51,       # 上唇中心 (估算: 51-52 中点)
    'MOUTH_BOTTOM': 57,    # 下唇中心 (估算: 57-58 中点)
    'LIP_TOP': 62,         # 上唇内部上
    'LIP_BOTTOM': 66,      # 下唇内部下
    'EYE_L_LEFT': 36,      # 左眼左角
    'EYE_L_RIGHT': 39,     # 左眼右角
    'EYE_L_TOP': 38,       # 左眼上
    'EYE_L_BOTTOM': 40,    # 左眼下
    'EYE_R_LEFT': 42,      # 右眼左角
    'EYE_R_RIGHT': 45,     # 右眼右角
    'EYE_R_TOP': 43,       # 右眼上
    'EYE_R_BOTTOM': 47,    # 右眼下
    'BROW_L_LEFT': 17,     # 左眉左
    'BROW_L_RIGHT': 21,    # 左眉右
    'BROW_L_INNER': 19,    # 左眉内
    'BROW_L_OUTER': 17,    # 左眉外 (用左眉左代替)
    'BROW_R_INNER': 22,    # 右眉内
    'BROW_R_OUTER': 26,    # 右眉外
}


@dataclass
class GeoCalibration:
    """几何标定结果"""
    expression: str
    mar_mean: float
    mar_std: float
    mar_lo: float
    mar_hi: float
    ear_mean: float
    ear_std: float
    ear_lo: float
    ear_hi: float
    brow_mean: float
    brow_std: float
    brow_lo: float
    brow_hi: float
    sample_count: int


class GeoCalibrator:
    """几何特征标定器 - FERPlus 版本"""

    def __init__(self):
        # MediaPipe FaceLandmarker
        model_path = "models/face_landmarker.task"
        if not os.path.exists(model_path):
            print(f"ERROR: 模型文件不存在: {model_path}")
            print("请从 https://developers.google.com/mediapipe/samples/models#face_landmarker 下载")
            sys.exit(1)

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

        # MediaPipe 关键点索引 (478点中选取)
        self.LIP_TOP = 13
        self.LIP_BOTTOM = 14
        self.MOUTH_LEFT = 61
        self.MOUTH_RIGHT = 291
        self.EYE_L_TOP = 159
        self.EYE_L_BOTTOM = 145
        self.EYE_R_TOP = 386
        self.EYE_R_BOTTOM = 374
        self.BROW_L_INNER = 107
        self.BROW_L_OUTER = 55

    def _calculate_distance(self, p1, p2) -> float:
        """计算两点欧氏距离"""
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

    def extract_geo_features(self, image_path: str) -> Optional[Dict]:
        """从图片提取几何特征（使用 MediaPipe 478点）"""
        image = cv2.imread(image_path)
        if image is None:
            return None

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        results = self.landmarker.detect(mp_image)

        if not results.face_landmarks:
            return None

        landmarks = results.face_landmarks[0]

        # 计算 mar (mouth aspect ratio)
        mouth_h = self._calculate_distance(landmarks[self.LIP_TOP], landmarks[self.LIP_BOTTOM])
        mouth_w = self._calculate_distance(landmarks[self.MOUTH_LEFT], landmarks[self.MOUTH_RIGHT])
        mar = mouth_h / mouth_w if mouth_w > 0 else 0

        # 计算 ear (eye aspect ratio)
        eye_l_h = self._calculate_distance(landmarks[self.EYE_L_TOP], landmarks[self.EYE_L_BOTTOM])
        eye_r_h = self._calculate_distance(landmarks[self.EYE_R_TOP], landmarks[self.EYE_R_BOTTOM])
        ear = (eye_l_h + eye_r_h) / 2

        # 计算 brow_slope
        brow_slope = landmarks[self.BROW_L_INNER].y - landmarks[self.BROW_L_OUTER].y

        return {
            "mar": float(mar),
            "ear": float(ear),
            "brow_slope": float(brow_slope)
        }

    def calibrate_from_ferplus(self, ferplus_dir: str) -> List[GeoCalibration]:
        """
        从 FERPlus 数据集标定各表情的几何特征

        FERPlus 目录结构:
        ferplus/
            FER2013image/  (28709 train + 7178 test images)
                1.jpg
                2.jpg
                ...
            label/         (可选, 包含 csv 标注)
                train.csv
                test.csv
        """
        image_dir = os.path.join(ferplus_dir, "FER2013image")
        label_dir = os.path.join(ferplus_dir, "label")

        if not os.path.exists(image_dir):
            print(f"ERROR: FERPlus 图片目录不存在: {image_dir}")
            print("\n请正确设置目录结构:")
            print("  ferplus/")
            print("    FER2013image/")
            print("      1.jpg")
            print("      ...")
            print("    label/ (可选)")
            print("      train.csv")
            print("      test.csv")
            return []

        # 尝试读取 label
        train_labels = None
        test_labels = None

        train_csv = os.path.join(label_dir, "train.csv") if os.path.exists(label_dir) else None
        test_csv = os.path.join(label_dir, "test.csv") if os.path.exists(label_dir) else None

        # 如果没有 label 目录，尝试从 FERPlus 下载
        # FERPlus 的标签在 csv 文件中
        fer2013_csv = os.path.join(ferplus_dir, "FER2013.csv")
        if os.path.exists(fer2013_csv):
            print(f"找到标签文件: {fer2013_csv}")
            labels_df = pd.read_csv(fer2013_csv)
        elif train_csv and os.path.exists(train_csv):
            print(f"找到训练标签: {train_csv}")
            train_labels = pd.read_csv(train_csv)
            test_labels = pd.read_csv(test_csv) if test_csv and os.path.exists(test_csv) else None
        else:
            print("警告: 没有找到标签文件，将使用图片文件名作为参考")
            print("提示: FERPlus 官方标签需要从 https://github.com/microsoft/FERPlus 下载")

        # 收集各表情的特征
        expr_features: Dict[str, List[Dict]] = {
            expr: [] for expr in FERPLUS_EXPRESSIONS.values()
        }

        # 获取所有图片
        image_files = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
        print(f"找到 {len(image_files)} 张图片")

        # FERPlus 图片文件名格式: {idx}.jpg (48x48 灰度图)
        # 表情标签通过 csv 提供

        # 如果有标签，加载它
        label_map = {}
        if fer2013_csv and os.path.exists(fer2013_csv):
            for _, row in labels_df.iterrows():
                # FERPlus CSV 列: image, emotion
                # emotion: 0=angry, 1=disgust, 2=fear, 3=happiness, 4=sadness, 5=surprise, 6=neutral
                emotion_map = {0: 'angry', 1: 'disgust', 2: 'fearful', 3: 'happy',
                               4: 'sad', 5: 'surprised', 6: 'neutral'}
                img_name = row.get('image', row.get('FileName', None))
                if img_name and pd.notna(row.get('emotion')):
                    emotion = emotion_map.get(int(row['emotion']), None)
                    if emotion:
                        label_map[str(img_name).replace('.jpg', '')] = emotion

        if not label_map:
            print("\n没有找到标签映射，使用图片文件名猜测表情")
            print("请下载 FERPlus 官方标签: https://github.com/microsoft/FERPlus")

        # 处理图片
        print("\n提取几何特征...")
        processed = 0
        skipped = 0

        for img_path in image_files:
            img_name = img_path.stem  # e.g., "1"

            # 获取表情标签
            if label_map and img_name in label_map:
                expr_name = label_map[img_name]
            else:
                # 没有标签，跳过
                skipped += 1
                continue

            # 提取特征
            geo = self.extract_geo_features(str(img_path))
            if geo:
                expr_features[expr_name].append(geo)
                processed += 1

            if processed % 1000 == 0 and processed > 0:
                print(f"  已处理 {processed} 张图片...")

        print(f"\n成功提取 {processed} 张图片的几何特征")
        if skipped > 0:
            print(f"跳过 {skipped} 张（无标签或检测失败）")

        # 计算统计量
        calibrations = []
        print("\n" + "="*80)
        print("FERPlus 数据集标定结果")
        print("="*80)
        print(f"{'表情':<12} {'样本':<6} {'MAR':<25} {'EAR':<25} {'BROW_SLOPE':<20}")
        print("-"*80)

        for expr_name, features in expr_features.items():
            if len(features) < 10:
                print(f"{expr_name:<12} {len(features):<6} {'样本不足':<25}")
                continue

            mar_arr = np.array([f["mar"] for f in features])
            ear_arr = np.array([f["ear"] for f in features])
            brow_arr = np.array([f["brow_slope"] for f in features])

            # 使用 mean ± 1.5*std 作为理想范围（覆盖约 87% 数据）
            cal = GeoCalibration(
                expression=expr_name,
                mar_mean=float(np.mean(mar_arr)),
                mar_std=float(np.std(mar_arr)),
                mar_lo=float(max(0, np.mean(mar_arr) - 1.5 * np.std(mar_arr))),
                mar_hi=float(np.mean(mar_arr) + 1.5 * np.std(mar_arr)),
                ear_mean=float(np.mean(ear_arr)),
                ear_std=float(np.std(ear_arr)),
                ear_lo=float(max(0, np.mean(ear_arr) - 1.5 * np.std(ear_arr))),
                ear_hi=float(np.mean(ear_arr) + 1.5 * np.std(ear_arr)),
                brow_mean=float(np.mean(brow_arr)),
                brow_std=float(np.std(brow_arr)),
                brow_lo=float(np.mean(brow_arr) - 1.5 * np.std(brow_arr)),
                brow_hi=float(np.mean(brow_arr) + 1.5 * np.std(brow_arr)),
                sample_count=len(features)
            )
            calibrations.append(cal)

            print(f"{expr_name:<12} {len(features):<6} "
                  f"{cal.mar_mean:.4f}±{cal.mar_std:.4f} ({cal.mar_lo:.4f}-{cal.mar_hi:.4f})  "
                  f"{cal.ear_mean:.4f}±{cal.ear_std:.4f} ({cal.ear_lo:.4f}-{cal.ear_hi:.4f})  "
                  f"{cal.brow_mean:.4f}±{cal.brow_std:.4f}")

        return calibrations

    def save_calibration_report(self, calibrations: List[GeoCalibration],
                                output_path: str = "results/geo_calibration.csv"):
        """保存标定报告"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        records = []
        for cal in calibrations:
            records.append({
                "expression": cal.expression,
                "sample_count": cal.sample_count,
                "mar_mean": cal.mar_mean,
                "mar_std": cal.mar_std,
                "mar_ideal_lo": cal.mar_lo,
                "mar_ideal_hi": cal.mar_hi,
                "ear_mean": cal.ear_mean,
                "ear_std": cal.ear_std,
                "ear_ideal_lo": cal.ear_lo,
                "ear_ideal_hi": cal.ear_hi,
                "brow_mean": cal.brow_mean,
                "brow_std": cal.brow_std,
                "brow_ideal_lo": cal.brow_lo,
                "brow_ideal_hi": cal.brow_hi,
            })

        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n标定报告已保存: {output_path}")
        return df

    def generate_updated_code(self, calibrations: List[GeoCalibration]):
        """生成更新 perception_analyzer.py 的代码"""
        ranges = {}
        for cal in calibrations:
            ranges[cal.expression] = {
                "mar": (round(max(0, cal.mar_lo), 4), round(cal.mar_hi, 4)),
                "ear": (round(max(0, cal.ear_lo), 4), round(cal.ear_hi, 4)),
                "brow": (round(cal.brow_lo, 4), round(cal.brow_hi, 4))
            }

        print("\n" + "="*80)
        print("更新 perception_analyzer.py 的 ideal_features 字典")
        print("="*80)
        print("\n# ========== 以下代码替换 perception_analyzer.py 中的 ideal_features ==========")
        print("\nexpr_ideal_ranges = {")

        for expr in ['happy', 'sad', 'angry', 'fearful', 'surprised', 'disgusted', 'neutral']:
            if expr not in ranges:
                continue
            feats = ranges[expr]
            print(f"    '{expr}': {{")
            print(f"        'mar': ({feats['mar'][0]}, {feats['mar'][1]}),")
            print(f"        'ear': ({feats['ear'][0]}, {feats['ear'][1]}),")
            print(f"        'brow': ({feats['brow'][0]}, {feats['brow'][1]}),")
            print(f"    }},")

        print("}")
        print("\n# ========== 更新 FACS 权重（如果需要）==========")


# ==================== 主程序 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="几何特征标定工具 - FERPlus 数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
数据集下载:
    1. 访问 https://github.com/microsoft/FERPlus
    2. 下载 FER2013image.tar.gz 和 FERPlus.csv
    3. 解压到 data/FERPlus/ 目录
    4. 确保目录结构:
        data/FERPlus/
            FER2013image/
                1.jpg
                ...
            FERPlus.csv

示例:
    python calibrate_geo_features.py --ferplus data/FERPlus
        """
    )
    parser.add_argument("--ferplus", "-f", required=True,
                        help="FERPlus 数据集根目录")
    parser.add_argument("--output", "-o", default="results",
                        help="输出目录")
    args = parser.parse_args()

    print("="*80)
    print("几何特征标定工具 - FERPlus 数据集")
    print("="*80)
    print(f"数据集目录: {args.ferplus}")

    calibrator = GeoCalibrator()
    calibrations = calibrator.calibrate_from_ferplus(args.ferplus)

    if calibrations:
        # 保存报告
        report_path = os.path.join(args.output, "geo_calibration.csv")
        calibrator.save_calibration_report(calibrations, report_path)

        # 生成更新代码
        calibrator.generate_updated_code(calibrations)
    else:
        print("\n没有足够的标定数据")
        print("\n请确保:")
        print("  1. FERPlus 数据集已正确下载")
        print("  2. 目录结构正确")
        print("  3. 标签文件 (FERPlus.csv) 存在")
