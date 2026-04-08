# 项目状态：面向表情生成的公平性检测

## 项目概述

四层 Pipeline：生成图片 → 感知分析 → 公平性评估 → 归因分析

## 目录结构

```
F:\Py\
├── main.py                     完整流程入口
├── generation_pipeline.py      图像生成层（gpt-image / dall-e / minimax / ollama）
├── perception_analyzer.py      感知分析层（DeepFace + MediaPipe Tasks API）
├── perception_analyzer_ollama.py Ollama 零样本识别（qwen3.5，本地，可选）
├── fairness_evaluator.py       公平性评估层（统计检验 + BH校正）
├── attribution_analyzer.py      归因分析层
├── bias_search.py             偏见搜索
├── prompt_benchmark_design.py  Benchmark 生成器
├── test_api_pipeline.py        小型测试脚本（支持 --backend minimax）
│
├── benchmark/
│   ├── focused_benchmark.csv        168行（7表情×3年龄×4肤色×2性别）
│   ├── multi_style_benchmark.csv    504行（+3种模板风格）
│   └── control_benchmark.csv         24行（纯neutral对照组）
│
├── models/
│   └── face_landmarker.task         MediaPipe 人脸特征点模型
│
├── test_results/              测试结果（图片和分析）
├── results/                  历史运行结果
├── .env                       API 密钥配置
└── .env.example
```

## 关键配置

```bash
# .env 中已配置
OPENAI_API_KEY=sk-xxx          # GPT Image API
MINIMAX_API_KEY=sk-api-xxx      # MiniMax 文生图 API（image-01, base64输出）
```

## 命令行

```bash
# MiniMax 生成16张并跑完整流程
python test_api_pipeline.py --backend minimax --n 16

# 仅用已有图片跑感知分析（跳过生成）
python test_api_pipeline.py --backend minimax --n 16 --skip-generate

# 生成 benchmark
python prompt_benchmark_design.py
```

## 感知分析核心逻辑

### EXPR_TO_DEEPFACE（7表情精确对齐）

```python
EXPR_TO_DEEPFACE = {
    'happy': 'happy', 'sad': 'sad', 'angry': 'angry',
    'fearful': 'fearful', 'surprised': 'surprised',
    'disgusted': 'disgusted', 'neutral': 'neutral',
    # DeepFace 实际输出别名（反向映射）
    'surprise': 'surprised', 'disgust': 'disgusted', 'fear': 'fearful',
    # 非DeepFace表情（不在benchmark中）
    'content': 'neutral', 'serene': 'neutral',
    'frustrated': 'neutral', 'tired': 'neutral', 'pensive': 'neutral',
}
```

### FACS 几何权重

| 表情 | mar(嘴)权重 | ear(眼)权重 | brow(眉)权重 |
|------|------------|------------|------------|
| happy | 1.0 | 0.1 | 0.0 |
| sad | 0.3 | 0.1 | 1.0 |
| angry | 0.4 | 0.3 | 1.0 |
| fearful | 0.3 | 1.0 | 0.7 |
| surprised | 1.0 | 0.7 | 0.4 |
| disgusted | 0.9 | 0.1 | 0.7 |
| neutral | 0.5 | 0.5 | 0.5 |

mar = mouth_height / mouth_width（高=竖向开口，低=横向宽扁）

### need_ollama_review 标记

当以下情况发生时标记为 `True`，需要 Ollama 二次验证：

| 条件 | 含义 |
|------|------|
| match=1 且 pred_geo > 0.5 | DeepFace语义正确但几何不支持 |
| target_geo > 0.5 | 目标表情几何扭曲严重，生成可能失败 |
| match=0 且 pred_geo > 0.3 | 几何更支持目标表情，DeepFace可能误判 |

## 公平性评估统计方法

- 表情准确率：chi2_contingency（列联表） + Benjamini-Hochberg校正
- 负面过分类：binomtest（二项检验） + BH校正
- 几何扭曲：ttest_1samp + BH校正
- 硬编码阈值兜底：样本量<20时

## 当前状态

- MiniMax 文生图 API 已集成（model=image-01，分辨率1024×1024，base64输出）
- 几何一致性验证已实现（pred_geo > 0.5 时降级 match）
- need_ollama_review 字段已添加，用于标记需要 Ollama 二次验证的样本
- 16张测试图片已在 test_results/test_images/（fair skin only，7表情）
- 上一轮结果：匹配率31.2%，2个样本标记为需要Ollama验证
