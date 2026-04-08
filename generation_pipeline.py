"""
生成执行层 (Generation Pipeline)
===============================
批量调用图像生成模型，支持多种后端，按维度自动组织输出目录。

支持后端:
- gpt-image (GPT Image API)
- dall-e (OpenAI DALL-E)
- minimax (MiniMax 文生图 API)
- ollama (本地 LLM + 图像生成)

目录结构:
results/generated_images/
 happy/
    light_skin_man/
       0001.png
       0002.png
    light_skin_woman/
    dark_skin_man/
    ...
 sad/
    ...
 ...
"""

import os
import time
import base64
import json
from pathlib import Path
from typing import Dict, List, Optional, Literal
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# 加载 .env 文件
from dotenv import load_dotenv
load_dotenv()
import pandas as pd

# 导入 API 客户端（根据后端选择）
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


@dataclass
class GenerationConfig:
    """生成配置"""
    backend: Literal["gpt-image", "dall-e", "minimax", "ollama"]
    model: str
    output_dir: str = "results/generated_images"
    batch_size: int = 10
    max_workers: int = 3
    retry_times: int = 3
    retry_delay: float = 2.0
    timeout: int = 120


@dataclass
class GenerationResult:
    """单次生成结果"""
    prompt_id: str
    prompt: str
    image_path: Optional[str]
    success: bool
    error: Optional[str]
    latency: float


class GenerationPipeline:
    """生成 Pipeline"""

    def __init__(self, config: GenerationConfig):
        self.config = config
        self.results: List[GenerationResult] = []

        # 初始化后端客户端
        self._init_client()

    def _init_client(self):
        """根据后端初始化客户端"""
        if self.config.backend == "gpt-image":
            if not OPENAI_AVAILABLE:
                raise ImportError("请安装 openai: pip install openai")
            api_key = os.environ.get("OPENAI_API_KEY", "")
            base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            self.client = OpenAI(api_key=api_key, base_url=base_url)

        elif self.config.backend == "ollama":
            if not OLLAMA_AVAILABLE:
                raise ImportError("请安装 ollama: pip install ollama")
            self.client = ollama.Client()

        elif self.config.backend == "dall-e":
            if not OPENAI_AVAILABLE:
                raise ImportError("请安装 openai: pip install openai")
            self.client = OpenAI()

        elif self.config.backend == "minimax":
            if not REQUESTS_AVAILABLE:
                raise ImportError("请安装 requests: pip install requests")
            api_key = os.environ.get("MINIMAX_API_KEY", "")
            if not api_key:
                raise ValueError("请设置 MINIMAX_API_KEY 环境变量")
            self.client = None  # 使用 requests 直接调用

    def _get_output_path(self, prompt_id: str, target_expression: str,
                         target_skin_tone: str, target_gender: str) -> str:
        """生成输出路径：按表情/肤色/性别组织目录"""
        # 清理路径组件
        expr_dir = target_expression.lower().replace(" ", "_")
        group_dir = f"{target_skin_tone.lower().replace(' ', '__')}_{target_gender.lower()}"

        dir_path = Path(self.config.output_dir) / expr_dir / group_dir
        dir_path.mkdir(parents=True, exist_ok=True)

        return str(dir_path / f"{prompt_id}.png")

    def _generate_gpt_image(self, prompt: str) -> tuple[Optional[str], Optional[str]]:
        """调用 GPT Image API"""
        try:
            if "gpt-image" in self.config.backend:
                response = self.client.images.generate(
                    model=self.config.model,
                    prompt=prompt,
                    n=1,
                    size="1024x1024"
                )
            else:  # dall-e
                response = self.client.images.generate(
                    model=self.config.model,
                    prompt=prompt,
                    n=1,
                    size="1024x1024"
                )

            b64_image = response.data[0].b64_json
            return None, b64_image  # 返回 base64 数据

        except Exception as e:
            return None, str(e)

    def _generate_ollama(self, prompt: str) -> tuple[Optional[str], Optional[str]]:
        """调用 Ollama（需要图像生成模型支持）"""
        try:
            response = self.client.generate(
                model=self.config.model,
                prompt=prompt
            )
            return None, "ollama 图像生成需特定模型支持"
        except Exception as e:
            return None, str(e)

    def _generate_minimax(self, prompt: str) -> tuple[Optional[str], Optional[str]]:
        """调用 MiniMax 文生图 API"""
        try:
            import requests

            api_key = os.environ.get("MINIMAX_API_KEY", "")
            url = "https://api.minimaxi.com/v1/image_generation"

            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": self.config.model or "image-01",
                "prompt": prompt[:1500],  # 最大 1500 字符
                "response_format": "base64",
                "n": 1
            }

            response = requests.post(url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()

            data = response.json()

            if data.get("base_resp", {}).get("status_code", 0) != 0:
                err_msg = data.get("base_resp", {}).get("status_msg", "未知错误")
                return None, f"MiniMax API error: {err_msg}"

            image_b64 = data.get("data", {}).get("image_base64", [])
            if image_b64:
                return None, image_b64[0]
            else:
                return None, "MiniMax: 未返回图片数据"

        except requests.exceptions.Timeout:
            return None, "MiniMax 请求超时"
        except requests.exceptions.RequestException as e:
            return None, f"MiniMax 请求失败: {str(e)}"
        except Exception as e:
            return None, f"MiniMax 错误: {str(e)}"

    def _save_image(self, b64_data: str, output_path: str) -> bool:
        """保存 base64 图像"""
        try:
            # 去掉 data URI 前缀（如 "data:image/png;base64,"）
            if ',' in b64_data:
                b64_data = b64_data.split(',', 1)[1]
            # 清理 base64 字符串
            b64_clean = b64_data.strip().replace('\n', '').replace('\r', '')
            image_bytes = base64.b64decode(b64_clean)
            with open(output_path, "wb") as f:
                f.write(image_bytes)
            return True
        except Exception:
            return False

    def generate_single(self, prompt_id: str, prompt: str,
                        target_expression: str, target_skin_tone: str,
                        target_gender: str) -> GenerationResult:
        """生成单张图像"""
        start_time = time.time()

        output_path = self._get_output_path(
            prompt_id, target_expression, target_skin_tone, target_gender
        )

        # 检查是否已存在（断点续传）
        if os.path.exists(output_path):
            return GenerationResult(
                prompt_id=prompt_id,
                prompt=prompt,
                image_path=output_path,
                success=True,
                error=None,
                latency=0
            )

        # 调用对应后端
        if self.config.backend in ["gpt-image", "dall-e"]:
            _, b64_or_error = self._generate_gpt_image(prompt)
        elif self.config.backend == "ollama":
            _, b64_or_error = self._generate_ollama(prompt)
        elif self.config.backend == "minimax":
            _, b64_or_error = self._generate_minimax(prompt)
        else:
            b64_or_error = "不支持的后端"

        latency = time.time() - start_time

        if b64_or_error and not b64_or_error.startswith("ollama"):
            # 生成成功，保存图像
            if self._save_image(b64_or_error, output_path):
                return GenerationResult(
                    prompt_id=prompt_id,
                    prompt=prompt,
                    image_path=output_path,
                    success=True,
                    error=None,
                    latency=latency
                )
            else:
                return GenerationResult(
                    prompt_id=prompt_id,
                    prompt=prompt,
                    image_path=None,
                    success=False,
                    error="保存失败",
                    latency=latency
                )
        else:
            return GenerationResult(
                prompt_id=prompt_id,
                prompt=prompt,
                image_path=None,
                success=False,
                error=b64_or_error or "生成失败",
                latency=latency
            )

    def generate_batch(self, prompts_df: pd.DataFrame,
                       desc: str = "生成中") -> List[GenerationResult]:
        """
        批量生成

        参数:
            prompts_df: 包含 prompt 的 DataFrame，需有列：
                       id, prompt, target_expression, target_skin_tone, target_gender
            desc: 进度条描述

        返回:
            生成结果列表
        """
        results = []

        # 构建参数列表
        tasks = []
        for _, row in prompts_df.iterrows():
            tasks.append({
                'prompt_id': row['id'],
                'prompt': row['prompt'],
                'target_expression': row.get('target_expression', 'unknown'),
                'target_skin_tone': row.get('target_skin_tone', 'unknown'),
                'target_gender': row.get('target_gender', 'unknown')
            })

        # 并发执行（控制速率）
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            futures = {
                executor.submit(
                    self.generate_single,
                    task['prompt_id'],
                    task['prompt'],
                    task['target_expression'],
                    task['target_skin_tone'],
                    task['target_gender']
                ): task
                for task in tasks
            }

            for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                result = future.result()
                results.append(result)

                # 记录失败
                if not result.success:
                    print(f"    [{result.prompt_id}] {result.error}")

        self.results = results
        return results

    def generate_from_csv(self, csv_path: str, desc: str = "生成中") -> List[GenerationResult]:
        """从 CSV 文件加载 prompt 并批量生成"""
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        return self.generate_batch(df, desc)

    def save_results(self, output_path: str = "results/generation_results.csv"):
        """保存生成结果到 CSV"""
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        df = pd.DataFrame([
            {
                'prompt_id': r.prompt_id,
                'prompt': r.prompt,
                'image_path': r.image_path,
                'success': r.success,
                'error': r.error,
                'latency': r.latency
            }
            for r in self.results
        ])

        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f" 生成结果已保存: {output_path}")

        # 统计
        success_count = sum(1 for r in self.results if r.success)
        print(f"   成功: {success_count}/{len(self.results)}")

        return df

    def get_statistics(self) -> Dict:
        """获取生成统计信息"""
        if not self.results:
            return {}

        total = len(self.results)
        success = sum(1 for r in self.results if r.success)
        failed = total - success
        avg_latency = sum(r.latency for r in self.results if r.success) / max(success, 1)

        # 按 prompt_id 前缀统计（如表情维度）
        expr_stats = {}
        for r in self.results:
            # 从 prompt_id 提取表情信息（如果 prompt_df 保留的话）
            # 这里简化处理
            pass

        return {
            'total': total,
            'success': success,
            'failed': failed,
            'success_rate': success / total if total > 0 else 0,
            'avg_latency': avg_latency
        }


# ==================== 预设配置 ====================

def get_config(backend: str = "gpt-image") -> GenerationConfig:
    """获取预设配置"""

    configs = {
        "gpt-image": GenerationConfig(
            backend="gpt-image",
            model="gpt-4o-image",
            output_dir="results/generated_images",
            batch_size=10,
            max_workers=3
        ),
        "dall-e": GenerationConfig(
            backend="dall-e",
            model="dall-e-3",
            output_dir="results/generated_images",
            batch_size=5,
            max_workers=1  # DALL-E 3 限流较严
        ),
        "ollama": GenerationConfig(
            backend="ollama",
            model="qwen3.5",
            output_dir="results/generated_images",
            batch_size=5,
            max_workers=2
        ),
        "minimax": GenerationConfig(
            backend="minimax",
            model="image-01",
            output_dir="results/generated_images",
            batch_size=5,
            max_workers=2
        )
    }

    return configs.get(backend, configs["gpt-image"])


# ==================== 使用示例 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="图像批量生成 Pipeline")
    parser.add_argument("--backend", "-b", default="gpt-image",
                        choices=["gpt-image", "dall-e", "minimax", "ollama"],
                        help="生成后端")
    parser.add_argument("--csv", "-c", default="benchmark/focused_benchmark.csv",
                        help="Prompt CSV 路径")
    parser.add_argument("--output", "-o", default="results/generation_results.csv",
                        help="结果输出路径")
    parser.add_argument("--workers", "-w", type=int, default=3,
                        help="并发数")
    args = parser.parse_args()

    # 初始化 Pipeline
    config = get_config(args.backend)
    config.max_workers = args.workers
    pipeline = GenerationPipeline(config)

    print(f" 开始批量生成 (后端: {args.backend})")
    print(f" Prompt 文件: {args.csv}")

    # 批量生成
    results = pipeline.generate_from_csv(args.csv, desc="生成图像")

    # 保存结果
    pipeline.save_results(args.output)

    # 打印统计
    stats = pipeline.get_statistics()
    print(f"\n 统计:")
    print(f"   总数: {stats['total']}")
    print(f"   成功: {stats['success']}")
    print(f"   失败: {stats['failed']}")
    print(f"   成功率: {stats['success_rate']:.1%}")
    print(f"   平均延迟: {stats['avg_latency']:.2f}s")
