import json
from typing import Dict, Iterator, List

from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.registry import register_dataset


@register_dataset('custom')
class CustomDatasetPlugin(DatasetPluginBase):
    """读取数据集并返回 prompt。"""

    def __init__(self, query_parameters: Arguments):
        super().__init__(query_parameters)

    def build_messages(self) -> Iterator[List[Dict]]:
        """构建消息列表。"""
        for item in self.dataset_line_by_line(self.query_parameters.dataset_path):
            try:
                # 解析 JSONL 格式的数据
                data = json.loads(item.strip())
                # 从 JSON 对象中提取 prompt 内容
                # 数据结构: {"prompt": {"input": [{"content": "...", "role": "user"}]}}
                if 'prompt' in data and 'input' in data['prompt']:
                    prompt_content = data['prompt']['input'][0]['content']
                    # 使用 check_prompt_length 方法检查长度（会使用 tokenizer 计算）
                    is_valid, _ = self.check_prompt_length(prompt_content)
                    if is_valid:
                        if self.query_parameters.apply_chat_template:
                            yield [{'role': 'user', 'content': prompt_content}]
                        else:
                            yield prompt_content
            except (json.JSONDecodeError, KeyError, IndexError) as e:
                # 跳过无效的数据行
                continue


def count_valid_jsonl_lines(file_path: str) -> int:
    """
    统计 JSONL 文件中有效 JSON 对象的数量
    
    Args:
        file_path: JSONL 文件路径
        
    Returns:
        有效 JSON 对象数量
    """
    count = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    json.loads(line)
                    count += 1
                except json.JSONDecodeError:
                    continue
    return count


def main(model_name, dataset_name, eval_full, vllm_depolyment_version):
    batch_sizes = [64, 128, 256, 2224]

    if eval_full:
        json_len = count_valid_jsonl_lines(f'/data/var/workspace/projects/projects/evalscope/examples/benchmarks/{dataset_name}')
        batch_sizes = [json_len//8, json_len//4, json_len//2, json_len]

    task_cfg = Arguments(
        parallel=[32, 64, 128, 256],
        number=batch_sizes,
        model=model_name,
        url='http://127.0.0.1:8000/v1/chat/completions',
        api='openai',
        dataset='custom',
        dataset_path=f'/data/var/workspace/projects/projects/evalscope/examples/benchmarks/{dataset_name}',
        min_tokens=1024,
        max_tokens=8196,
        prefix_length=0,
        # 注意: min_prompt_length 和 max_prompt_length 是基于 token 数量的限制
        # 如果设置为相同的值（如 1024），则只接受恰好 1024 tokens 的 prompt
        # 实际数据的 token 长度约为 100-200，所以这里设置为更合理的范围
        # 如果确实需要恰好 1024 tokens，请确保数据符合要求
        min_prompt_length=0,  # 不限制最小长度，接受所有数据
        max_prompt_length=10000,  # 设置一个较大的上限
        tokenizer_path=f'/data/var/workspace/projects/projects/Slime_project/models/{model_name}',
        extra_args={'ignore_eos': True},
        temperature=0.8,
        top_p=0.7,
        top_k=20,
        outputs_dir=f'/data/var/workspace/projects/projects/evalscope/examples/outputs/{model_name}_{dataset_name}_{vllm_depolyment_version}_perf',
    )
    results = run_perf_benchmark(task_cfg)


if __name__ == '__main__':
    model_name = 'Qwen3-30B-A3B'
    dataset_name = 'qwen3_rlhf_test_math_and_ceval.jsonl'
    eval_full = False
    vllm_depolyment_version = 'v2'
    main(model_name, dataset_name, eval_full, vllm_depolyment_version)