import time
import logging
from functools import wraps


def timer(func):
    """计时装饰器，输出函数运行总时间（同时输出到控制台和日志文件）
    
    注意：由于日志系统在 run_task() 内部才配置，所以开始时的日志可能不会写入文件，
    但结束时的日志会写入到 work_dir/logs/eval_log.log 文件中。
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        
        # 开始时记录（可能还没有文件 handler，但会输出到控制台）
        msg_start = f"[Timer] 开始执行: {func.__name__}"
        print(msg_start)
        try:
            from evalscope.utils.logger import get_logger
            logger = get_logger()
            logger.info(msg_start)
        except Exception:
            pass
        
        try:
            result = func(*args, **kwargs)
            elapsed_time = time.time() - start_time
            hours = int(elapsed_time // 3600)
            minutes = int((elapsed_time % 3600) // 60)
            seconds = elapsed_time % 60
            msg_complete = f"[Timer] 执行完成: {func.__name__}"
            msg_time = f"[Timer] 总运行时间: {hours:02d}:{minutes:02d}:{seconds:06.3f} ({elapsed_time:.3f} 秒)"
            print(msg_complete)
            print(msg_time)
            
            # 函数执行完成后，日志系统应该已经配置好了，再次获取 logger 确保写入文件
            try:
                from evalscope.utils.logger import get_logger
                logger = get_logger()
                logger.info(msg_complete)
                logger.info(msg_time)
            except Exception:
                pass
            
            return result
        except Exception as e:
            elapsed_time = time.time() - start_time
            msg_error = f"[Timer] 执行出错: {func.__name__}"
            msg_time_error = f"[Timer] 运行时间: {elapsed_time:.3f} 秒"
            print(msg_error)
            print(msg_time_error)
            
            # 出错时也尝试写入日志
            try:
                from evalscope.utils.logger import get_logger
                logger = get_logger()
                logger.error(msg_error)
                logger.error(msg_time_error)
            except Exception:
                pass
            
            raise e
    return wrapper


def generate_collection():
    from evalscope.collections import CollectionSchema, DatasetInfo, WeightedSampler
    from evalscope.utils.io_utils import dump_jsonl_data

    schema = CollectionSchema(name='Qwen3', datasets=[
        CollectionSchema(name='English', datasets=[
            DatasetInfo(name='mmlu_pro', weight=1, task_type='exam', tags=['en'], args={'few_shot_num': 0}),
            DatasetInfo(name='mmlu_redux', weight=1, task_type='exam', tags=['en'], args={'few_shot_num': 0}),
            DatasetInfo(name='ifeval', weight=1, task_type='instruction', tags=['en'], args={'few_shot_num': 0}),
        ]),
        CollectionSchema(name='Chinese', datasets=[
            DatasetInfo(name='ceval', weight=1, task_type='exam', tags=['zh'], args={'few_shot_num': 0}),
            DatasetInfo(name='iquiz', weight=1, task_type='exam', tags=['zh'], args={'few_shot_num': 0}),
        ]),
        CollectionSchema(name='Code', datasets=[
            DatasetInfo(name='live_code_bench', weight=1, task_type='code', tags=['en'], args={'few_shot_num': 0, 'subset_list': ['v5_v6'], 'extra_params': {'start_date': '2025-01-01', 'end_date': '2025-04-30'}}),
        ]),
        CollectionSchema(name='Math&Science', datasets=[
            DatasetInfo(name='math_500', weight=1, task_type='math', tags=['en'], args={'few_shot_num': 0}),
            DatasetInfo(name='aime24', weight=1, task_type='math', tags=['en'], args={'few_shot_num': 0}),
            DatasetInfo(name='aime25', weight=1, task_type='math', tags=['en'], args={'few_shot_num': 0}),
            DatasetInfo(name='gpqa_diamond', weight=1, task_type='knowledge', tags=['en'], args={'few_shot_num': 0})
        ])
    ])

    # get the mixed data
    mixed_data = WeightedSampler(schema).sample(100000000)  # set a large number to ensure all datasets are sampled
    # dump the mixed data to a jsonl file
    dump_jsonl_data(mixed_data, 'outputs/qwen3_test.jsonl')


def run_test_think_serve(model_name, dataset_name):
    from evalscope import TaskConfig, run_task
    task_cfg = TaskConfig(
        model=model_name,
        api_url='http://localhost:8000/v1',
        eval_type='openai_api',
        datasets=[
            'data_collection',
        ],
        dataset_args={
            'data_collection': {
                'dataset_id': f'/data/var/workspace/projects/projects/evalscope/examples/benchmarks/{dataset_name}',
                'filters': {'remove_until': '</think>'}  # 过滤掉思考的内容
            }
        },
        eval_batch_size=192,  # 同步提高与vLLM的max-num-seqs一致，以获得最佳吞吐量
        generation_config={
            'max_tokens': 8196,  # 最大生成token数，建议设置为较大值避免输出截断
            'temperature': 0.8,  # 采样温度 (qwen 报告推荐值)
            'top_p': 0.7,  # top-p采样 (qwen 报告推荐值)
            'top_k': 20,  # top-k采样 (qwen 报告推荐值)
            'n': 1,  # 每个请求产生的回复数量
        },
        timeout=60000,  # 超时时间
        stream=False,  # 是否使用流式输出
        # limit=100,  # 设置为1000条数据进行测试
        work_dir=f'/data/var/workspace/projects/projects/evalscope/examples/outputs/{model_name}_slime_parameter_{time.strftime("%Y%m%d_%H%M%S")}'
    )

    run_task(task_cfg=task_cfg)


def run_test_think_local():
    from evalscope import TaskConfig, run_task
    task_cfg = TaskConfig(
        model='/data/var/workspace/projects/projects/Slime_project/models/Qwen3-4B_iter_0001199',
        model_args={"device_map":"cuda:0"},
        eval_type='llm_ckpt',
        datasets=[
            'data_collection',
        ],
        dataset_args={
            'data_collection': {
                'dataset_id': '/data/var/workspace/projects/projects/evalscope/examples/benchmarks/qwen3_rlhf_test.jsonl',
                'filters': {'remove_until': '</think>'}  # 过滤掉思考的内容
            }
        },
        eval_batch_size=128,
        generation_config={
            'max_tokens': 30000,  # 最大生成token数，建议设置为较大值避免输出截断
            'temperature': 0.6,  # 采样温度 (qwen 报告推荐值)
            'top_p': 0.95,  # top-p采样 (qwen 报告推荐值)
            'top_k': 20,  # top-k采样 (qwen 报告推荐值)
            'n': 1,  # 每个请求产生的回复数量
        },
        timeout=60000,  # 超时时间
        stream=True,  # 是否使用流式输出
    )

    run_task(task_cfg=task_cfg)


def run_test_no_think():
    from evalscope import TaskConfig, run_task
    task_cfg = TaskConfig(
        model='Qwen3-32B-no-think',
        api_url='http://127.0.0.1:8801/v1/chat/completions',
        eval_type='service',
        datasets=[
            'data_collection',
        ],
        dataset_args={
            'data_collection': {
                'dataset_id': 'evalscope/Qwen3-Test-Collection',
            }
        },
        eval_batch_size=128,
        generation_config={
            'max_tokens': 10000,  # 最大生成token数，建议设置为较大值避免输出截断
            'temperature': 0.7,  # 采样温度 (qwen 报告推荐值)
            'top_p': 0.8,  # top-p采样 (qwen 报告推荐值)
            'top_k': 20,  # top-k采样 (qwen 报告推荐值)
            'n': 1,  # 每个请求产生的回复数量
            'extra_body':{'chat_template_kwargs': {'enable_thinking': False}}  # 关闭思考模式
        },
        judge_worker_num=1,
        timeout=60000,  # 超时时间
        stream=True,  # 是否使用流式输出
        limit=10,  # 设置为1000条数据进行测试
    )

    run_task(task_cfg=task_cfg)

def run_math_thinking():
    from evalscope import TaskConfig, run_task
    task_cfg = TaskConfig(
        model='Qwen3-32B',
        api_url='http://127.0.0.1:8801/v1/chat/completions',
        eval_type='service',
        datasets=[
            'math_500',
        ],
        dataset_args={
            'math_500': {
                'filters': {'remove_until': '</think>'}
            }
        },
        eval_batch_size=128,
        generation_config={
            'max_tokens': 30000,  # 最大生成token数，建议设置为较大值避免输出截断
            'temperature': 0.6,  # 采样温度 (qwen 报告推荐值)
            'top_p': 0.95,  # top-p采样 (qwen 报告推荐值)
            'top_k': 20,  # top-k采样 (qwen 报告推荐值)
            'n': 1,  # 每个请求产生的回复数量
        },
        timeout=60000,
        stream=True
        # use_cache='outputs/20250427_234222'
    )
    run_task(task_cfg=task_cfg)


@timer
def main():
    """主函数，包装所有执行逻辑"""
    # model_name = 'Qwen3-4B_iter_0001889'
    model_name = 'Qwen3-30B-A3B'
    dataset_name = 'qwen3_rlhf_test_math_and_ceval.jsonl'
    # generate_collection()
    run_test_think_serve(model_name, dataset_name)
    # run_math_thinking()
    # run_test_no_think()


if __name__ == '__main__':
    main()
