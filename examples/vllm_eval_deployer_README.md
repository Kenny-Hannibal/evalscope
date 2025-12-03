# vLLM 多模型按需部署管理器 - 顺序评测场景

专为顺序评测场景设计的多模型部署管理器，支持：
- ✅ 多个模型配置，每个模型一个端口
- ✅ 按需启动模型服务（只有被调用时才加载到显存）
- ✅ 自动等待服务就绪
- ✅ 评测完成后停止服务释放显存

## 快速开始

### 1. 导入部署管理器

```python
from vllm_eval_deployer import VLLMEvalDeployer
```

### 2. 初始化并注册模型

```python
# 创建部署管理器（从端口8800开始）
deployer = VLLMEvalDeployer(base_port=8800)

# 注册多个模型（不立即加载）
deployer.register_model(
    model_name='qwen3-4b-iter-1199',
    model_path='/data/var/workspace/projects/projects/Slime_project/models/Qwen3-4B_iter_0001199',
    gpu_memory_utilization=0.45,
    max_model_len=8192,
    cuda_visible_devices="0"
)

deployer.register_model(
    model_name='qwen2.5-7b',
    model_path='Qwen/Qwen2.5-7B-Instruct',
    gpu_memory_utilization=0.45,
    max_model_len=8192,
    cuda_visible_devices="0"
)

# 查看已注册的模型
deployer.list_models()
```

### 3. 顺序评测流程

```python
from evalscope import TaskConfig, run_task

# 定义要评测的模型列表
models_to_eval = ['qwen3-4b-iter-1199', 'qwen2.5-7b']

for model_name in models_to_eval:
    print(f"\n{'='*80}")
    print(f"开始评测模型: {model_name}")
    print(f"{'='*80}\n")
    
    # 1. 启动模型服务（按需加载到显存）
    api_url = deployer.start_model(model_name)
    print(f"模型服务已启动，API地址: {api_url}\n")
    
    # 2. 运行评测任务
    task_cfg = TaskConfig(
        model=model_name,  # 模型名称
        api_url=api_url,   # 使用部署管理器返回的API地址
        eval_type='service',
        datasets=['data_collection'],
        dataset_args={
            'data_collection': {
                'dataset_id': '/path/to/your/dataset.jsonl',
                'filters': {'remove_until': '</think>'}
            }
        },
        eval_batch_size=128,
        generation_config={
            'max_tokens': 30000,
            'temperature': 0.6,
            'top_p': 0.95,
            'top_k': 20,
            'n': 1,
        },
        timeout=60000,
        stream=True,
    )
    
    try:
        run_task(task_cfg=task_cfg)
        print(f"\n✅ 模型 {model_name} 评测完成")
    except Exception as e:
        print(f"\n❌ 模型 {model_name} 评测失败: {e}")
    finally:
        # 3. 停止模型服务（释放显存）
        deployer.stop_model(model_name)
        print(f"模型 {model_name} 已停止，显存已释放\n")
```

### 4. 清理资源

```python
# 评测完成后，清理所有运行中的模型
deployer.cleanup()
```

## 完整示例

```python
from vllm_eval_deployer import VLLMEvalDeployer
from evalscope import TaskConfig, run_task

def run_multi_model_eval():
    # 初始化部署管理器
    deployer = VLLMEvalDeployer(base_port=8800)
    
    # 注册所有要评测的模型
    deployer.register_model(
        model_name='qwen3-4b-iter-1199',
        model_path='/data/var/workspace/projects/projects/Slime_project/models/Qwen3-4B_iter_0001199',
        gpu_memory_utilization=0.45,
        max_model_len=8192,
        cuda_visible_devices="0"
    )
    
    deployer.register_model(
        model_name='qwen2.5-7b',
        model_path='Qwen/Qwen2.5-7B-Instruct',
        gpu_memory_utilization=0.45,
        max_model_len=8192,
        cuda_visible_devices="0"
    )
    
    # 显示已注册的模型
    deployer.list_models()
    
    # 顺序评测每个模型
    models_to_eval = ['qwen3-4b-iter-1199', 'qwen2.5-7b']
    
    for model_name in models_to_eval:
        print(f"\n{'='*80}")
        print(f"开始评测模型: {model_name}")
        print(f"{'='*80}\n")
        
        try:
            # 启动模型服务
            api_url = deployer.start_model(model_name)
            
            # 运行评测
            task_cfg = TaskConfig(
                model=model_name,
                api_url=api_url,
                eval_type='service',
                datasets=['data_collection'],
                dataset_args={
                    'data_collection': {
                        'dataset_id': '/data/var/workspace/projects/projects/evalscope/examples/benchmarks/qwen3_rlhf_test.jsonl',
                        'filters': {'remove_until': '</think>'}
                    }
                },
                eval_batch_size=128,
                generation_config={
                    'max_tokens': 30000,
                    'temperature': 0.6,
                    'top_p': 0.95,
                    'top_k': 20,
                    'n': 1,
                },
                timeout=60000,
                stream=True,
            )
            
            run_task(task_cfg=task_cfg)
            print(f"\n✅ 模型 {model_name} 评测完成")
            
        except Exception as e:
            print(f"\n❌ 模型 {model_name} 评测失败: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 停止模型服务释放显存
            deployer.stop_model(model_name)
            print(f"模型 {model_name} 已停止\n")
    
    # 清理
    deployer.cleanup()
    print("所有评测任务完成！")

if __name__ == '__main__':
    run_multi_model_eval()
```

## API 参考

### VLLMEvalDeployer

#### `__init__(base_port: int = 8800)`
初始化部署管理器。

**参数：**
- `base_port`: 起始端口号，每个模型会分配递增的端口

#### `register_model(model_name, model_path, ...)`
注册一个模型配置（不立即加载）。

**参数：**
- `model_name`: 模型名称（用于标识）
- `model_path`: 模型路径或model_id（如 'Qwen/Qwen2.5-7B-Instruct' 或本地路径）
- `gpu_memory_utilization`: GPU显存使用率（建议每个模型不超过0.45）
- `max_model_len`: 最大模型长度
- `tensor_parallel_size`: 张量并行大小
- `cuda_visible_devices`: 使用的GPU设备（如 "0" 或 "0,1"）
- `**kwargs`: 其他vLLM参数

**返回：** 分配的端口号

#### `start_model(model_name, wait_ready=True, timeout=600)`
启动指定模型的服务（按需加载到显存）。

**参数：**
- `model_name`: 要启动的模型名称
- `wait_ready`: 是否等待服务就绪
- `timeout`: 等待超时时间（秒）

**返回：** API地址（如 `http://127.0.0.1:8800/v1/chat/completions`）

#### `stop_model(model_name, force=False)`
停止指定模型的服务（从显存卸载）。

**参数：**
- `model_name`: 要停止的模型名称
- `force`: 是否强制终止

#### `get_model_info(model_name)`
获取模型信息（包括API地址和运行状态）。

**返回：** 包含模型配置和状态的字典

#### `list_models()`
列出所有注册的模型及其状态。

#### `cleanup()`
清理所有运行中的模型。

## 注意事项

1. **显存管理**：每个模型的 `gpu_memory_utilization` 建议不超过 0.45，留出余量给系统和其他进程。

2. **端口分配**：每个模型会自动分配递增的端口号，从 `base_port` 开始。

3. **顺序评测**：由于是顺序评测，同一时间只有一个模型在显存中，可以最大化利用GPU资源。

4. **服务就绪**：`start_model()` 默认会等待服务就绪（最多600秒），确保模型加载完成后再开始评测。

5. **错误处理**：建议使用 try-finally 确保即使评测失败也能正确停止模型服务。

6. **多GPU支持**：如果使用多GPU，设置 `tensor_parallel_size` 和 `cuda_visible_devices` 参数。

## 优势

相比直接使用 `eval_type='llm_ckpt'` 的方式：

- ✅ **更高效**：使用vLLM API服务，推理速度更快
- ✅ **更灵活**：可以轻松切换不同模型进行评测
- ✅ **更省显存**：顺序评测时，同一时间只有一个模型在显存中
- ✅ **更稳定**：服务化部署，避免重复加载模型的开销

