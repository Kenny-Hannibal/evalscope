"""
vLLM 多模型按需部署管理器 - 专用于顺序评测场景

特点：
1. 支持多个模型配置，每个模型一个端口
2. 按需启动模型服务（只有被调用时才加载到显存）
3. 自动等待服务就绪
4. 支持顺序评测场景（评测完一个模型后可以停止，再启动下一个）
"""

import os
import subprocess
import time
import requests
from typing import Dict, Optional, List
from pathlib import Path


class VLLMEvalDeployer:
    """
    vLLM评测部署管理器
    
    专为顺序评测场景设计：
    - 注册多个模型配置（不立即加载）
    - 按需启动模型服务（评测时启动）
    - 自动等待服务就绪
    - 支持评测完成后停止服务释放显存
    """
    
    def __init__(self, base_port: int = 8800):
        """
        初始化部署管理器
        
        Args:
            base_port: 起始端口号，每个模型会分配递增的端口
        """
        self.base_port = base_port
        self.models: Dict[str, dict] = {}
        self.processes: Dict[str, subprocess.Popen] = {}
        self.current_port = base_port
    
    def register_model(
        self,
        model_name: str,
        model_path: str,
        gpu_memory_utilization: float = 0.45,
        max_model_len: int = 8192,
        tensor_parallel_size: int = 1,
        cuda_visible_devices: str = "0",
        **kwargs
    ):
        """
        注册一个模型配置（不立即加载）
        
        Args:
            model_name: 模型名称（用于标识）
            model_path: 模型路径或model_id（如 'Qwen/Qwen2.5-7B-Instruct' 或本地路径）
            gpu_memory_utilization: GPU显存使用率（建议每个模型不超过0.45）
            max_model_len: 最大模型长度
            tensor_parallel_size: 张量并行大小
            cuda_visible_devices: 使用的GPU设备（如 "0" 或 "0,1"）
            **kwargs: 其他vLLM参数
        """
        port = self.current_port
        self.current_port += 1
        
        self.models[model_name] = {
            'model_path': model_path,
            'port': port,
            'gpu_memory_utilization': gpu_memory_utilization,
            'max_model_len': max_model_len,
            'tensor_parallel_size': tensor_parallel_size,
            'cuda_visible_devices': cuda_visible_devices,
            'served_model_name': kwargs.get('served_model_name', model_name),
            **kwargs
        }
        print(f"✓ 注册模型: {model_name} -> 端口: {port}")
        return port
    
    def start_model(self, model_name: str, wait_ready: bool = True, timeout: int = 600):
        """
        启动指定模型的服务（按需加载到显存）
        
        Args:
            model_name: 要启动的模型名称
            wait_ready: 是否等待服务就绪
            timeout: 等待超时时间（秒）
        
        Returns:
            api_url: 模型服务的API地址
        """
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 未注册，请先调用 register_model()")
        
        if model_name in self.processes:
            process = self.processes[model_name]
            if process.poll() is None:  # 进程仍在运行
                print(f"⚠ 模型 {model_name} 已在运行中")
                return self._get_api_url(model_name)
            else:  # 进程已退出，清理并重启
                print(f"⚠ 模型 {model_name} 进程已退出，重新启动...")
                del self.processes[model_name]
        
        config = self.models[model_name]
        port = config['port']
        
        # 构建vLLM启动命令
        cmd = [
            'python', '-m', 'vllm.entrypoints.openai.api_server',
            '--model', config['model_path'],
            '--served-model-name', config['served_model_name'],
            '--port', str(port),
            '--tensor-parallel-size', str(config['tensor_parallel_size']),
            '--gpu-memory-utilization', str(config['gpu_memory_utilization']),
            '--max-model-len', str(config['max_model_len']),
            '--trust-remote-code',
        ]
        
        # 添加其他参数
        for key, value in config.items():
            if key not in ['model_path', 'port', 'gpu_memory_utilization', 
                          'max_model_len', 'tensor_parallel_size', 'served_model_name',
                          'cuda_visible_devices']:
                if isinstance(value, bool) and value:
                    cmd.append(f'--{key.replace("_", "-")}')
                elif not isinstance(value, bool):
                    cmd.append(f'--{key.replace("_", "-")}')
                    cmd.append(str(value))
        
        # 设置环境变量
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = config['cuda_visible_devices']
        env['VLLM_USE_MODELSCOPE'] = 'True'
        
        print(f"\n🚀 启动模型: {model_name}")
        print(f"   模型路径: {config['model_path']}")
        print(f"   端口: {port}")
        print(f"   GPU: {config['cuda_visible_devices']}")
        print(f"   显存使用率: {config['gpu_memory_utilization']}")
        
        # 启动进程
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        self.processes[model_name] = process
        print(f"✓ 进程已启动 (PID: {process.pid})")
        
        # 等待服务就绪
        if wait_ready:
            print(f"⏳ 等待服务就绪（最多等待 {timeout} 秒）...")
            if self._wait_for_ready(model_name, timeout):
                print(f"✅ 模型 {model_name} 服务已就绪！")
            else:
                print(f"❌ 模型 {model_name} 服务启动超时或失败")
                raise RuntimeError(f"模型 {model_name} 服务启动失败")
        
        return self._get_api_url(model_name)
    
    def _wait_for_ready(self, model_name: str, timeout: int = 600) -> bool:
        """等待模型服务就绪"""
        config = self.models[model_name]
        api_url = f"http://127.0.0.1:{config['port']}/v1/models"
        
        start_time = time.time()
        while time.time() - start_time < timeout:
            # 检查进程是否还在运行
            if model_name in self.processes:
                process = self.processes[model_name]
                if process.poll() is not None:
                    # 进程已退出，读取错误信息
                    stdout, _ = process.communicate()
                    print(f"❌ 进程退出，错误信息:\n{stdout}")
                    return False
            
            # 尝试连接API
            try:
                response = requests.get(api_url, timeout=5)
                if response.status_code == 200:
                    return True
            except requests.exceptions.RequestException:
                pass
            
            time.sleep(2)
            print(".", end="", flush=True)
        
        print()  # 换行
        return False
    
    def _get_api_url(self, model_name: str) -> str:
        """获取模型的API地址"""
        config = self.models[model_name]
        return f"http://127.0.0.1:{config['port']}/v1/chat/completions"
    
    def stop_model(self, model_name: str, force: bool = False):
        """
        停止指定模型的服务（从显存卸载）
        
        Args:
            model_name: 要停止的模型名称
            force: 是否强制终止
        """
        if model_name not in self.processes:
            print(f"⚠ 模型 {model_name} 未在运行")
            return
        
        process = self.processes[model_name]
        
        print(f"\n🛑 停止模型: {model_name}")
        
        if force:
            process.kill()
        else:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                print(f"⚠ 模型 {model_name} 未在30秒内停止，强制终止...")
                process.kill()
                process.wait()
        
        del self.processes[model_name]
        print(f"✓ 模型 {model_name} 已停止（已从显存卸载）")
    
    def get_model_info(self, model_name: str) -> dict:
        """获取模型信息（包括API地址）"""
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 未注册")
        
        config = self.models[model_name].copy()
        config['api_url'] = self._get_api_url(model_name)
        config['is_running'] = model_name in self.processes and \
                              self.processes[model_name].poll() is None
        return config
    
    def list_models(self):
        """列出所有注册的模型及其状态"""
        print("\n📋 已注册的模型:")
        print("-" * 80)
        for name, config in self.models.items():
            is_running = name in self.processes and \
                        self.processes[name].poll() is None
            status = "🟢 运行中" if is_running else "⚪ 未启动"
            print(f"  {name:20s} | {status:10s} | 端口: {config['port']:5d} | "
                  f"API: {self._get_api_url(name)}")
        print("-" * 80)
    
    def cleanup(self):
        """清理所有运行中的模型"""
        print("\n🧹 清理所有模型服务...")
        for model_name in list(self.processes.keys()):
            self.stop_model(model_name, force=True)


# 使用示例
if __name__ == '__main__':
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
    
    deployer.list_models()
    
    print("\n" + "="*80)
    print("使用说明:")
    print("1. 调用 deployer.start_model('model_name') 来按需加载模型")
    print("2. 获取API地址: deployer.get_model_info('model_name')['api_url']")
    print("3. 评测完成后调用 deployer.stop_model('model_name') 来卸载模型释放显存")
    print("4. 只有被调用的模型才会占用显存")
    print("="*80)

