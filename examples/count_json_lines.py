#!/usr/bin/env python3
"""
统计 JSON/JSONL 文件的行数
"""

import json
import sys
from pathlib import Path


def count_jsonl_lines(file_path: str) -> int:
    """
    统计 JSONL 文件的行数（每行一个 JSON 对象）
    
    Args:
        file_path: JSONL 文件路径
        
    Returns:
        文件行数
    """
    count = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                count += 1
    return count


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


def count_json_array_items(file_path: str) -> int:
    """
    统计 JSON 数组中元素的数量（适用于单个 JSON 文件，包含一个数组）
    
    Args:
        file_path: JSON 文件路径
        
    Returns:
        数组元素数量，如果不是数组则返回 -1
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        if isinstance(data, list):
            return len(data)
        else:
            return -1


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python count_json_lines.py <json_file_path> [--valid-only]")
        print("  --valid-only: 只统计有效的 JSON 对象（跳过解析失败的行）")
        sys.exit(1)
    
    file_path = sys.argv[1]
    valid_only = '--valid-only' in sys.argv
    
    if not Path(file_path).exists():
        print(f"错误: 文件不存在: {file_path}")
        sys.exit(1)
    
    # 判断是 JSONL 还是单个 JSON 文件
    if file_path.endswith('.jsonl') or file_path.endswith('.jsonl.txt'):
        # JSONL 格式
        if valid_only:
            count = count_valid_jsonl_lines(file_path)
            print(f"有效 JSON 对象数量: {count}")
        else:
            count = count_jsonl_lines(file_path)
            print(f"总行数: {count}")
    else:
        # 尝试作为单个 JSON 文件处理
        try:
            count = count_json_array_items(file_path)
            if count >= 0:
                print(f"JSON 数组元素数量: {count}")
            else:
                print("文件不是 JSON 数组格式，尝试作为 JSONL 处理...")
                count = count_jsonl_lines(file_path)
                print(f"总行数: {count}")
        except json.JSONDecodeError:
            print("无法解析为 JSON 文件，尝试作为 JSONL 处理...")
            count = count_jsonl_lines(file_path)
            print(f"总行数: {count}")

