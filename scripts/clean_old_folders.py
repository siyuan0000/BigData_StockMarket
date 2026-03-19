#!/usr/bin/env python3
"""
清理旧的中文文件夹
"""

import os
import shutil

def clean_old_folders():
    """清理旧的中文文件夹"""
    print("🧹 清理旧的中文文件夹...")
    
    old_folders = [
        "00_原始数据",
        "01_清理数据",
        "02_处理脚本",
        "03_模型评估",
        "04_训练脚本",
        "05_评估结果",
        "06_最终报告",
        "07_文档资料"
    ]
    
    for folder in old_folders:
        if os.path.exists(folder):
            try:
                # 检查文件夹是否为空
                if os.path.isdir(folder):
                    if not os.listdir(folder):
                        os.rmdir(folder)
                        print(f"✅ 删除空文件夹: {folder}")
                    else:
                        print(f"⚠️  文件夹非空，跳过: {folder}")
                else:
                    print(f"ℹ️  不是文件夹: {folder}")
            except Exception as e:
                print(f"⚠️  无法删除 {folder}: {e}")
        else:
            print(f"ℹ️  文件夹不存在: {folder}")
    
    print("✅ 旧文件夹清理完成")

if __name__ == "__main__":
    clean_old_folders()