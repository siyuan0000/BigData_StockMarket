#!/usr/bin/env python3
"""
安全清理临时文件
"""

import os
import shutil

def clean_temp_files():
    """清理临时文件"""
    print("🧹 清理临时文件...")
    
    # 要删除的文件和目录
    temp_items = [
        '__pycache__',
        '.DS_Store',
        '.Rhistory'
    ]
    
    for item in temp_items:
        if os.path.exists(item):
            try:
                if os.path.isdir(item):
                    shutil.rmtree(item)
                    print(f"✅ 删除目录: {item}")
                else:
                    os.remove(item)
                    print(f"✅ 删除文件: {item}")
            except Exception as e:
                print(f"⚠️  无法删除 {item}: {e}")
    
    print("✅ 临时文件清理完成")

if __name__ == "__main__":
    clean_temp_files()