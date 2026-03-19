#!/usr/bin/env python3
"""
清理临时CSV文件
"""

import os

def clean_temp_csv():
    """清理临时CSV文件"""
    print("🧹 清理临时CSV文件...")
    
    temp_dir = "08_临时文件"
    files_to_delete = [
        "stock_test_cleaned.csv",
        "stock_test.csv"
    ]
    
    for file in files_to_delete:
        file_path = os.path.join(temp_dir, file)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                print(f"✅ 删除: {file_path}")
            except Exception as e:
                print(f"⚠️  无法删除 {file_path}: {e}")
        else:
            print(f"ℹ️  文件不存在: {file_path}")
    
    print("✅ 临时CSV文件清理完成")

if __name__ == "__main__":
    clean_temp_csv()