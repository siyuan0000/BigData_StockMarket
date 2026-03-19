#!/usr/bin/env python3
"""
删除.DS_Store文件
"""

import os

def remove_ds_store():
    """删除.DS_Store文件"""
    print("🗑️  删除.DS_Store文件...")
    
    ds_store_path = '.DS_Store'
    if os.path.exists(ds_store_path):
        try:
            os.remove(ds_store_path)
            print(f"✅ 删除文件: {ds_store_path}")
        except Exception as e:
            print(f"⚠️  无法删除 {ds_store_path}: {e}")
    else:
        print(f"ℹ️  文件不存在: {ds_store_path}")
    
    print("✅ .DS_Store文件清理完成")

if __name__ == "__main__":
    remove_ds_store()