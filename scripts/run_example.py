#!/usr/bin/env python3
"""
运行示例脚本
展示如何使用不同的测试脚本

作者: 刘思媛
日期: 2026-03-19
"""

import subprocess
import sys
import os

def check_dependencies():
    """检查依赖是否安装"""
    print("🔍 检查依赖...")
    
    required_packages = ['pandas', 'torch', 'transformers', 'sklearn', 'tqdm']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"  ✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"  ❌ {package}")
    
    if missing_packages:
        print(f"\n⚠️  缺少依赖: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    print("✅ 所有依赖已安装")
    return True

def run_script(script_name, description):
    """运行指定脚本"""
    print(f"\n🚀 {description}")
    print("=" * 60)
    
    if not os.path.exists(script_name):
        print(f"❌ 脚本不存在: {script_name}")
        return False
    
    try:
        result = subprocess.run([sys.executable, script_name], 
                               capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ 脚本运行成功")
            # 打印最后10行输出
            lines = result.stdout.strip().split('\n')
            for line in lines[-10:]:
                print(f"  {line}")
            return True
        else:
            print("❌ 脚本运行失败")
            print(f"错误信息:\n{result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ 运行脚本时出错: {e}")
        return False

def main():
    """主函数"""
    print("🎯 股票市场情感分析模型测试示例")
    print("=" * 60)
    
    # 检查依赖
    if not check_dependencies():
        print("\n请先安装依赖:")
        print("pip install -r requirements.txt")
        return
    
    print("\n📁 可用脚本:")
    print("1. lightweight_model_test.py - 轻量级模型测试（推荐首次运行）")
    print("2. test_qwen_minicpm.py - Qwen和MiniCPM零样本测试")
    print("3. model_test_script.py - 完整模型测试")
    
    print("\n🔧 运行测试...")
    
    # 运行轻量级测试（推荐首次运行）
    success = run_script(
        "lightweight_model_test.py",
        "运行轻量级模型测试"
    )
    
    if success:
        print("\n📊 测试结果保存在: lightweight_results/")
    
    print("\n💡 下一步建议:")
    print("1. 查看 lightweight_results/ 目录中的结果")
    print("2. 运行 test_qwen_minicpm.py 测试Qwen和MiniCPM模型")
    print("3. 修改脚本中的 sample_size 参数调整测试样本数")
    print("4. 查看 README_MODEL_TEST.md 获取详细指南")

if __name__ == "__main__":
    main()