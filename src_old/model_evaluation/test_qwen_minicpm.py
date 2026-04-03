#!/usr/bin/env python3
"""
Qwen3.5-0.8B和MiniCPM4-0.5B模型测试脚本
使用零样本分类方法测试股票市场情感分析

作者: 刘思媛
日期: 2026-03-19
"""

import pandas as pd
import numpy as np
import torch
import warnings
import time
import json
import os
from datetime import datetime
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

# 忽略警告
warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

class ZeroShotModelTester:
    """零样本分类模型测试器"""
    
    def __init__(self, test_file='stock_test_cleaned.csv', sample_size=20):
        """
        初始化测试器
        
        Args:
            test_file: 测试数据集文件路径
            sample_size: 测试样本数
        """
        self.test_file = test_file
        self.sample_size = sample_size
        
        # 加载测试数据
        self.test_data = self.load_test_data()
        
        # 候选标签
        self.candidate_labels = ["negative", "neutral", "positive"]
        
        # 模型配置
        self.models_config = {
            'Qwen2.5-0.5B-Instruct': {
                'model_id': 'Qwen/Qwen2.5-0.5B-Instruct',
                'description': 'Qwen 2.5 0.5B指令微调模型',
                'use_zero_shot': True
            },
            'MiniCPM4-0.5B': {
                'model_id': 'openbmb/MiniCPM4-0.5B',
                'description': 'MiniCPM4 0.5B多模态模型',
                'use_zero_shot': True
            },
            'facebook/bart-large-mnli': {
                'model_id': 'facebook/bart-large-mnli',
                'description': 'BART-large在MNLI上微调，适合零样本分类',
                'use_zero_shot': True
            }
        }
        
        # 结果存储
        self.results = {}
    
    def load_test_data(self):
        """加载测试数据集"""
        print(f"📥 加载测试数据集: {self.test_file}")
        df = pd.read_csv(self.test_file, encoding='utf-8')
        
        # 随机选择样本
        if self.sample_size and self.sample_size < len(df):
            df = df.sample(n=self.sample_size, random_state=SEED)
        
        print(f"📊 使用 {len(df)} 个样本进行测试")
        print(f"📋 情感标签分布:")
        print(df['text_sentiment'].value_counts().sort_index())
        
        return df
    
    def map_label_to_text(self, label_num):
        """将数字标签映射为文本"""
        label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        return label_map.get(label_num, 'neutral')
    
    def map_text_to_label(self, label_text):
        """将文本标签映射为数字"""
        label_text = label_text.lower()
        if 'negative' in label_text:
            return 0
        elif 'positive' in label_text:
            return 2
        else:
            return 1  # 默认为中性
    
    def test_zero_shot_model(self, model_name):
        """测试零样本分类模型"""
        from transformers import pipeline
        
        config = self.models_config[model_name]
        
        print(f"\n🤖 加载模型: {model_name}")
        print(f"📝 描述: {config['description']}")
        
        try:
            # 创建零样本分类pipeline
            classifier = pipeline(
                "zero-shot-classification",
                model=config['model_id'],
                device=-1  # 使用CPU
            )
            
            print(f"✅ 模型加载成功")
            
            # 预测
            predictions = []
            true_labels = self.test_data['text_sentiment'].tolist()
            true_labels_text = [self.map_label_to_text(label) for label in true_labels]
            
            print("📈 开始零样本分类预测...")
            start_time = time.time()
            
            for idx, row in tqdm(self.test_data.iterrows(), total=len(self.test_data), desc="预测"):
                text = row['text']
                
                try:
                    # 零样本分类
                    result = classifier(
                        text,
                        candidate_labels=self.candidate_labels,
                        multi_label=False
                    )
                    
                    # 获取预测标签
                    pred_label = result['labels'][0]  # 最高置信度的标签
                    pred_label_num = self.map_text_to_label(pred_label)
                    predictions.append(pred_label_num)
                    
                except Exception as e:
                    print(f"⚠️  预测失败: {e}")
                    predictions.append(1)  # 失败时返回中性
            
            end_time = time.time()
            inference_time = end_time - start_time
            
            # 计算指标
            accuracy = accuracy_score(true_labels, predictions)
            
            # 分类报告
            class_report = classification_report(
                true_labels, predictions,
                target_names=['negative', 'neutral', 'positive'],
                output_dict=True
            )
            
            # 存储结果
            self.results[model_name] = {
                'accuracy': accuracy,
                'inference_time': inference_time,
                'avg_time_per_sample': inference_time / len(self.test_data),
                'predictions': predictions,
                'true_labels': true_labels,
                'true_labels_text': true_labels_text,
                'classification_report': class_report,
                'sample_size': len(self.test_data),
                'model_description': config['description']
            }
            
            print(f"✅ 模型 {model_name} 测试完成")
            print(f"  准确率: {accuracy:.4f}")
            print(f"  推理时间: {inference_time:.2f}秒")
            print(f"  平均每样本: {inference_time/len(self.test_data):.4f}秒")
            
            return self.results[model_name]
            
        except Exception as e:
            print(f"❌ 加载或测试模型失败: {e}")
            return None
    
    def test_all_models(self):
        """测试所有模型"""
        print("\n" + "=" * 60)
        print("🚀 开始零样本分类模型测试")
        print("=" * 60)
        
        for model_name in self.models_config.keys():
            self.test_zero_shot_model(model_name)
        
        # 打印比较结果
        self.print_comparison()
        
        # 保存结果
        self.save_results()
    
    def print_comparison(self):
        """打印比较结果"""
        print("\n" + "=" * 60)
        print("📊 模型比较结果")
        print("=" * 60)
        
        if not self.results:
            print("❌ 没有测试结果")
            return
        
        print(f"{'模型':<30} {'准确率':<10} {'推理时间':<12} {'样本数':<10}")
        print("-" * 60)
        
        for model_name, result in self.results.items():
            print(f"{model_name:<30} {result['accuracy']:.4f}    "
                  f"{result['inference_time']:.2f}秒     "
                  f"{result['sample_size']:<10}")
    
    def save_results(self):
        """保存测试结果"""
        os.makedirs('zero_shot_results', exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存详细结果
        results_file = f'zero_shot_results/zero_shot_test_{timestamp}.json'
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        # 生成详细报告
        self.generate_detailed_report(timestamp)
        
        print(f"\n💾 结果已保存到 zero_shot_results/ 目录")
    
    def generate_detailed_report(self, timestamp):
        """生成详细报告"""
        report_file = f'zero_shot_results/detailed_report_{timestamp}.md'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 零样本分类模型测试报告\n\n")
            f.write(f"**测试时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**测试数据集**: {self.test_file}\n")
            f.write(f"**测试样本数**: {len(self.test_data)}\n")
            f.write(f"**候选标签**: {', '.join(self.candidate_labels)}\n\n")
            
            f.write("## 测试结果摘要\n\n")
            
            # 创建结果表格
            f.write("| 模型 | 准确率 | 推理时间 | 平均每样本时间 | 描述 |\n")
            f.write("|------|--------|----------|----------------|------|\n")
            
            for model_name, result in self.results.items():
                f.write(f"| {model_name} | {result['accuracy']:.4f} | "
                       f"{result['inference_time']:.2f}秒 | "
                       f"{result['avg_time_per_sample']:.4f}秒 | "
                       f"{result['model_description']} |\n")
            
            f.write("\n## 详细结果\n\n")
            
            for model_name, result in self.results.items():
                f.write(f"### {model_name}\n\n")
                f.write(f"**描述**: {result['model_description']}\n\n")
                f.write(f"**准确率**: {result['accuracy']:.4f}\n\n")
                f.write(f"**推理时间**: {result['inference_time']:.2f}秒\n\n")
                f.write(f"**平均每样本时间**: {result['avg_time_per_sample']:.4f}秒\n\n")
                
                # 分类报告
                f.write("**分类报告**:\n\n")
                report = result['classification_report']
                
                f.write("| 类别 | 精确率 | 召回率 | F1分数 | 支持数 |\n")
                f.write("|------|--------|--------|--------|--------|\n")
                
                for label in ['negative', 'neutral', 'positive']:
                    if label in report:
                        f.write(f"| {label} | {report[label]['precision']:.3f} | "
                               f"{report[label]['recall']:.3f} | "
                               f"{report[label]['f1-score']:.3f} | "
                               f"{int(report[label]['support'])} |\n")
                
                f.write(f"| **加权平均** | {report['weighted avg']['precision']:.3f} | "
                       f"{report['weighted avg']['recall']:.3f} | "
                       f"{report['weighted avg']['f1-score']:.3f} | "
                       f"{int(report['weighted avg']['support'])} |\n\n")
                
                # 预测示例
                f.write("**预测示例（前5个）**:\n\n")
                f.write("| 文本片段 | 真实标签 | 预测标签 | 是否正确 |\n")
                f.write("|----------|----------|----------|----------|\n")
                
                for i in range(min(5, len(self.test_data))):
                    text = self.test_data.iloc[i]['text']
                    true_label = result['true_labels_text'][i]
                    pred_label = self.map_label_to_text(result['predictions'][i])
                    is_correct = "✅" if result['true_labels'][i] == result['predictions'][i] else "❌"
                    
                    # 截断文本
                    text_preview = text[:50] + "..." if len(text) > 50 else text
                    
                    f.write(f"| {text_preview} | {true_label} | {pred_label} | {is_correct} |\n")
                
                f.write("\n---\n\n")
        
        print(f"📄 详细报告: {report_file}")

def main():
    """主函数"""
    print("🚀 Qwen3.5-0.8B和MiniCPM4-0.5B零样本分类测试")
    print("=" * 60)
    
    # 初始化测试器
    tester = ZeroShotModelTester(
        test_file='stock_test.csv',
        sample_size=20  # 使用20个样本进行测试（减少下载和计算时间）
    )
    
    # 运行测试
    tester.test_all_models()
    
    print("\n✅ 测试完成！")
    print("\n📋 使用说明:")
    print("1. 首次运行会自动下载模型（需要网络连接）")
    print("2. 结果保存在 zero_shot_results/ 目录")
    print("3. 可以修改 sample_size 参数调整测试样本数")
    print("4. 可以添加更多模型到 models_config 字典中")

if __name__ == "__main__":
    main()