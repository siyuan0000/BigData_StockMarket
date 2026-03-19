#!/usr/bin/env python3
"""
轻量级股票市场情感分析模型测试脚本
使用较小的样本和更简单的评估方法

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

class LightweightModelTester:
    """轻量级模型测试器"""
    
    def __init__(self, test_file='stock_test_cleaned.csv', sample_size=30):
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
        
        # 情感标签映射
        self.label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        
        # 模型配置（使用较小的模型或本地模型）
        self.models_config = {
            'distilbert-base-uncased': {
                'model_id': 'distilbert-base-uncased',
                'type': 'classifier',
                'description': '轻量级BERT模型'
            },
            'roberta-base': {
                'model_id': 'roberta-base',
                'type': 'classifier',
                'description': 'RoBERTa基础模型'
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
    
    def load_model(self, model_name):
        """加载模型"""
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
        
        config = self.models_config[model_name]
        
        print(f"🤖 加载模型: {model_name} ({config['description']})")
        
        try:
            # 使用pipeline简化
            if config['type'] == 'classifier':
                classifier = pipeline(
                    "text-classification",
                    model=config['model_id'],
                    tokenizer=config['model_id'],
                    device=-1  # 使用CPU
                )
                return classifier
            else:
                raise ValueError(f"不支持的模型类型: {config['type']}")
                
        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            return None
    
    def map_sentiment_label(self, label_str):
        """映射情感标签到数字"""
        label_str = label_str.lower()
        if 'negative' in label_str or 'neg' in label_str:
            return 0
        elif 'positive' in label_str or 'pos' in label_str:
            return 2
        else:
            return 1  # 默认为中性
    
    def test_model(self, model_name):
        """测试指定模型"""
        print(f"\n🔍 开始测试模型: {model_name}")
        
        # 加载模型
        model = self.load_model(model_name)
        if model is None:
            return None
        
        # 预测
        predictions = []
        true_labels = self.test_data['text_sentiment'].tolist()
        
        print("📈 开始预测...")
        start_time = time.time()
        
        for idx, row in tqdm(self.test_data.iterrows(), total=len(self.test_data), desc="预测"):
            text = row['text']
            
            try:
                # 使用pipeline预测
                result = model(text, truncation=True, max_length=512)
                
                # 获取预测标签
                pred_label_str = result[0]['label']
                pred_label = self.map_sentiment_label(pred_label_str)
                predictions.append(pred_label)
                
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
            'classification_report': class_report,
            'sample_size': len(self.test_data)
        }
        
        print(f"✅ 模型 {model_name} 测试完成")
        print(f"  准确率: {accuracy:.4f}")
        print(f"  推理时间: {inference_time:.2f}秒")
        print(f"  平均每样本: {inference_time/len(self.test_data):.4f}秒")
        
        return self.results[model_name]
    
    def run_all_tests(self):
        """运行所有测试"""
        print("\n" + "=" * 60)
        print("🚀 开始轻量级模型测试")
        print("=" * 60)
        
        for model_name in self.models_config.keys():
            self.test_model(model_name)
        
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
        
        print(f"{'模型':<25} {'准确率':<10} {'推理时间':<12} {'样本数':<10}")
        print("-" * 60)
        
        for model_name, result in self.results.items():
            print(f"{model_name:<25} {result['accuracy']:.4f}    "
                  f"{result['inference_time']:.2f}秒     "
                  f"{result['sample_size']:<10}")
    
    def save_results(self):
        """保存测试结果"""
        os.makedirs('lightweight_results', exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存详细结果
        results_file = f'lightweight_results/model_test_{timestamp}.json'
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        # 生成文本报告
        report_file = f'lightweight_results/test_report_{timestamp}.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("轻量级模型测试报告\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"测试数据集: {self.test_file}\n")
            f.write(f"测试样本数: {len(self.test_data)}\n\n")
            
            for model_name, result in self.results.items():
                f.write(f"模型: {model_name}\n")
                f.write("-" * 40 + "\n")
                f.write(f"准确率: {result['accuracy']:.4f}\n")
                f.write(f"推理时间: {result['inference_time']:.2f}秒\n")
                f.write(f"平均每样本时间: {result['avg_time_per_sample']:.4f}秒\n\n")
                
                # 分类报告
                f.write("分类报告:\n")
                report = result['classification_report']
                for label in ['negative', 'neutral', 'positive']:
                    if label in report:
                        f.write(f"  {label}: precision={report[label]['precision']:.3f}, "
                               f"recall={report[label]['recall']:.3f}, "
                               f"f1-score={report[label]['f1-score']:.3f}\n")
                f.write("\n")
        
        print(f"\n💾 结果已保存:")
        print(f"  详细结果: {results_file}")
        print(f"  文本报告: {report_file}")

def main():
    """主函数"""
    print("🚀 轻量级股票市场情感分析模型测试")
    print("=" * 60)
    
    # 初始化测试器
    tester = LightweightModelTester(
        test_file='stock_test.csv',
        sample_size=30  # 使用30个样本进行测试
    )
    
    # 运行测试
    tester.run_all_tests()
    
    print("\n✅ 测试完成！")

if __name__ == "__main__":
    main()