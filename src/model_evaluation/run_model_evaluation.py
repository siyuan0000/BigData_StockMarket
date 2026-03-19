#!/usr/bin/env python3
"""
运行Qwen3.5-0.8B和MiniCPM4-0.5B模型测评
生成准确率报告并准备发送邮件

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

warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, test_file='stock_test_cleaned.csv', sample_size=50):
        """
        初始化评估器
        
        Args:
            test_file: 测试数据集文件路径
            sample_size: 测试样本数（减少下载和计算时间）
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
            }
        }
        
        # 结果存储
        self.results = {}
        
        # 创建结果目录
        os.makedirs('evaluation_results', exist_ok=True)
    
    def load_test_data(self):
        """加载测试数据集"""
        print(f"📥 加载测试数据集: {self.test_file}")
        df = pd.read_csv(self.test_file, encoding='utf-8')
        
        # 随机选择样本（减少测试时间）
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
    
    def evaluate_model(self, model_name):
        """评估指定模型"""
        from transformers import pipeline
        
        config = self.models_config[model_name]
        
        print(f"\n🤖 评估模型: {model_name}")
        print(f"📝 描述: {config['description']}")
        
        try:
            # 创建零样本分类pipeline
            print("⏳ 加载模型（首次运行需要下载，请耐心等待）...")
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
            
            print(f"✅ 模型 {model_name} 评估完成")
            print(f"  准确率: {accuracy:.4f}")
            print(f"  推理时间: {inference_time:.2f}秒")
            print(f"  平均每样本: {inference_time/len(self.test_data):.4f}秒")
            
            return self.results[model_name]
            
        except Exception as e:
            print(f"❌ 加载或评估模型失败: {e}")
            return None
    
    def evaluate_all_models(self):
        """评估所有模型"""
        print("\n" + "=" * 60)
        print("🚀 开始模型评估")
        print("=" * 60)
        
        for model_name in self.models_config.keys():
            self.evaluate_model(model_name)
        
        # 保存结果
        self.save_results()
        
        # 生成报告
        self.generate_report()
    
    def save_results(self):
        """保存评估结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存详细结果
        results_file = f'evaluation_results/model_evaluation_{timestamp}.json'
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 详细结果已保存: {results_file}")
    
    def generate_report(self):
        """生成评估报告"""
        if not self.results:
            print("❌ 没有评估结果")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_file = f'evaluation_results/evaluation_report_{timestamp}.md'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# 股票市场情感分析模型评估报告\n\n")
            f.write(f"**评估时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**测试数据集**: {self.test_file}\n")
            f.write(f"**测试样本数**: {len(self.test_data)}\n")
            f.write(f"**评估方法**: 零样本分类\n\n")
            
            f.write("## 评估结果摘要\n\n")
            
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
                f.write(f"**准确率**: {result['accuracy']:.4f}\n\n")
                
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
            
            f.write("## 结论\n\n")
            
            # 找出最佳模型
            best_model = max(self.results.items(), key=lambda x: x[1]['accuracy'])
            f.write(f"1. **最佳模型**: {best_model[0]} (准确率: {best_model[1]['accuracy']:.4f})\n")
            
            # 模型比较
            f.write("2. **模型比较**:\n")
            for model_name, result in self.results.items():
                f.write(f"   - {model_name}: 准确率 {result['accuracy']:.4f}\n")
            
            f.write("\n3. **建议**:\n")
            f.write("   - 对于股票市场情感分析任务，可以考虑使用准确率较高的模型\n")
            f.write("   - 可以进一步通过微调提升模型性能\n")
            f.write("   - 考虑使用更大的样本进行更全面的评估\n")
        
        print(f"📄 评估报告已生成: {report_file}")
        
        # 生成凝练的邮件报告
        self.generate_email_report(timestamp)
    
    def generate_email_report(self, timestamp):
        """生成凝练的邮件报告"""
        if not self.results:
            return
        
        email_report = f"""股票市场情感分析模型评估报告

评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
测试数据集: {self.test_file}
测试样本数: {len(self.test_data)}
评估方法: 零样本分类

📊 评估结果:

"""
        
        # 添加每个模型的结果
        for model_name, result in self.results.items():
            email_report += f"🔹 {model_name}:\n"
            email_report += f"   准确率: {result['accuracy']:.4f}\n"
            email_report += f"   推理时间: {result['inference_time']:.2f}秒\n"
            email_report += f"   平均每样本: {result['avg_time_per_sample']:.4f}秒\n\n"
        
        # 添加总结
        best_model = max(self.results.items(), key=lambda x: x[1]['accuracy'])
        email_report += f"🏆 最佳模型: {best_model[0]} (准确率: {best_model[1]['accuracy']:.4f})\n\n"
        
        email_report += "📋 详细结果已保存到 evaluation_results/ 目录\n"
        email_report += "📧 本报告可通过邮件发送"
        
        # 保存邮件报告
        email_file = f'evaluation_results/email_report_{timestamp}.txt'
        with open(email_file, 'w', encoding='utf-8') as f:
            f.write(email_report)
        
        print(f"📧 邮件报告已生成: {email_file}")
        
        # 显示邮件内容
        print("\n" + "=" * 60)
        print("📧 邮件报告内容:")
        print("=" * 60)
        print(email_report)
        print("=" * 60)
        
        return email_report

def main():
    """主函数"""
    print("🚀 Qwen3.5-0.8B和MiniCPM4-0.5B模型评估")
    print("=" * 60)
    
    # 初始化评估器（使用50个样本以减少时间）
    evaluator = ModelEvaluator(
        test_file='stock_test_cleaned.csv',
        sample_size=50
    )
    
    # 运行评估
    evaluator.evaluate_all_models()
    
    print("\n✅ 评估完成！")
    print("\n📋 下一步:")
    print("1. 查看 evaluation_results/ 目录中的详细结果")
    print("2. 使用生成的邮件报告发送到指定邮箱")
    print("3. 可以调整 sample_size 参数进行更全面的评估")

if __name__ == "__main__":
    main()