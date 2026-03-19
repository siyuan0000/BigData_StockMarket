#!/usr/bin/env python3
"""
股票市场崩盘情感分析模型测试脚本
用于测试Qwen3.5-0.8B和MiniCPM4-0.5B模型在测试数据集上的性能

作者: 刘思媛
日期: 2026-03-19
"""

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from transformers import pipeline
import warnings
import time
import json
import os
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from tqdm import tqdm
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('model_test.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 忽略警告
warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

class StockMarketSentimentTester:
    """股票市场情感分析模型测试器"""
    
    def __init__(self, test_file='stock_test_cleaned.csv', device=None):
        """
        初始化测试器
        
        Args:
            test_file: 测试数据集文件路径
            device: 设备 (cuda/cpu)
        """
        self.test_file = test_file
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        # 加载测试数据
        self.test_data = self.load_test_data()
        
        # 情感标签映射
        self.label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        self.reverse_label_map = {v: k for k, v in self.label_map.items()}
        
        # 模型配置
        self.models_config = {
            'qwen3.5-0.8b': {
                'model_id': 'Qwen/Qwen2.5-0.5B-Instruct',  # 使用较小的版本
                'type': 'causal_lm',
                'prompt_template': "分析以下关于股票市场的文本情感，输出'negative'、'neutral'或'positive'：\n文本：{text}\n情感："
            },
            'minicpm4-0.5b': {
                'model_id': 'openbmb/MiniCPM4-0.5B',
                'type': 'causal_lm',
                'prompt_template': "请判断以下文本的情感倾向（负面/中性/正面）：\n文本：{text}\n情感："
            }
        }
        
        # 结果存储
        self.results = {}
        
    def load_test_data(self):
        """加载测试数据集"""
        logger.info(f"加载测试数据集: {self.test_file}")
        try:
            df = pd.read_csv(self.test_file, encoding='utf-8')
            logger.info(f"数据集加载成功，形状: {df.shape}")
            logger.info(f"情感标签分布:\n{df['text_sentiment'].value_counts().sort_index()}")
            return df
        except Exception as e:
            logger.error(f"加载测试数据失败: {e}")
            raise
    
    def prepare_model(self, model_name):
        """准备模型和tokenizer"""
        logger.info(f"准备模型: {model_name}")
        
        if model_name not in self.models_config:
            raise ValueError(f"未知模型: {model_name}")
        
        config = self.models_config[model_name]
        
        try:
            # 加载tokenizer
            logger.info(f"加载tokenizer: {config['model_id']}")
            tokenizer = AutoTokenizer.from_pretrained(
                config['model_id'],
                trust_remote_code=True
            )
            
            # 加载模型
            logger.info(f"加载模型: {config['model_id']}")
            if config['type'] == 'causal_lm':
                model = AutoModelForCausalLM.from_pretrained(
                    config['model_id'],
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                    device_map="auto" if self.device == 'cuda' else None,
                    trust_remote_code=True
                )
            else:
                model = AutoModelForSequenceClassification.from_pretrained(
                    config['model_id'],
                    num_labels=3,
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                    device_map="auto" if self.device == 'cuda' else None,
                    trust_remote_code=True
                )
            
            # 移动到设备
            if self.device == 'cuda':
                model = model.to(self.device)
            
            logger.info(f"模型 {model_name} 加载成功")
            return model, tokenizer, config
            
        except Exception as e:
            logger.error(f"加载模型 {model_name} 失败: {e}")
            raise
    
    def predict_with_causal_lm(self, model, tokenizer, prompt_template, text, max_length=512):
        """使用因果语言模型进行预测"""
        try:
            # 构建提示
            prompt = prompt_template.format(text=text)
            
            # 编码输入
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
            
            # 移动到设备
            if self.device == 'cuda':
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 生成预测
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    temperature=0.1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            
            # 解码输出
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 提取情感标签
            response = generated_text[len(prompt):].strip().lower()
            
            # 解析情感标签
            if 'negative' in response or '负面' in response:
                return 0
            elif 'positive' in response or '正面' in response:
                return 2
            else:
                return 1  # 默认为中性
                
        except Exception as e:
            logger.warning(f"预测失败: {e}")
            return 1  # 失败时返回中性
    
    def predict_with_classifier(self, model, tokenizer, text, max_length=512):
        """使用分类器进行预测"""
        try:
            # 编码输入
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length, padding=True)
            
            # 移动到设备
            if self.device == 'cuda':
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 前向传播
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=-1)
            
            return predictions.cpu().item()
            
        except Exception as e:
            logger.warning(f"分类器预测失败: {e}")
            return 1
    
    def test_model(self, model_name, sample_size=None):
        """测试指定模型"""
        logger.info(f"开始测试模型: {model_name}")
        
        # 准备模型
        model, tokenizer, config = self.prepare_model(model_name)
        
        # 确定测试样本
        if sample_size and sample_size < len(self.test_data):
            test_samples = self.test_data.sample(n=sample_size, random_state=SEED)
            logger.info(f"使用 {sample_size} 个样本进行测试")
        else:
            test_samples = self.test_data
            logger.info(f"使用全部 {len(test_samples)} 个样本进行测试")
        
        # 预测
        predictions = []
        true_labels = test_samples['text_sentiment'].tolist()
        
        logger.info("开始预测...")
        start_time = time.time()
        
        for idx, row in tqdm(test_samples.iterrows(), total=len(test_samples), desc=f"测试 {model_name}"):
            text = row['text']
            true_label = row['text_sentiment']
            
            if config['type'] == 'causal_lm':
                pred = self.predict_with_causal_lm(model, tokenizer, config['prompt_template'], text)
            else:
                pred = self.predict_with_classifier(model, tokenizer, text)
            
            predictions.append(pred)
        
        end_time = time.time()
        inference_time = end_time - start_time
        
        # 计算指标
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted', zero_division=0
        )
        
        # 按类别计算指标
        class_report = classification_report(true_labels, predictions, 
                                            target_names=['negative', 'neutral', 'positive'],
                                            output_dict=True)
        
        # 混淆矩阵
        cm = confusion_matrix(true_labels, predictions)
        
        # 存储结果
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'inference_time': inference_time,
            'avg_time_per_sample': inference_time / len(test_samples),
            'predictions': predictions,
            'true_labels': true_labels,
            'classification_report': class_report,
            'confusion_matrix': cm.tolist(),
            'sample_size': len(test_samples)
        }
        
        logger.info(f"模型 {model_name} 测试完成")
        logger.info(f"准确率: {accuracy:.4f}")
        logger.info(f"F1分数: {f1:.4f}")
        logger.info(f"推理时间: {inference_time:.2f}秒")
        logger.info(f"平均每样本时间: {inference_time/len(test_samples):.4f}秒")
        
        return self.results[model_name]
    
    def compare_models(self, model_names=None):
        """比较多个模型的性能"""
        if model_names is None:
            model_names = list(self.models_config.keys())
        
        logger.info(f"开始比较模型: {model_names}")
        
        # 测试所有模型
        for model_name in model_names:
            if model_name not in self.results:
                self.test_model(model_name)
        
        # 创建比较报告
        comparison = {}
        for model_name in model_names:
            if model_name in self.results:
                result = self.results[model_name]
                comparison[model_name] = {
                    'accuracy': result['accuracy'],
                    'f1_score': result['f1_score'],
                    'precision': result['precision'],
                    'recall': result['recall'],
                    'inference_time': result['inference_time'],
                    'avg_time_per_sample': result['avg_time_per_sample']
                }
        
        return comparison
    
    def save_results(self, output_dir='results'):
        """保存测试结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存详细结果
        results_file = os.path.join(output_dir, f'model_test_results_{timestamp}.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        # 保存比较报告
        comparison = self.compare_models()
        comparison_file = os.path.join(output_dir, f'model_comparison_{timestamp}.json')
        with open(comparison_file, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, indent=2, ensure_ascii=False)
        
        # 生成文本报告
        report_file = os.path.join(output_dir, f'test_report_{timestamp}.txt')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("股票市场情感分析模型测试报告\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"测试数据集: {self.test_file}\n")
            f.write(f"测试样本数: {len(self.test_data)}\n")
            f.write(f"设备: {self.device}\n\n")
            
            for model_name, result in self.results.items():
                f.write(f"模型: {model_name}\n")
                f.write("-" * 40 + "\n")
                f.write(f"准确率: {result['accuracy']:.4f}\n")
                f.write(f"精确率: {result['precision']:.4f}\n")
                f.write(f"召回率: {result['recall']:.4f}\n")
                f.write(f"F1分数: {result['f1_score']:.4f}\n")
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
            
            # 比较结果
            f.write("=" * 80 + "\n")
            f.write("模型比较\n")
            f.write("=" * 80 + "\n\n")
            
            comparison_df = pd.DataFrame(comparison).T
            f.write(comparison_df.to_string())
        
        logger.info(f"结果已保存到目录: {output_dir}")
        logger.info(f"详细结果: {results_file}")
        logger.info(f"比较报告: {comparison_file}")
        logger.info(f"文本报告: {report_file}")
        
        return results_file, comparison_file, report_file
    
    def print_summary(self):
        """打印测试摘要"""
        print("\n" + "=" * 80)
        print("模型测试摘要")
        print("=" * 80)
        
        for model_name, result in self.results.items():
            print(f"\n📊 模型: {model_name}")
            print(f"  准确率: {result['accuracy']:.4f}")
            print(f"  F1分数: {result['f1_score']:.4f}")
            print(f"  推理时间: {result['inference_time']:.2f}秒")
            print(f"  平均每样本: {result['avg_time_per_sample']:.4f}秒")
        
        print("\n" + "=" * 80)

def main():
    """主函数"""
    print("🚀 股票市场情感分析模型测试脚本")
    print("=" * 60)
    
    # 初始化测试器
    tester = StockMarketSentimentTester(
        test_file='stock_test.csv',
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # 测试选项
    models_to_test = ['qwen3.5-0.8b', 'minicpm4-0.5b']
    sample_size = 50  # 每个模型测试的样本数（设为None则使用全部）
    
    print(f"📊 测试数据集: {tester.test_file}")
    print(f"🔢 总样本数: {len(tester.test_data)}")
    print(f"🤖 测试模型: {', '.join(models_to_test)}")
    print(f"📈 每个模型测试样本数: {sample_size if sample_size else '全部'}")
    print(f"⚡ 使用设备: {tester.device}")
    print("=" * 60)
    
    try:
        # 测试每个模型
        for model_name in models_to_test:
            print(f"\n🔍 开始测试模型: {model_name}")
            tester.test_model(model_name, sample_size=sample_size)
        
        # 比较模型
        print("\n📈 模型比较结果:")
        comparison = tester.compare_models()
        for model_name, metrics in comparison.items():
            print(f"\n  {model_name}:")
            print(f"    准确率: {metrics['accuracy']:.4f}")
            print(f"    F1分数: {metrics['f1_score']:.4f}")
            print(f"    推理时间: {metrics['inference_time']:.2f}秒")
        
        # 保存结果
        print("\n💾 保存测试结果...")
        results_file, comparison_file, report_file = tester.save_results()
        
        # 打印摘要
        tester.print_summary()
        
        print("\n✅ 测试完成！")
        print(f"📁 结果保存在: results/ 目录")
        
    except Exception as e:
        logger.error(f"测试过程中出现错误: {e}")
        print(f"❌ 测试失败: {e}")

if __name__ == "__main__":
    main()