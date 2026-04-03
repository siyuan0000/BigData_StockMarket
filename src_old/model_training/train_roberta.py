#!/usr/bin/env python3
"""
训练RoBERTa模型进行股票市场情感分析
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaForSequenceClassification, AdamW, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, classification_report
import warnings
import time
import json
import os
from datetime import datetime
from tqdm import tqdm

warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

class StockMarketDataset(Dataset):
    """股票市场情感分析数据集"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class RoBERTaTrainer:
    """RoBERTa模型训练器"""
    
    def __init__(self, train_file='stock_train.csv', test_file='stock_test_final.csv'):
        """
        初始化训练器
        
        Args:
            train_file: 训练数据集文件路径
            test_file: 测试数据集文件路径
        """
        self.train_file = train_file
        self.test_file = test_file
        
        # 创建结果目录
        os.makedirs('roberta_results', exist_ok=True)
        os.makedirs('roberta_results/models', exist_ok=True)
        
        # 加载数据
        self.train_data, self.test_data = self.load_data()
        
        # 初始化tokenizer和模型
        self.tokenizer = None
        self.model = None
        self.device = None
        
        # 训练参数
        self.batch_size = 8
        self.epochs = 3
        self.learning_rate = 2e-5
        self.max_length = 128
        
        # 结果存储
        self.results = {}
    
    def load_data(self):
        """加载训练和测试数据"""
        print("📥 加载数据集...")
        
        # 加载训练数据
        train_df = pd.read_csv(self.train_file, encoding='utf-8')
        print(f"训练集: {len(train_df)} 条数据")
        print(f"训练集情感分布:")
        print(train_df['text_sentiment'].value_counts().sort_index())
        
        # 加载测试数据
        test_df = pd.read_csv(self.test_file, encoding='utf-8')
        print(f"测试集: {len(test_df)} 条数据")
        print(f"测试集情感分布:")
        print(test_df['text_sentiment'].value_counts().sort_index())
        
        return train_df, test_df
    
    def prepare_model(self):
        """准备模型和tokenizer"""
        print("\n🤖 准备RoBERTa模型...")
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 加载tokenizer
        print("加载tokenizer...")
        self.tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
        
        # 加载模型
        print("加载RoBERTa模型...")
        self.model = RobertaForSequenceClassification.from_pretrained(
            'roberta-base',
            num_labels=3  # 3个情感类别
        )
        
        # 移动到设备
        self.model.to(self.device)
        
        print("✅ 模型准备完成")
    
    def create_dataloaders(self):
        """创建数据加载器"""
        print("\n📊 创建数据加载器...")
        
        # 准备训练数据
        train_texts = self.train_data['text'].tolist()
        train_labels = self.train_data['text_sentiment'].tolist()
        
        # 准备测试数据
        test_texts = self.test_data['text'].tolist()
        test_labels = self.test_data['text_sentiment'].tolist()
        
        # 创建数据集
        train_dataset = StockMarketDataset(
            train_texts, train_labels, self.tokenizer, self.max_length
        )
        
        test_dataset = StockMarketDataset(
            test_texts, test_labels, self.tokenizer, self.max_length
        )
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0  # 在Windows上设置为0
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        print(f"训练数据加载器: {len(train_loader)} 个batch")
        print(f"测试数据加载器: {len(test_loader)} 个batch")
        
        return train_loader, test_loader
    
    def train(self, train_loader):
        """训练模型"""
        print("\n🚀 开始训练RoBERTa模型...")
        
        # 优化器
        optimizer = AdamW(self.model.parameters(), lr=self.learning_rate)
        
        # 学习率调度器
        total_steps = len(train_loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )
        
        # 训练循环
        self.model.train()
        training_stats = []
        
        for epoch in range(self.epochs):
            print(f"\n📈 第 {epoch+1}/{self.epochs} 轮训练")
            
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"训练轮次 {epoch+1}")
            
            for batch in progress_bar:
                # 移动到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # 前向传播
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                total_loss += loss.item()
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                # 优化器步骤
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                # 更新进度条
                progress_bar.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(train_loader)
            print(f"平均损失: {avg_loss:.4f}")
            
            training_stats.append({
                'epoch': epoch + 1,
                'avg_loss': avg_loss
            })
        
        print("\n✅ 训练完成")
        return training_stats
    
    def evaluate(self, test_loader):
        """评估模型"""
        print("\n📊 评估模型...")
        
        self.model.eval()
        predictions = []
        true_labels = []
        
        start_time = time.time()
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="评估"):
                # 移动到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # 前向传播
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                # 获取预测
                logits = outputs.logits
                batch_predictions = torch.argmax(logits, dim=-1)
                
                predictions.extend(batch_predictions.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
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
        
        # 转换numpy类型为Python类型
        def convert_to_python_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_to_python_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_python_types(item) for item in obj]
            else:
                return obj
        
        class_report = convert_to_python_types(class_report)
        
        results = {
            'accuracy': float(accuracy),
            'inference_time': float(inference_time),
            'avg_time_per_sample': float(inference_time / len(self.test_data)),
            'predictions': [int(p) for p in predictions],
            'true_labels': [int(t) for t in true_labels],
            'classification_report': class_report,
            'sample_size': len(self.test_data)
        }
        
        print(f"✅ 评估完成")
        print(f"  准确率: {accuracy:.4f}")
        print(f"  推理时间: {inference_time:.2f}秒")
        print(f"  平均每样本: {inference_time/len(self.test_data):.4f}秒")
        
        return results
    
    def save_model(self):
        """保存训练好的模型"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_dir = f'roberta_results/models/roberta_finetuned_{timestamp}'
        
        print(f"\n💾 保存模型到: {model_dir}")
        
        # 保存模型
        self.model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)
        
        print("✅ 模型保存完成")
        return model_dir
    
    def save_results(self, training_stats, evaluation_results):
        """保存训练和评估结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存训练统计
        training_file = f'roberta_results/training_stats_{timestamp}.json'
        with open(training_file, 'w', encoding='utf-8') as f:
            json.dump(training_stats, f, indent=2, ensure_ascii=False)
        
        # 保存评估结果
        evaluation_file = f'roberta_results/evaluation_results_{timestamp}.json'
        with open(evaluation_file, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
        
        # 生成报告
        self.generate_report(timestamp, training_stats, evaluation_results)
        
        print(f"\n💾 结果已保存到 roberta_results/ 目录")
        print(f"📄 训练统计: {training_file}")
        print(f"📄 评估结果: {evaluation_file}")
    
    def generate_report(self, timestamp, training_stats, evaluation_results):
        """生成训练报告"""
        report_file = f'roberta_results/roberta_training_report_{timestamp}.md'
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# RoBERTa模型训练和评估报告\n\n")
            f.write(f"**训练时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**训练数据集**: {self.train_file}\n")
            f.write(f"**测试数据集**: {self.test_file}\n")
            f.write(f"**训练样本数**: {len(self.train_data)}\n")
            f.write(f"**测试样本数**: {len(self.test_data)}\n")
            f.write(f"**训练轮数**: {self.epochs}\n")
            f.write(f"**批大小**: {self.batch_size}\n")
            f.write(f"**学习率**: {self.learning_rate}\n\n")
            
            f.write("## 训练统计\n\n")
            f.write("| 轮次 | 平均损失 |\n")
            f.write("|------|----------|\n")
            
            for stat in training_stats:
                f.write(f"| {stat['epoch']} | {stat['avg_loss']:.4f} |\n")
            
            f.write("\n## 评估结果\n\n")
            f.write(f"**准确率**: {evaluation_results['accuracy']:.4f}\n\n")
            f.write(f"**推理时间**: {evaluation_results['inference_time']:.2f}秒\n\n")
            f.write(f"**平均每样本时间**: {evaluation_results['avg_time_per_sample']:.4f}秒\n\n")
            
            # 分类报告
            f.write("## 分类报告\n\n")
            report = evaluation_results['classification_report']
            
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
            f.write("## 预测示例\n\n")
            f.write("| 序号 | 真实标签 | 预测标签 | 是否正确 | 文本片段 |\n")
            f.write("|------|----------|----------|----------|----------|\n")
            
            label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
            
            for i in range(min(5, len(self.test_data))):
                text = self.test_data.iloc[i]['text']
                true_label = evaluation_results['true_labels'][i]
                pred_label = evaluation_results['predictions'][i]
                is_correct = "✅" if true_label == pred_label else "❌"
                
                true_label_name = label_map.get(true_label, 'unknown')
                pred_label_name = label_map.get(pred_label, 'unknown')
                
                # 截断文本
                text_preview = text[:50] + "..." if len(text) > 50 else text
                
                f.write(f"| {i+1} | {true_label_name} | {pred_label_name} | {is_correct} | {text_preview} |\n")
            
            f.write("\n## 结论\n\n")
            f.write(f"1. **模型性能**: 微调后的RoBERTa模型在测试集上达到了 {evaluation_results['accuracy']:.4f} 的准确率\n")
            f.write(f"2. **训练效果**: 经过 {self.epochs} 轮训练，损失从 {training_stats[0]['avg_loss']:.4f} 下降到 {training_stats[-1]['avg_loss']:.4f}\n")
            f.write(f"3. **推理效率**: 平均每样本需要 {evaluation_results['avg_time_per_sample']:.4f} 秒\n")
            
            if evaluation_results['accuracy'] > 0.6:
                f.write("4. **性能评估**: 表现优秀，适合实际应用\n")
            elif evaluation_results['accuracy'] > 0.5:
                f.write("4. **性能评估**: 表现良好，有实用价值\n")
            else:
                f.write("4. **性能评估**: 有提升空间，可以考虑调整超参数或增加训练数据\n")
            
            f.write("\n## 文件列表\n\n")
            f.write("1. `roberta_finetuned_*/` - 训练好的模型\n")
            f.write("2. `training_stats_*.json` - 训练统计\n")
            f.write("3. `evaluation_results_*.json` - 评估结果\n")
            f.write("4. `roberta_training_report_*.md` - 本报告\n")
        
        print(f"📄 训练报告: {report_file}")
    
    def run(self):
        """运行完整的训练和评估流程"""
        print("=" * 60)
        print("🚀 RoBERTa模型训练和评估")
        print("=" * 60)
        
        try:
            # 1. 准备模型
            self.prepare_model()
            
            # 2. 创建数据加载器
            train_loader, test_loader = self.create_dataloaders()
            
            # 3. 训练模型
            training_stats = self.train(train_loader)
            
            # 4. 评估模型
            evaluation_results = self.evaluate(test_loader)
            
            # 5. 保存模型
            model_dir = self.save_model()
            
            # 6. 保存结果
            self.save_results(training_stats, evaluation_results)
            
            print("\n" + "=" * 60)
            print("✅ RoBERTa训练和评估完成!")
            print("=" * 60)
            
            return {
                'training_stats': training_stats,
                'evaluation_results': evaluation_results,
                'model_dir': model_dir
            }
            
        except Exception as e:
            print(f"❌ 训练过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数"""
    # 初始化训练器
    trainer = RoBERTaTrainer(
        train_file='stock_train.csv',
        test_file='stock_test_final.csv'
    )
    
    # 运行训练和评估
    results = trainer.run()
    
    return results

if __name__ == "__main__":
    main()