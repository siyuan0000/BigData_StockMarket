#!/usr/bin/env python3
"""
数据准备脚本
准备训练集和测试集
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def prepare_datasets():
    """准备训练集和测试集"""
    print("=" * 60)
    print("📊 任务1.3: 数据准备")
    print("=" * 60)
    
    # 1. 加载cleaned数据集
    print("\n📥 加载cleaned数据集...")
    try:
        # 首先尝试加载完整的cleaned数据集
        df_cleaned = pd.read_csv('stock_test_cleaned.csv', encoding='utf-8')
        print(f"✅ 加载测试集: {len(df_cleaned)} 条数据")
        
        # 检查是否有完整的cleaned数据集
        # 如果没有，我们需要从原始数据重新清理
        print("🔍 检查完整数据集...")
        
        # 加载原始数据并清理
        df_original = pd.read_csv('stock_market_crash_2022.csv', encoding='utf-8')
        print(f"原始数据集: {len(df_original)} 条数据")
        
        # 应用之前的清理函数
        from clean_and_select_test_data import clean_text, is_valid_text
        
        print("🧹 清理完整数据集...")
        df_original['text_cleaned'] = df_original['text'].apply(clean_text)
        df_original['is_valid'] = df_original['text_cleaned'].apply(is_valid_text)
        
        df_full_cleaned = df_original[df_original['is_valid']].copy()
        df_full_cleaned = df_full_cleaned[['text_cleaned', 'text_sentiment']]
        df_full_cleaned.columns = ['text', 'text_sentiment']
        
        print(f"✅ 完整清理数据集: {len(df_full_cleaned)} 条有效数据")
        
        # 保存完整清理数据集
        df_full_cleaned.to_csv('stock_full_cleaned.csv', index=False, encoding='utf-8')
        print("💾 保存完整清理数据集: stock_full_cleaned.csv")
        
        # 使用完整数据集
        df = df_full_cleaned
        
    except Exception as e:
        print(f"❌ 加载数据集时出错: {e}")
        return None
    
    # 2. 数据统计
    print("\n📈 数据集统计:")
    print(f"总数据量: {len(df)} 条")
    print(f"情感标签分布:")
    sentiment_counts = df['text_sentiment'].value_counts().sort_index()
    for label, count in sentiment_counts.items():
        percent = count / len(df) * 100
        label_name = {0: 'negative', 1: 'neutral', 2: 'positive'}[label]
        print(f"  {label_name}({label}): {count} 条 ({percent:.2f}%)")
    
    # 文本长度统计
    df['text_length'] = df['text'].apply(len)
    print(f"\n📏 文本长度统计:")
    print(f"  平均值: {df['text_length'].mean():.2f} 字符")
    print(f"  最小值: {df['text_length'].min()} 字符")
    print(f"  最大值: {df['text_length'].max()} 字符")
    print(f"  中位数: {df['text_length'].median():.2f} 字符")
    
    # 3. 分割数据集
    print("\n🎯 分割数据集...")
    
    # 首先分离测试集（300条，每个类别100条）
    test_samples = []
    for label in [0, 1, 2]:
        label_data = df[df['text_sentiment'] == label]
        if len(label_data) >= 100:
            sampled = label_data.sample(n=100, random_state=42)
        else:
            sampled = label_data
            print(f"⚠️  标签 {label} 样本不足，使用所有 {len(sampled)} 个样本")
        test_samples.append(sampled)
    
    test_df = pd.concat(test_samples, ignore_index=True)
    test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 剩余数据作为训练集
    test_indices = set(test_df.index) if 'index' in test_df.columns else set()
    train_df = df[~df.index.isin(test_indices)].copy().reset_index(drop=True)
    
    print(f"✅ 数据集分割完成:")
    print(f"  训练集: {len(train_df)} 条")
    print(f"  测试集: {len(test_df)} 条")
    
    # 4. 验证分割结果
    print("\n🔍 验证分割结果:")
    
    print("训练集情感分布:")
    train_counts = train_df['text_sentiment'].value_counts().sort_index()
    for label, count in train_counts.items():
        percent = count / len(train_df) * 100
        label_name = {0: 'negative', 1: 'neutral', 2: 'positive'}[label]
        print(f"  {label_name}({label}): {count} 条 ({percent:.2f}%)")
    
    print("\n测试集情感分布:")
    test_counts = test_df['text_sentiment'].value_counts().sort_index()
    for label, count in test_counts.items():
        percent = count / len(test_df) * 100
        label_name = {0: 'negative', 1: 'neutral', 2: 'positive'}[label]
        print(f"  {label_name}({label}): {count} 条 ({percent:.2f}%)")
    
    # 5. 保存数据集
    print("\n💾 保存数据集...")
    
    train_df.to_csv('stock_train.csv', index=False, encoding='utf-8')
    test_df.to_csv('stock_test_final.csv', index=False, encoding='utf-8')
    
    print(f"✅ 训练集保存: stock_train.csv ({len(train_df)} 条)")
    print(f"✅ 测试集保存: stock_test_final.csv ({len(test_df)} 条)")
    
    # 6. 生成数据准备报告
    print("\n📋 生成数据准备报告...")
    
    report_content = f"""# 数据准备报告

## 处理信息
- **处理时间**: 2026-03-19
- **原始文件**: stock_market_crash_2022.csv
- **清理方法**: 使用clean_and_select_test_data.py中的清理函数

## 数据集统计

### 完整清理数据集
- **总数据量**: {len(df)} 条
- **情感分布**:
  - negative(0): {sentiment_counts.get(0, 0)} 条 ({(sentiment_counts.get(0, 0)/len(df)*100 if len(df)>0 else 0):.2f}%)
  - neutral(1): {sentiment_counts.get(1, 0)} 条 ({(sentiment_counts.get(1, 0)/len(df)*100 if len(df)>0 else 0):.2f}%)
  - positive(2): {sentiment_counts.get(2, 0)} 条 ({(sentiment_counts.get(2, 0)/len(df)*100 if len(df)>0 else 0):.2f}%)

### 文本长度统计
- **平均值**: {df['text_length'].mean():.2f} 字符
- **最小值**: {df['text_length'].min()} 字符
- **最大值**: {df['text_length'].max()} 字符
- **中位数**: {df['text_length'].median():.2f} 字符

### 训练集/测试集分割
- **训练集**: {len(train_df)} 条
  - negative(0): {train_counts.get(0, 0)} 条
  - neutral(1): {train_counts.get(1, 0)} 条
  - positive(2): {train_counts.get(2, 0)} 条

- **测试集**: {len(test_df)} 条
  - negative(0): {test_counts.get(0, 0)} 条
  - neutral(1): {test_counts.get(1, 0)} 条
  - positive(2): {test_counts.get(2, 0)} 条

## 文件列表
1. `stock_full_cleaned.csv` - 完整清理数据集
2. `stock_train.csv` - 训练集
3. `stock_test_final.csv` - 测试集
4. `data_preparation.py` - 本数据准备脚本

## 使用说明
数据集已准备好用于模型训练和评估:
1. 训练集用于RoBERTa模型训练
2. 测试集用于所有模型评估
3. 所有数据已清理，无编码问题
"""
    
    with open('data_preparation_report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("✅ 数据准备报告保存: data_preparation_report.md")
    
    # 7. 显示数据示例
    print("\n📄 数据示例:")
    print("-" * 60)
    
    print("训练集示例 (前2条):")
    for i in range(min(2, len(train_df))):
        text = train_df.iloc[i]['text']
        sentiment = train_df.iloc[i]['text_sentiment']
        sentiment_name = {0: 'negative', 1: 'neutral', 2: 'positive'}[sentiment]
        print(f"[{i+1}] 情感: {sentiment_name}({sentiment}), 文本: {text[:80]}...")
    
    print("\n测试集示例 (前2条):")
    for i in range(min(2, len(test_df))):
        text = test_df.iloc[i]['text']
        sentiment = test_df.iloc[i]['text_sentiment']
        sentiment_name = {0: 'negative', 1: 'neutral', 2: 'positive'}[sentiment]
        print(f"[{i+1}] 情感: {sentiment_name}({sentiment}), 文本: {text[:80]}...")
    
    print("\n" + "=" * 60)
    print("✅ 数据准备完成!")
    print("=" * 60)
    
    return train_df, test_df

if __name__ == "__main__":
    prepare_datasets()