#!/usr/bin/env python3
"""
重新清理数据并选取测试集
先彻底清理数据，再按照标准选取测试集

作者: 刘思媛
日期: 2026-03-19
"""

import pandas as pd
import numpy as np
import re
import random
import warnings
from collections import Counter

warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

def detect_encoding_problems(text):
    """检测编码问题"""
    if pd.isna(text):
        return False
    
    text_str = str(text)
    
    # 检测常见的乱码模式
    patterns = [
        r'Ã[^ ]',  # UTF-8解码错误
        r'â',      # 编码错误
        r'ð',      # 特殊字符错误
        r'¦',      # 符号错误
        r'�',      # 替换字符
        r'__',     # 双下划线（可能表示缺失字符）
        r'_[^_]',  # 单下划线后跟非下划线字符
    ]
    
    for pattern in patterns:
        if re.search(pattern, text_str):
            return True
    
    # 检测非ASCII字符的比例
    non_ascii_count = sum(1 for c in text_str if ord(c) > 127)
    if non_ascii_count > len(text_str) * 0.3:  # 如果超过30%是非ASCII字符
        return True
    
    return False

def fix_encoding_problems(text):
    """修复编码问题"""
    if pd.isna(text):
        return text
    
    text_str = str(text)
    
    # 常见的UTF-8解码错误修复
    replacements = {
        # 拉丁字母重音字符
        'Ã©': 'é', 'Ã¡': 'á', 'Ã­': 'í', 'Ã³': 'ó', 'Ãº': 'ú',
        'Ã±': 'ñ', 'Ã¼': 'ü', 'Ã¨': 'è', 'Ãª': 'ê', 'Ã§': 'ç',
        'Ã ': 'à', 'Ã¬': 'ì', 'Ã²': 'ò', 'Ã´': 'ô', 'Ã»': 'û',
        'Ã¤': 'ä', 'Ã¶': 'ö', 'Ã¦': 'æ', 'Ã¸': 'ø', 'Ã¥': 'å',
        
        # 其他常见错误
        'â': '', 'ð': '', '¦': '', '�': '',
        
        # 修复下划线问题
        '__': '_', '_ ': ' ', ' _': ' ',
        
        # 修复引号问题
        '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&apos;': "'",
        
        # 修复表情符号问题
        '_¤': '', '¤': '', '_¼': '', '¼': '', '_º': '', 'º': '', '_¥': '', '¥': '',
        '_ï': '', 'ï': '', '_¯': '', '¯': '', '_µ': '', 'µ': '', '_§': '', '§': '',
    }
    
    for old, new in replacements.items():
        text_str = text_str.replace(old, new)
    
    # 修复连续的下划线
    text_str = re.sub(r'_+', '_', text_str)
    
    # 修复多余的空格
    text_str = re.sub(r'\s+', ' ', text_str)
    
    # 去除首尾空格
    text_str = text_str.strip()
    
    return text_str

def clean_text(text):
    """彻底清理文本"""
    if pd.isna(text):
        return text
    
    text_str = str(text)
    
    # 1. 修复编码问题
    text_str = fix_encoding_problems(text_str)
    
    # 2. 标准化换行符
    text_str = re.sub(r'\r\n', '\n', text_str)
    text_str = re.sub(r'\n+', '\n', text_str)
    
    # 3. 标准化空格
    text_str = re.sub(r'\s+', ' ', text_str)
    
    # 4. 标准化标签（hashtags）
    def normalize_hashtag(match):
        hashtag = match.group(0)
        # 移除多余字符，只保留字母数字和下划线
        normalized = re.sub(r'[^a-zA-Z0-9_]', '', hashtag)
        return '#' + normalized.lower()
    
    text_str = re.sub(r'#\w+', normalize_hashtag, text_str)
    
    # 5. 移除控制字符
    text_str = ''.join(char for char in text_str if ord(char) >= 32 or char == '\n')
    
    # 6. 再次去除首尾空格
    text_str = text_str.strip()
    
    return text_str

def is_valid_text(text):
    """检查文本是否有效"""
    if pd.isna(text):
        return False
    
    text_str = str(text)
    
    # 检查长度
    if len(text_str) < 3:
        return False
    
    # 检查是否包含有效字符（至少包含一个字母或数字）
    if not re.search(r'[a-zA-Z0-9]', text_str):
        return False
    
    # 检查是否仍然包含明显的乱码
    if detect_encoding_problems(text_str):
        return False
    
    return True

def main():
    print("🚀 重新清理数据并选取测试集")
    print("=" * 60)
    
    # 1. 加载原始数据
    print("📥 加载原始数据...")
    df = pd.read_csv('stock_market_crash_2022.csv', encoding='utf-8')
    print(f"原始数据形状: {df.shape}")
    print(f"情感标签分布:")
    print(df['text_sentiment'].value_counts().sort_index())
    
    # 2. 检测原始数据中的编码问题
    print("\n🔍 检测原始数据中的编码问题...")
    df['has_encoding_problem'] = df['text'].apply(detect_encoding_problems)
    problem_count = df['has_encoding_problem'].sum()
    print(f"检测到 {problem_count} 条数据有编码问题 ({problem_count/len(df)*100:.2f}%)")
    
    # 显示有问题的数据示例
    if problem_count > 0:
        print("\n📄 有编码问题的数据示例:")
        problem_samples = df[df['has_encoding_problem']].head(5)
        for idx, row in problem_samples.iterrows():
            print(f"  文本: {row['text'][:100]}...")
            print(f"  标签: {row['text_sentiment']}")
            print()
    
    # 3. 彻底清理数据
    print("\n🧹 开始彻底清理数据...")
    df_clean = df.copy()
    
    # 移除重复行
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=['text'])
    removed_duplicates = initial_rows - len(df_clean)
    print(f"移除 {removed_duplicates} 个重复行")
    
    # 清理文本
    df_clean['text_cleaned'] = df_clean['text'].apply(clean_text)
    
    # 检查清理后的编码问题
    df_clean['still_has_problem'] = df_clean['text_cleaned'].apply(detect_encoding_problems)
    still_problem_count = df_clean['still_has_problem'].sum()
    print(f"清理后仍有 {still_problem_count} 条数据有编码问题 ({still_problem_count/len(df_clean)*100:.2f}%)")
    
    # 检查文本有效性
    df_clean['is_valid'] = df_clean['text_cleaned'].apply(is_valid_text)
    valid_count = df_clean['is_valid'].sum()
    print(f"有效文本: {valid_count} 条 ({valid_count/len(df_clean)*100:.2f}%)")
    
    # 只保留有效文本
    df_valid = df_clean[df_clean['is_valid']].copy()
    df_valid = df_valid[['text_cleaned', 'text_sentiment']]
    df_valid.columns = ['text', 'text_sentiment']
    
    print(f"\n✅ 清理完成")
    print(f"清理前: {len(df)} 行")
    print(f"清理后: {len(df_valid)} 行")
    print(f"移除: {len(df) - len(df_valid)} 行 ({((len(df) - len(df_valid))/len(df)*100):.2f}%)")
    
    # 4. 检查清理后的数据质量
    print("\n📊 清理后数据质量检查:")
    
    # 文本长度统计
    df_valid['text_length'] = df_valid['text'].apply(len)
    print(f"文本长度统计:")
    print(f"  平均值: {df_valid['text_length'].mean():.2f} 字符")
    print(f"  最小值: {df_valid['text_length'].min()} 字符")
    print(f"  最大值: {df_valid['text_length'].max()} 字符")
    print(f"  中位数: {df_valid['text_length'].median():.2f} 字符")
    
    # 情感标签分布
    print(f"\n情感标签分布:")
    sentiment_counts = df_valid['text_sentiment'].value_counts().sort_index()
    for label, count in sentiment_counts.items():
        percent = count / len(df_valid) * 100
        print(f"  标签 {label}: {count} 行 ({percent:.2f}%)")
    
    # 5. 选取测试集
    print("\n🎯 选取测试数据集...")
    
    # 检查每个类别的样本数
    samples_per_class = 100
    print(f"目标: 每个类别选取 {samples_per_class} 行")
    
    # 检查是否有足够的样本
    for label, count in sentiment_counts.items():
        if count < samples_per_class:
            print(f"⚠️  警告: 标签 {label} 只有 {count} 行，少于目标 {samples_per_class} 行")
            samples_per_class = min(sentiment_counts.values.min(), 100)
            print(f"  将调整每个类别的样本数为: {samples_per_class}")
            break
    
    # 从每个类别中随机选取样本
    test_samples = []
    
    for label in sorted(sentiment_counts.index):
        label_data = df_valid[df_valid['text_sentiment'] == label]
        
        if len(label_data) >= samples_per_class:
            sampled = label_data.sample(n=samples_per_class, random_state=SEED)
        else:
            sampled = label_data
            print(f"⚠️  标签 {label} 样本不足，使用所有 {len(sampled)} 个样本")
        
        test_samples.append(sampled)
        print(f"✅ 标签 {label}: 选取 {len(sampled)} 行")
    
    # 合并所有样本
    test_df = pd.concat(test_samples, ignore_index=True)
    
    # 6. 随机打乱数据
    print("\n🔀 随机打乱测试数据集...")
    test_df_shuffled = test_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    
    print(f"\n📊 测试数据集统计:")
    print(f"  总行数: {len(test_df_shuffled)}")
    print(f"  情感标签分布:")
    test_counts = test_df_shuffled['text_sentiment'].value_counts().sort_index()
    for label, count in test_counts.items():
        percent = count / len(test_df_shuffled) * 100
        print(f"    标签 {label}: {count} 行 ({percent:.2f}%)")
    
    # 7. 保存清理后的测试集
    print("\n💾 保存清理后的测试数据集...")
    output_file = 'stock_test_cleaned.csv'
    test_df_shuffled[['text', 'text_sentiment']].to_csv(output_file, index=False, encoding='utf-8')
    
    # 验证保存的文件
    saved_df = pd.read_csv(output_file, encoding='utf-8')
    print(f"✅ 测试数据集已保存为: {output_file}")
    print(f"📁 文件大小: {len(saved_df)} 行 × 2 列")
    
    # 8. 生成清理报告
    print("\n📋 生成清理报告...")
    report_content = f"""# 数据清理和测试集选取报告

## 处理信息
- **处理日期**: 2026-03-19
- **原始文件**: stock_market_crash_2022.csv
- **清理后测试集**: stock_test_cleaned.csv
- **随机种子**: {SEED}

## 数据统计

### 原始数据
- **总行数**: {len(df)}
- **情感标签分布**:
"""
    
    for label, count in df['text_sentiment'].value_counts().sort_index().items():
        percent = count / len(df) * 100
        report_content += f"  - 标签 {label}: {count} 行 ({percent:.2f}%)\n"
    
    report_content += f"""
### 编码问题检测
- **检测到编码问题的数据**: {problem_count} 行 ({problem_count/len(df)*100:.2f}%)
- **清理后仍有问题的数据**: {still_problem_count} 行 ({still_problem_count/len(df_clean)*100:.2f}%)

### 清理后数据
- **总行数**: {len(df_valid)}
- **移除行数**: {len(df) - len(df_valid)}
- **移除比例**: {((len(df) - len(df_valid))/len(df)*100):.2f}%
- **有效文本比例**: {(valid_count/len(df_clean)*100):.2f}%
- **清理后情感标签分布**:
"""
    
    for label, count in sentiment_counts.items():
        percent = count / len(df_valid) * 100
        report_content += f"  - 标签 {label}: {count} 行 ({percent:.2f}%)\n"
    
    report_content += f"""
### 文本长度统计
- **平均长度**: {df_valid['text_length'].mean():.2f} 字符
- **最小长度**: {df_valid['text_length'].min()} 字符
- **最大长度**: {df_valid['text_length'].max()} 字符
- **中位数**: {df_valid['text_length'].median():.2f} 字符

### 测试数据集
- **总行数**: {len(test_df_shuffled)}
- **每个类别目标样本数**: {samples_per_class}
- **实际情感标签分布**:
"""
    
    for label, count in test_counts.items():
        percent = count / len(test_df_shuffled) * 100
        report_content += f"  - 标签 {label}: {count} 行 ({percent:.2f}%)\n"
    
    report_content += f"""
## 清理步骤
1. **编码问题检测**: 检测常见的UTF-8解码错误
2. **文本清理**:
   - 修复编码错误
   - 标准化换行符和空格
   - 标准化标签格式
   - 移除控制字符
3. **有效性检查**:
   - 检查文本长度（≥3字符）
   - 检查是否包含有效字符
   - 检查是否仍有编码问题
4. **样本选取**:
   - 从每个情感类别随机选取 {samples_per_class} 行
   - 随机打乱数据顺序
5. **文件保存**: 保存为 stock_test_cleaned.csv

## 文件列表
1. `stock_market_crash_2022.csv` - 原始数据集
2. `stock_test_cleaned.csv` - 清理后的测试数据集
3. `clean_and_select_test_data.py` - 本清理脚本

## 使用说明
清理后的测试数据集已准备好用于模型测试，所有文本都已标准化，无编码问题。
"""
    
    # 保存报告
    report_file = 'data_cleaning_report.md'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"✅ 清理报告已保存为: {report_file}")
    
    # 9. 显示清理前后的对比示例
    print("\n📄 清理前后对比示例:")
    print("-" * 80)
    
    # 随机选择5个样本显示清理效果
    sample_indices = random.sample(range(min(5, len(df_valid))), 3)
    
    for i in sample_indices:
        original_text = df.iloc[i]['text'] if i < len(df) else "N/A"
        cleaned_text = df_valid.iloc[i]['text'] if i < len(df_valid) else "N/A"
        
        print(f"\n示例 {i+1}:")
        print(f"原始文本: {original_text[:100]}...")
        print(f"清理后文本: {cleaned_text[:100]}...")
        print(f"情感标签: {df_valid.iloc[i]['text_sentiment']}")
        print("-" * 40)
    
    print("\n🎉 数据清理和测试集选取完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()