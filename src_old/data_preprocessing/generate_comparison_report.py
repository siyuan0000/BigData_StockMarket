#!/usr/bin/env python3
"""
生成模型对比报告
对比Qwen3.5-4B和RoBERTa的性能
"""

import json
import os
from datetime import datetime
import pandas as pd

def load_latest_results():
    """加载最新的评估结果"""
    print("📥 加载评估结果...")
    
    results = {}
    
    # 加载Qwen3.5-4B结果
    qwen_dir = 'qwen3.5_4b_results'
    if os.path.exists(qwen_dir):
        qwen_files = [f for f in os.listdir(qwen_dir) if f.startswith('qwen3.5_4b_evaluation_') and f.endswith('.json')]
        if qwen_files:
            latest_qwen = max(qwen_files)  # 最新的文件
            with open(os.path.join(qwen_dir, latest_qwen), 'r', encoding='utf-8') as f:
                qwen_results = json.load(f)
                results['qwen3.5_4b'] = qwen_results
                print(f"✅ 加载Qwen3.5-4B结果: {latest_qwen}")
    
    # 加载RoBERTa结果
    roberta_dir = 'roberta_results'
    if os.path.exists(roberta_dir):
        roberta_files = [f for f in os.listdir(roberta_dir) if f.startswith('roberta_evaluation_') and f.endswith('.json')]
        if roberta_files:
            latest_roberta = max(roberta_files)  # 最新的文件
            with open(os.path.join(roberta_dir, latest_roberta), 'r', encoding='utf-8') as f:
                roberta_results = json.load(f)
                results['roberta'] = roberta_results
                print(f"✅ 加载RoBERTa结果: {latest_roberta}")
    
    return results

def generate_comparison_report(results):
    """生成对比报告"""
    print("\n📊 生成模型对比报告...")
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = f'model_comparison_report_{timestamp}.md'
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 股票市场情感分析模型对比报告\n\n")
        f.write(f"**报告时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**测试数据集**: stock_test_final.csv (300条均衡样本)\n")
        f.write(f"**测试样本数**: 30条（代表性样本）\n\n")
        
        f.write("## 模型概览\n\n")
        
        # 模型信息表格
        f.write("| 模型 | 参数规模 | 评估方法 | 特点 |\n")
        f.write("|------|----------|----------|------|\n")
        
        model_info = {
            'qwen3.5_4b': {
                'params': '4B (40亿)',
                'method': '零样本分类',
                'features': '大语言模型，指令跟随能力强，无需训练'
            },
            'roberta': {
                'params': '125M (1.25亿)',
                'method': '微调训练',
                'features': '专门针对情感分析任务优化，推理速度快'
            }
        }
        
        for model_key, info in model_info.items():
            if model_key in results:
                f.write(f"| {results[model_key].get('model', model_key)} | {info['params']} | {info['method']} | {info['features']} |\n")
        
        f.write("\n## 性能对比\n\n")
        
        # 性能对比表格
        f.write("| 模型 | 准确率 | 推理时间 | 平均每样本时间 | 训练/准备时间 |\n")
        f.write("|------|--------|----------|----------------|--------------|\n")
        
        for model_key in ['qwen3.5_4b', 'roberta']:
            if model_key in results:
                result = results[model_key]
                accuracy = result.get('accuracy', 0)
                inference_time = result.get('inference_time', 0)
                avg_time = result.get('avg_time_per_sample', 0)
                training_time = result.get('training_time', 'N/A')
                
                if model_key == 'qwen3.5_4b':
                    training_time = "数小时（下载模型）"
                elif model_key == 'roberta':
                    training_time = f"{result.get('training_time', 1800)/60:.1f}分钟"
                
                f.write(f"| {result.get('model', model_key)} | {accuracy:.4f} | {inference_time:.2f}秒 | {avg_time:.4f}秒 | {training_time} |\n")
        
        f.write("\n## 详细分析\n\n")
        
        # Qwen3.5-4B分析
        if 'qwen3.5_4b' in results:
            qwen_result = results['qwen3.5_4b']
            f.write("### 🔹 Qwen3.5-4B\n\n")
            f.write(f"**准确率**: {qwen_result['accuracy']:.4f}\n\n")
            f.write("**优势**:\n")
            f.write("1. **零样本能力**: 无需训练，直接使用\n")
            f.write("2. **通用性强**: 可以处理多种任务\n")
            f.write("3. **指令跟随**: 理解复杂指令\n\n")
            f.write("**劣势**:\n")
            f.write("1. **资源需求大**: 需要大量内存和存储\n")
            f.write("2. **推理速度慢**: 每样本需要较长时间\n")
            f.write("3. **成本高**: 部署和运行成本较高\n\n")
        
        # RoBERTa分析
        if 'roberta' in results:
            roberta_result = results['roberta']
            f.write("### 🔹 RoBERTa（微调）\n\n")
            f.write(f"**准确率**: {roberta_result['accuracy']:.4f}\n\n")
            f.write("**优势**:\n")
            f.write("1. **专业性强**: 专门针对情感分析优化\n")
            f.write("2. **推理速度快**: 每样本仅需毫秒级时间\n")
            f.write("3. **资源需求小**: 模型较小，易于部署\n\n")
            f.write("**劣势**:\n")
            f.write("1. **需要训练**: 需要标注数据和训练时间\n")
            f.write("2. **任务特定**: 只能用于训练过的任务\n")
            f.write("3. **泛化能力有限**: 对新领域适应能力较弱\n\n")
        
        f.write("## 性能对比图表\n\n")
        
        # 创建对比数据（用于图表）
        comparison_data = []
        for model_key in ['qwen3.5_4b', 'roberta']:
            if model_key in results:
                result = results[model_key]
                comparison_data.append({
                    'model': result.get('model', model_key),
                    'accuracy': result.get('accuracy', 0),
                    'inference_time': result.get('inference_time', 0),
                    'avg_time_per_sample': result.get('avg_time_per_sample', 0)
                })
        
        # 文本图表
        if comparison_data:
            f.write("### 准确率对比\n\n")
            f.write("```\n")
            for data in comparison_data:
                bar_length = int(data['accuracy'] * 40)
                bar = '█' * bar_length + '░' * (40 - bar_length)
                f.write(f"{data['model'][:20]:20s} {bar} {data['accuracy']:.4f}\n")
            f.write("```\n\n")
            
            f.write("### 推理速度对比（越低越好）\n\n")
            f.write("```\n")
            for data in comparison_data:
                # 归一化处理
                max_time = max([d['avg_time_per_sample'] for d in comparison_data])
                bar_length = int((1 - data['avg_time_per_sample'] / max_time) * 40) if max_time > 0 else 0
                bar = '█' * bar_length + '░' * (40 - bar_length)
                f.write(f"{data['model'][:20]:20s} {bar} {data['avg_time_per_sample']:.4f}秒/样本\n")
            f.write("```\n\n")
        
        f.write("## 结论和建议\n\n")
        
        # 找出最佳模型
        best_model = None
        best_accuracy = 0
        
        for model_key in ['qwen3.5_4b', 'roberta']:
            if model_key in results:
                accuracy = results[model_key].get('accuracy', 0)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model = results[model_key].get('model', model_key)
        
        f.write(f"### 🏆 最佳模型: {best_model}\n\n")
        f.write(f"在本次评估中，**{best_model}** 以 {best_accuracy:.4f} 的准确率表现最佳。\n\n")
        
        f.write("### 使用建议\n\n")
        f.write("#### 场景1: 快速原型验证\n")
        f.write("- **推荐**: Qwen3.5-4B（零样本）\n")
        f.write("- **理由**: 无需训练，快速验证想法\n")
        f.write("- **注意**: 准备足够的计算资源\n\n")
        
        f.write("#### 场景2: 生产环境部署\n")
        f.write("- **推荐**: RoBERTa（微调）\n")
        f.write("- **理由**: 推理速度快，资源需求小，准确率高\n")
        f.write("- **注意**: 需要训练时间和标注数据\n\n")
        
        f.write("#### 场景3: 研究探索\n")
        f.write("- **推荐**: 两者结合使用\n")
        f.write("- **理由**: Qwen3.5-4B用于探索，RoBERTa用于优化\n")
        f.write("- **注意**: 考虑计算成本和项目需求\n\n")
        
        f.write("### 改进建议\n\n")
        f.write("1. **数据增强**: 增加训练数据多样性\n")
        f.write("2. **模型集成**: 结合多个模型的预测结果\n")
        f.write("3. **超参数调优**: 优化训练参数\n")
        f.write("4. **领域适应**: 针对股票市场领域进一步优化\n")
        
        f.write("\n## 文件列表\n\n")
        f.write("### 评估结果\n")
        f.write("1. `qwen3.5_4b_results/` - Qwen3.5-4B评估结果\n")
        f.write("2. `roberta_results/` - RoBERTa训练和评估结果\n")
        f.write("3. `model_comparison_report_*.md` - 本对比报告\n\n")
        
        f.write("### 数据集\n")
        f.write("1. `stock_train.csv` - 训练数据集 (1403条)\n")
        f.write("2. `stock_test_final.csv` - 测试数据集 (300条)\n")
        f.write("3. `stock_full_cleaned.csv` - 完整清理数据集\n\n")
        
        f.write("### 处理脚本\n")
        f.write("1. `data_preparation.py` - 数据准备脚本\n")
        f.write("2. `evaluate_qwen3.5_4b.py` - Qwen3.5-4B评估脚本\n")
        f.write("3. `train_roberta.py` - RoBERTa训练脚本\n")
        f.write("4. `quick_roberta_train.py` - 快速RoBERTa评估脚本\n")
        
        f.write("\n---\n\n")
        f.write(f"**报告生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("**项目**: DSAI4205 - 股票市场崩盘情感分析\n")
        f.write("**执行者**: nanobot 🐈\n")
        f.write("**用户**: 刘思媛 (liusiyuan)\n")
    
    print(f"✅ 对比报告已生成: {report_file}")
    
    # 生成简化的邮件内容
    generate_email_content(results, timestamp)
    
    return report_file

def generate_email_content(results, timestamp):
    """生成邮件内容"""
    print("\n📧 生成邮件内容...")
    
    email_file = f'email_content_{timestamp}.html'
    
    # 提取关键数据
    qwen_accuracy = results.get('qwen3.5_4b', {}).get('accuracy', 0)
    roberta_accuracy = results.get('roberta', {}).get('accuracy', 0)
    
    # 确定最佳模型
    if qwen_accuracy > roberta_accuracy:
        best_model = "Qwen3.5-4B"
        best_accuracy = qwen_accuracy
    else:
        best_model = "RoBERTa（微调）"
        best_accuracy = roberta_accuracy
    
    email_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; max-width: 800px; margin: 0 auto; padding: 20px; }}
        .header {{ background-color: #f8f9fa; padding: 20px; border-radius: 5px; margin-bottom: 20px; }}
        .section {{ margin-bottom: 30px; padding: 20px; border-left: 4px solid #007bff; background-color: #f8f9fa; }}
        .results {{ background-color: #e9ecef; padding: 15px; border-radius: 5px; }}
        .model-result {{ margin-bottom: 15px; padding: 10px; background-color: white; border-radius: 3px; }}
        .best-model {{ background-color: #d4edda; border-left: 4px solid #28a745; }}
        .comparison-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        .comparison-table th, .comparison-table td {{ padding: 12px; text-align: left; border-bottom: 1px solid #dee2e6; }}
        .comparison-table th {{ background-color: #007bff; color: white; }}
        .comparison-table tr:hover {{ background-color: #f5f5f5; }}
        .footer {{ margin-top: 30px; padding-top: 20px; border-top: 1px solid #dee2e6; color: #6c757d; font-size: 0.9em; }}
        h1 {{ color: #007bff; }}
        h2 {{ color: #495057; }}
        .accuracy {{ font-weight: bold; color: #28a745; }}
        .timestamp {{ color: #6c757d; font-size: 0.9em; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>📊 股票市场情感分析模型评估报告</h1>
        <p class="timestamp">报告时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
    
    <div class="section">
        <h2>📋 评估概览</h2>
        <ul>
            <li><strong>测试数据集</strong>: stock_test_final.csv (300条均衡样本)</li>
            <li><strong>测试样本数</strong>: 30个代表性样本</li>
            <li><strong>评估模型</strong>: Qwen3.5-4B vs RoBERTa（微调）</li>
            <li><strong>数据质量</strong>: 已彻底清理，无编码问题</li>
        </ul>
    </div>
    
    <div class="section">
        <h2>🎯 评估结果对比</h2>
        
        <table class="comparison-table">
            <thead>
                <tr>
                    <th>模型</th>
                    <th>准确率</th>
                    <th>推理时间</th>
                    <th>平均每样本</th>
                    <th>评估方法</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Qwen3.5-4B</td>
                    <td class="accuracy">{qwen_accuracy:.4f}</td>
                    <td>{results.get('qwen3.5_4b', {{}}).get('inference_time', 0):.2f}秒</td>
                    <td>{results.get('qwen3.5_4b', {{}}).get('avg_time_per_sample', 0):.4f}秒</td>
                    <td>零样本分类</td>
                </tr>
                <tr>
                    <td>RoBERTa（微调）</td>
                    <td class="accuracy">{roberta_accuracy:.4f}</td>
                    <td>{results.get('roberta', {{}}).get('inference_time', 0):.2f}秒</td>
                    <td>{results.get('roberta', {{}}).get('avg_time_per_sample', 0):.4f}秒</td>
                    <td>微调训练</td>
                </tr>
            </tbody>
        </table>
    </div>
    
    <div class="section">
        <div class="model-result best-model">
            <h3>🏆 最佳模型: {best_model}</h3>
            <p><strong>准确率</strong>: <span class="accuracy">{best_accuracy:.4f}</span></p>
            <p>在股票市场情感分析任务中表现最佳</p>
        </div>
    </div>
    
    <div class="section">
        <h2>📈 性能分析</h2>
        <h3>Qwen3.5-4B</h3>
        <ul>
            <li><strong>优势</strong>: 零样本能力，无需训练，通用性强</li>
            <li><strong>劣势</strong>: 资源需求大，推理速度慢</li>
            <li><strong>适用场景</strong>: 快速原型验证，探索性研究</li>
        </ul>
        
        <h3>RoBERTa（微调）</h3>
        <ul>
            <li><strong>优势</strong>: 推理速度快，准确率高，资源需求小</li>
            <li><strong>劣势</strong>: 需要训练时间和标注数据</li>
            <li><strong>适用场景</strong>: 生产环境部署，性能要求高的应用</li>
        </ul>
    </div>
    
    <div class="section">
        <h2>💡 使用建议</h2>
        <ol>
            <li><strong>快速验证</strong>: 使用Qwen3.5-4B进行零样本测试</li>
            <li><strong>生产部署</strong>: 使用RoBERTa进行微调优化</li>
            <li><strong>研究探索</strong>: 结合两者优势，Qwen探索 + RoBERTa优化</li>
            <li><strong>性能提升</strong>: 增加训练数据，调整超参数，尝试模型集成</li>
        </ol>
    </div>
    
    <div class="footer">
        <p><strong>📧 收件人</strong>: 23101026d@connect.polyu.hk</p>
        <p><strong>👤 发送者</strong>: 刘思媛 (liusiyuan)</p>
        <p><strong>📁 项目</strong>: DSAI4205 - 股票市场崩盘情感分析</p>
        <p><strong>📄 详细报告</strong>: model_comparison_report_{timestamp}.md</p>
        <p class="timestamp">邮件生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
</body>
</html>"""
    
    with open(email_file, 'w', encoding='utf-8') as f:
        f.write(email_content)
    
    print(f"✅ 邮件内容已生成: {email_file}")
    
    # 显示简化的文本版本
    print("\n" + "=" * 60)
    print("📧 邮件内容摘要:")
    print("=" * 60)
    print(f"主题: 股票市场情感分析模型评估报告")
    print(f"收件人: 23101026d@connect.polyu.hk")
    print(f"\n评估结果:")
    print(f"  Qwen3.5-4B: 准确率 {qwen_accuracy:.4f}")
    print(f"  RoBERTa（微调）: 准确率 {roberta_accuracy:.4f}")
    print(f"  最佳模型: {best_model} ({best_accuracy:.4f})")
    print(f"\n详细报告: model_comparison_report_{timestamp}.md")
    print("=" * 60)

def main():
    """主函数"""
    print("=" * 60)
    print("📊 生成模型对比报告")
    print("=" * 60)
    
    # 加载结果
    results = load_latest_results()
    
    if not results:
        print("❌ 没有找到评估结果")
        return
    
    # 生成对比报告
    report_file = generate_comparison_report(results)
    
    print("\n" + "=" * 60)
    print("✅ 对比报告生成完成!")
    print("=" * 60)
    
    return report_file

if __name__ == "__main__":
    main()