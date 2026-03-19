# 股票市场情感分析模型测试指南

## 项目概述

本项目提供了多个脚本，用于在股票市场崩盘测试数据集上评估不同模型的性能。测试数据集包含300条均衡分布的样本（negative, neutral, positive各100条）。

## 文件结构

```
Data 3 - Huge_crash_in_the_Stock_market/
├── stock_market_crash_2022.csv      # 原始数据集
├── stock_test.csv                   # 生成的测试数据集（300条）
├── create_test_dataset.ipynb        # 测试数据集生成脚本
├── model_test_script.py             # 完整模型测试脚本
├── lightweight_model_test.py        # 轻量级模型测试脚本
├── test_qwen_minicpm.py             # Qwen和MiniCPM零样本测试脚本
└── README_MODEL_TEST.md             # 本指南
```

## 测试数据集信息

- **文件**: `stock_test.csv`
- **样本数**: 300条
- **分布**: negative(100), neutral(100), positive(100)
- **列**: `text` (文本), `text_sentiment` (情感标签: 0/1/2)

## 模型测试脚本

### 1. 完整模型测试脚本 (`model_test_script.py`)

**特点**:
- 支持Qwen3.5-0.8B和MiniCPM4-0.5B模型
- 完整的评估指标（准确率、精确率、召回率、F1分数）
- 详细的分类报告和混淆矩阵
- 结果自动保存为JSON和文本格式

**使用方法**:
```bash
# 安装依赖
pip install torch transformers pandas numpy scikit-learn tqdm

# 运行测试
python model_test_script.py
```

**配置选项**:
- 修改 `sample_size` 调整测试样本数
- 修改 `device` 设置使用CPU或GPU
- 在 `models_config` 中添加更多模型

### 2. 轻量级模型测试脚本 (`lightweight_model_test.py`)

**特点**:
- 使用较小的预训练模型（DistilBERT, RoBERTa-base）
- 使用pipeline简化代码
- 适合快速原型测试
- 使用30个样本进行测试

**使用方法**:
```bash
# 安装依赖
pip install torch transformers pandas numpy scikit-learn tqdm

# 运行测试
python lightweight_model_test.py
```

### 3. Qwen和MiniCPM零样本测试脚本 (`test_qwen_minicpm.py`)

**特点**:
- 专门测试Qwen3.5-0.8B和MiniCPM4-0.5B
- 使用零样本分类方法
- 不需要训练，直接推理
- 使用20个样本进行测试（减少下载时间）

**使用方法**:
```bash
# 安装依赖
pip install torch transformers pandas numpy scikit-learn tqdm

# 运行测试
python test_qwen_minicpm.py
```

## 模型说明

### 1. Qwen3.5-0.8B
- **模型ID**: `Qwen/Qwen2.5-0.5B-Instruct`
- **类型**: 指令微调的语言模型
- **参数量**: 约5亿参数
- **特点**: 支持中文，指令跟随能力强

### 2. MiniCPM4-0.5B
- **模型ID**: `openbmb/MiniCPM4-0.5B`
- **类型**: 多模态模型
- **参数量**: 约5亿参数
- **特点**: 支持文本和图像，中英文双语

### 3. 其他可用模型
- `facebook/bart-large-mnli`: 专门用于零样本分类
- `distilbert-base-uncased`: 轻量级BERT模型
- `roberta-base`: RoBERTa基础模型

## 评估指标

所有脚本都会计算以下指标：

1. **准确率 (Accuracy)**: 正确预测的比例
2. **精确率 (Precision)**: 预测为正例中实际为正例的比例
3. **召回率 (Recall)**: 实际为正例中被正确预测的比例
4. **F1分数 (F1-Score)**: 精确率和召回率的调和平均
5. **推理时间**: 模型预测所需时间
6. **分类报告**: 每个类别的详细指标

## 结果输出

测试完成后，结果会保存在以下目录：

### `model_test_script.py` 输出:
```
results/
├── model_test_results_YYYYMMDD_HHMMSS.json  # 详细结果
├── model_comparison_YYYYMMDD_HHMMSS.json    # 比较结果
└── test_report_YYYYMMDD_HHMMSS.txt          # 文本报告
```

### `lightweight_model_test.py` 输出:
```
lightweight_results/
├── model_test_YYYYMMDD_HHMMSS.json          # 详细结果
└── test_report_YYYYMMDD_HHMMSS.txt          # 文本报告
```

### `test_qwen_minicpm.py` 输出:
```
zero_shot_results/
├── zero_shot_test_YYYYMMDD_HHMMSS.json      # 详细结果
└── detailed_report_YYYYMMDD_HHMMSS.md       # Markdown报告
```

## 自定义配置

### 修改测试样本数
```python
# 在脚本中修改 sample_size 参数
tester = ZeroShotModelTester(sample_size=50)  # 使用50个样本
```

### 添加新模型
```python
# 在 models_config 中添加新模型
self.models_config['new-model'] = {
    'model_id': 'huggingface/model-id',
    'type': 'classifier',  # 或 'causal_lm'
    'description': '模型描述'
}
```

### 修改设备
```python
# 使用GPU（如果可用）
device = 'cuda' if torch.cuda.is_available() else 'cpu'
tester = StockMarketSentimentTester(device=device)
```

## 故障排除

### 1. 模型下载失败
```bash
# 设置代理（如果需要）
export HF_ENDPOINT=https://hf-mirror.com

# 或使用国内镜像
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 内存不足
- 减少 `sample_size` 参数
- 使用 `lightweight_model_test.py`
- 确保有足够的RAM/VRAM

### 3. 依赖安装失败
```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

## 扩展建议

1. **增加更多模型**: 在 `models_config` 中添加新的Hugging Face模型
2. **调整提示词**: 修改prompt_template以获得更好的零样本性能
3. **批量处理**: 增加batch_size参数提高推理速度
4. **可视化**: 添加混淆矩阵和ROC曲线的可视化
5. **交叉验证**: 实现k折交叉验证以获得更稳定的结果

## 联系信息

如有问题或建议，请联系：
- **姓名**: 刘思媛
- **邮箱**: 23101026d@connect.polyu.hk
- **项目**: DSAI4205 - 股票市场崩盘情感分析

## 许可证

本项目仅供学术研究使用。