# Project Reorganization Plan - English Structure

## Goal
Reorganize the folder structure to match GitHub-style large project conventions with English naming.

## Current Structure (Chinese)
```
00_原始数据/
01_清理数据/
02_处理脚本/
03_模型评估/
04_训练脚本/
05_评估结果/
06_最终报告/
07_文档资料/
08_临时文件/
```

## Proposed Structure (English)
```
stock-market-sentiment-analysis/
├── data/
│   ├── raw/                    # Original data
│   ├── processed/              # Cleaned data
│   └── splits/                 # Train/test splits
├── src/
│   ├── data_preprocessing/     # Data processing scripts
│   ├── model_evaluation/       # Model evaluation scripts
│   ├── model_training/         # Model training scripts
│   └── utils/                  # Utility functions
├── models/
│   ├── qwen3.5_4b/            # Qwen3.5-4B related
│   ├── roberta/               # RoBERTa related
│   └── lightweight/           # Lightweight models
├── results/
│   ├── evaluations/           # Evaluation results
│   ├── reports/              # Generated reports
│   └── logs/                 # Log files
├── docs/
│   ├── project/              # Project documentation
│   ├── technical/            # Technical documentation
│   └── api/                  # API documentation
├── notebooks/
│   ├── exploration/          # Data exploration notebooks
│   ├── analysis/             # Analysis notebooks
│   └── experiments/          # Experiment notebooks
├── tests/
│   ├── unit/                 # Unit tests
│   └── integration/          # Integration tests
├── configs/                  # Configuration files
├── scripts/                  # Utility scripts
├── requirements/             # Dependency files
└── README.md                 # Main README
```

## File Mapping Plan

### 1. Data Files
- `00_原始数据/` → `data/raw/`
- `01_清理数据/` → `data/processed/` and `data/splits/`

### 2. Source Code
- `02_处理脚本/` → `src/data_preprocessing/`
- `03_模型评估/` → `src/model_evaluation/`
- `04_训练脚本/` → `src/model_training/`

### 3. Results
- `05_评估结果/` → `results/evaluations/`
- `06_最终报告/` → `results/reports/`

### 4. Documentation
- `07_文档资料/` → `docs/project/`

### 5. Temporary Files
- `08_临时文件/` → Will be reviewed and either deleted or moved to appropriate locations

## Naming Conventions

### Files
- Use snake_case for Python scripts: `data_preprocessing.py`
- Use kebab-case for markdown files: `model-comparison-report.md`
- Use descriptive names: `train_roberta_sentiment.py` not `train.py`

### Directories
- Use lowercase with underscores for multi-word: `data_preprocessing/`
- Keep it simple and descriptive

## Implementation Steps

1. Create new directory structure
2. Move files to appropriate locations
3. Rename files to English names
4. Update import paths in scripts
5. Create new README and documentation
6. Clean up temporary files

## Benefits
1. **Professional**: Matches industry standards
2. **Collaborative**: Easy for others to understand
3. **Scalable**: Can grow with the project
4. **Maintainable**: Clear separation of concerns
5. **Portable**: Easy to move to GitHub/GitLab

Now implementing this reorganization.