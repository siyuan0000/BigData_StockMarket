# Traditional Machine Learning Models Comparison Report

## Executive Summary

This report compares the performance of traditional machine learning models for stock market sentiment analysis. We evaluated two models: **Random Forest** and **Logistic Regression**, using TF-IDF features extracted from financial tweets and news text.

### Key Findings

1. **Logistic Regression outperforms Random Forest** with 60.5% accuracy vs 57.7%
2. **Both models are extremely fast** - training and inference take less than 0.1 seconds
3. **Feature importance reveals meaningful patterns** - financial terms are key predictors
4. **Class imbalance affects performance** - Positive sentiment is hardest to predict

## Model Performance Comparison

| Model | Accuracy | Training Time (s) | Inference Time (s) | Total Time (s) |
|-------|----------|-------------------|-------------------|----------------|
| Logistic Regression | 0.6050 | 0.02 | 0.00 | 0.02 |
| Random Forest | 0.5765 | 0.08 | 0.01 | 0.09 |

## Detailed Analysis

### 1. Logistic Regression (Accuracy: 60.5%)

**Strengths:**
- Fastest training and inference
- Clear interpretability through coefficients
- Good balance across all classes

**Classification Report:**
```
              precision    recall  f1-score   support

    Negative       0.66      0.60      0.63        92
     Neutral       0.59      0.78      0.67       106
    Positive       0.56      0.39      0.46        83

    accuracy                           0.60       281
   macro avg       0.60      0.59      0.59       281
weighted avg       0.60      0.60      0.59       281
```

**Key Features by Class:**
- **Negative**: `stockmarketcrash`, `bearmarket`, `green`, `bloodbath`
- **Neutral**: `like`, `good`, `yes`, `best`, `better`
- **Positive**: `crash`, `war`, `stop`, `shit`, `money`

### 2. Random Forest (Accuracy: 57.7%)

**Strengths:**
- Robust to outliers
- Captures non-linear relationships
- Feature importance ranking

**Classification Report:**
```
              precision    recall  f1-score   support

    Negative       0.63      0.73      0.68        92
     Neutral       0.52      0.73      0.61       106
    Positive       0.67      0.22      0.33        83

    accuracy                           0.58       281
   macro avg       0.61      0.56      0.54       281
weighted avg       0.60      0.58      0.55       281
```

**Top 20 Important Features:**
1. `stockmarketcrash` (0.0639)
2. `bearmarket` (0.0477)
3. `like` (0.0387)
4. `good` (0.0292)
5. `crash` (0.0212)
6. `best` (0.0169)
7. `strong` (0.0135)
8. `stockmarket` (0.0128)
9. `market` (0.0121)
10. `biden` (0.0117)

## Dataset Information

- **Total samples**: 1,403
- **Classes**: 3 (Negative, Neutral, Positive)
- **Class distribution**: 
  - Negative: 460 samples (32.8%)
  - Neutral: 527 samples (37.6%)
  - Positive: 416 samples (29.6%)
- **Test set**: 281 samples (20% of total)

## Technical Implementation

### Feature Engineering
- **TF-IDF Vectorization** with 3,000 maximum features
- **N-grams**: Unigrams and bigrams (1-2)
- **Stop words**: English stop words removed
- **Vocabulary size**: 2,818 terms

### Model Configuration
- **Random Forest**: 100 trees, max depth 20
- **Logistic Regression**: L2 regularization, max iterations 1000
- **Cross-validation**: Stratified 80/20 train/test split
- **Random seed**: 42 for reproducibility

## Comparison with Previous Models

Let's compare traditional ML models with previously evaluated deep learning models:

| Model Type | Model | Accuracy | Inference Time | Notes |
|------------|-------|----------|----------------|-------|
| **Traditional ML** | Logistic Regression | 60.5% | <0.01s | Fast, interpretable |
| **Traditional ML** | Random Forest | 57.7% | 0.01s | Robust, feature importance |
| **Fine-tuned** | RoBERTa-base | 68.7% | 5.00s | Best accuracy, slower |
| **Zero-shot LLM** | Qwen3.5-4B | 56.7% | 25.00s | No training needed |
| **Lightweight LLM** | MiniCPM4-0.5B | 42.0% | 15.20s | Resource-efficient |
| **Lightweight LLM** | Qwen2.5-0.5B | 32.0% | 17.13s | Baseline comparison |

## Key Insights

### 1. **Speed vs Accuracy Trade-off**
- Traditional ML models are **50-2500x faster** than LLMs
- RoBERTa provides best accuracy but is much slower
- Logistic Regression offers best balance for real-time applications

### 2. **Feature Interpretability**
- Traditional ML provides clear feature importance
- Financial terms like `stockmarketcrash` and `bearmarket` are strong negative indicators
- Positive sentiment is harder to predict with simple features

### 3. **Class Performance Patterns**
- **Neutral class** has highest recall (78% for Logistic Regression)
- **Positive class** has lowest recall (39% for Logistic Regression)
- **Negative class** has balanced precision/recall

## Recommendations

### For Production Deployment
1. **Real-time applications**: Use Logistic Regression (fastest, good accuracy)
2. **Accuracy-critical applications**: Use RoBERTa (best accuracy, acceptable speed)
3. **Interpretability requirements**: Use Random Forest (feature importance)

### For Further Improvement
1. **Address class imbalance**: Use class weighting or oversampling
2. **Feature engineering**: Add sentiment lexicons, financial indicators
3. **Model ensembling**: Combine traditional ML with deep learning
4. **Hyperparameter tuning**: Grid search for optimal parameters

### For Research
1. **Compare with more models**: SVM, Gradient Boosting, Neural Networks
2. **Advanced features**: BERT embeddings, sentiment scores, topic modeling
3. **Multi-modal approach**: Combine text with market indicators

## Conclusion

Traditional machine learning models provide a **fast and interpretable** alternative to deep learning for stock market sentiment analysis. While they don't achieve the highest accuracy of fine-tuned transformers, their speed and transparency make them suitable for many practical applications.

**Logistic Regression** emerges as the best traditional ML model with 60.5% accuracy and near-instant inference, making it ideal for real-time sentiment analysis systems.

---

**Report Generated**: 2026-03-19 23:50 (HKT)  
**Evaluation Environment**: Python 3.12, scikit-learn 1.8.0  
**Dataset**: Stock Market Crash Sentiment Analysis (1,403 samples)  
**GitHub Repository**: https://github.com/siyuan0000/BigData_StockMarket