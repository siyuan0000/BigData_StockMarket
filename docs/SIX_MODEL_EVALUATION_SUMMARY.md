# Six Model Evaluation Summary
## Stock Market Sentiment Analysis Project

**Project Repository**: https://github.com/siyuan0000/BigData_StockMarket  
**Evaluation Date**: 2026-03-19  
**Student**: 刘思媛 (23101026d@connect.polyu.hk)

---

## Executive Summary

This project evaluates six different machine learning models for stock market sentiment analysis using a dataset of 1,403 financial tweets and news texts. The models range from traditional machine learning algorithms to large language models, providing a comprehensive comparison of different approaches.

### Key Findings

1. **Fine-tuned RoBERTa achieves the highest accuracy** (68.67%) but is slower
2. **Traditional ML models offer the best speed-accuracy balance** (60.50% accuracy, <0.01s inference)
3. **LLMs provide zero-shot capability** but are significantly slower
4. **Feature importance reveals meaningful patterns** in financial sentiment

---

## Model Performance Comparison

| Rank | Model | Accuracy | Inference Time | Speed Factor | Best For |
|------|-------|----------|----------------|--------------|----------|
| 🥇 1 | **RoBERTa-base (Fine-tuned)** | 68.67% | 5.00s | 1x | Maximum accuracy |
| 🥈 2 | **Logistic Regression** | 60.50% | <0.01s | **500x** | Real-time applications |
| 🥉 3 | **Random Forest** | 57.65% | 0.01s | **500x** | Interpretability |
| 4️⃣ 4 | **Qwen3.5-4B (Zero-shot)** | 56.67% | 25.00s | 0.2x | No training needed |
| 5️⃣ 5 | **MiniCPM4-0.5B** | 42.00% | 15.20s | 0.33x | Resource-constrained |
| 6️⃣ 6 | **Qwen2.5-0.5B** | 32.00% | 17.13s | 0.29x | Baseline comparison |

---

## Detailed Model Analysis

### 1. RoBERTa-base (Fine-tuned) - Best Accuracy
- **Accuracy**: 68.67%
- **Training**: Required fine-tuning on labeled data
- **Inference**: 5.00 seconds
- **Strengths**: State-of-the-art performance, understands context
- **Weaknesses**: Slow inference, requires training data
- **Use Case**: When maximum accuracy is critical

### 2. Logistic Regression - Best Balance
- **Accuracy**: 60.50%
- **Training**: 0.02 seconds
- **Inference**: <0.01 seconds
- **Strengths**: Extremely fast, interpretable coefficients
- **Weaknesses**: Linear model, may miss complex patterns
- **Use Case**: Real-time sentiment analysis systems

### 3. Random Forest - Most Interpretable
- **Accuracy**: 57.65%
- **Training**: 0.08 seconds
- **Inference**: 0.01 seconds
- **Strengths**: Feature importance ranking, robust to outliers
- **Weaknesses**: Ensemble of many trees, less efficient
- **Use Case**: When understanding feature importance is crucial

### 4. Qwen3.5-4B (Zero-shot) - No Training Needed
- **Accuracy**: 56.67%
- **Training**: None (zero-shot)
- **Inference**: 25.00 seconds
- **Strengths**: No training data needed, general knowledge
- **Weaknesses**: Very slow, computationally expensive
- **Use Case**: Quick prototyping without labeled data

### 5. MiniCPM4-0.5B - Resource Efficient LLM
- **Accuracy**: 42.00%
- **Training**: None (zero-shot)
- **Inference**: 15.20 seconds
- **Strengths**: Smaller model size, faster than larger LLMs
- **Weaknesses**: Lower accuracy, still relatively slow
- **Use Case**: When LLM capability is needed but resources are limited

### 6. Qwen2.5-0.5B - Baseline LLM
- **Accuracy**: 32.00%
- **Training**: None (zero-shot)
- **Inference**: 17.13 seconds
- **Strengths**: Smallest LLM tested
- **Weaknesses**: Lowest accuracy among all models
- **Use Case**: Establishing baseline LLM performance

---

## Dataset Information

- **Total Samples**: 1,403 financial tweets and news texts
- **Classes**: 3 (Negative, Neutral, Positive)
- **Class Distribution**:
  - Negative: 460 samples (32.8%)
  - Neutral: 527 samples (37.6%)
  - Positive: 416 samples (29.6%)
- **Test Set**: 281 samples (20% of total)

## Feature Analysis

### Key Features Identified by Traditional ML Models

**Most Important Features for Negative Sentiment:**
1. `stockmarketcrash` - Strong negative indicator
2. `bearmarket` - Market downturn indicator
3. `bloodbath` - Extreme negative sentiment
4. `crash` - Market crash references

**Most Important Features for Neutral Sentiment:**
1. `like` - Common in neutral statements
2. `good` - Positive but not extreme
3. `yes` - Affirmative responses
4. `best` - Comparative statements

**Most Important Features for Positive Sentiment:**
1. `strong` - Market strength indicators
2. `good` - General positivity
3. `best` - Superior performance
4. `better` - Improvement indicators

## Technical Implementation

### Feature Engineering
- **Text Cleaning**: Removal of special characters, URLs, mentions
- **TF-IDF Vectorization**: 3,000 maximum features
- **N-grams**: Unigrams and bigrams (1-2)
- **Stop Words**: English stop words removed

### Model Configurations
- **Traditional ML**: Scikit-learn with default parameters
- **RoBERTa**: Hugging Face transformers, fine-tuned for 3 epochs
- **LLMs**: Zero-shot inference with prompt engineering

### Evaluation Metrics
- **Primary Metric**: Accuracy (correct predictions / total predictions)
- **Secondary Metrics**: Precision, Recall, F1-score per class
- **Speed Metrics**: Training time, inference time, total time

## Recommendations

### For Different Use Cases

#### 1. Production Deployment
- **Real-time systems**: Logistic Regression (fastest, 60.5% accuracy)
- **Accuracy-critical systems**: RoBERTa (68.7% accuracy, acceptable speed)
- **Interpretable systems**: Random Forest (feature importance)

#### 2. Research and Development
- **Baseline establishment**: Qwen2.5-0.5B (32.0% accuracy)
- **Zero-shot capability**: Qwen3.5-4B (56.7% accuracy)
- **Resource efficiency**: MiniCPM4-0.5B (42.0% accuracy)

#### 3. Educational Purposes
- **Understanding ML**: Logistic Regression (simple, interpretable)
- **Understanding ensemble methods**: Random Forest
- **Understanding transformers**: RoBERTa
- **Understanding LLMs**: Qwen models

### Future Work Suggestions

1. **Address class imbalance** with weighting or sampling techniques
2. **Experiment with ensemble methods** combining traditional ML and deep learning
3. **Try more advanced feature engineering** including sentiment lexicons
4. **Evaluate on larger datasets** to confirm findings
5. **Test additional models** like SVM, Gradient Boosting, and Neural Networks

## Conclusion

This comprehensive evaluation of six different models for stock market sentiment analysis reveals important trade-offs between accuracy, speed, and interpretability:

1. **For maximum accuracy**, fine-tuned transformers like RoBERTa are best
2. **For real-time applications**, traditional ML models offer the best balance
3. **For zero-shot capability**, large language models provide reasonable accuracy without training
4. **For interpretability**, traditional ML models with feature importance are ideal

The choice of model depends on the specific requirements of the application, including accuracy needs, inference speed constraints, available computational resources, and the need for interpretability.

---

**Project Structure**:  
- `src/` - Source code for data processing and model evaluation  
- `results/` - All evaluation results and reports  
- `docs/` - Project documentation (this file)  
- `configs/` - Configuration files  
- `requirements/` - Dependency specifications  

**GitHub Repository**: https://github.com/siyuan0000/BigData_StockMarket  
**Last Commit**: f357067 - Add traditional ML model evaluations  

**Contact**: 刘思媛 (23101026d@connect.polyu.hk)