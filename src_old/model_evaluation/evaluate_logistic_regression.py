#!/usr/bin/env python3
"""
Logistic Regression Model Evaluation Script
Evaluates Logistic Regression model on stock market sentiment data with 3 classes
"""

import pandas as pd
import numpy as np
import time
import json
from datetime import datetime
from pathlib import Path

# ML libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Set random seed for reproducibility
np.random.seed(42)

def load_and_prepare_data(data_path):
    """Load and prepare the dataset for traditional ML models"""
    print(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution:\n{df['text_sentiment'].value_counts().sort_index()}")
    
    # Check for missing values
    print(f"Missing values in text: {df['text'].isnull().sum()}")
    print(f"Missing values in sentiment: {df['text_sentiment'].isnull().sum()}")
    
    # Remove any rows with missing text
    df = df.dropna(subset=['text'])
    
    # Ensure sentiment labels are integers
    df['text_sentiment'] = df['text_sentiment'].astype(int)
    
    # Map sentiment values to meaningful labels
    sentiment_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    df['sentiment_label'] = df['text_sentiment'].map(sentiment_map)
    
    return df, sentiment_map

def extract_features(df, max_features=5000):
    """Extract TF-IDF features from text"""
    print("Extracting TF-IDF features...")
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words='english',
        ngram_range=(1, 2),  # Use unigrams and bigrams
        min_df=2,  # Ignore terms that appear in less than 2 documents
        max_df=0.95  # Ignore terms that appear in more than 95% of documents
    )
    
    # Fit and transform the text data
    X = vectorizer.fit_transform(df['text'])
    y = df['text_sentiment'].values
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    return X, y, vectorizer

def train_logistic_regression(X_train, X_test, y_train, y_test, vectorizer, sentiment_map):
    """Train and evaluate Logistic Regression classifier"""
    print("\n" + "="*60)
    print("Training Logistic Regression Classifier (Multi-class)")
    print("="*60)
    
    start_time = time.time()
    
    # Initialize Logistic Regression
    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        n_jobs=-1  # Use all available cores
    )
    
    # Train the model
    print("Training Logistic Regression...")
    lr_model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Make predictions
    print("Making predictions...")
    y_pred = lr_model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    inference_time = time.time() - start_time - training_time
    
    print(f"\nLogistic Regression Results:")
    print(f"  Training time: {training_time:.2f} seconds")
    print(f"  Inference time: {inference_time:.2f} seconds")
    print(f"  Accuracy: {accuracy:.4f}")
    
    # Detailed classification report
    print("\nClassification Report:")
    target_names = [sentiment_map[i] for i in sorted(sentiment_map.keys())]
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Confusion matrix
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, 
                         index=[f'True {name}' for name in target_names],
                         columns=[f'Pred {name}' for name in target_names])
    print(cm_df)
    
    # Feature coefficients (top 20 for each class)
    feature_names = vectorizer.get_feature_names_out()
    
    print("\nTop 10 Features for Each Class (by coefficient):")
    for class_idx, class_name in enumerate(target_names):
        coefficients = lr_model.coef_[class_idx]
        top_indices = np.argsort(coefficients)[-10:][::-1]
        
        print(f"\n{class_name}:")
        for idx in top_indices:
            print(f"  {feature_names[idx]}: {coefficients[idx]:.4f}")
    
    return {
        'model': 'Logistic Regression',
        'accuracy': float(accuracy),
        'training_time': float(training_time),
        'inference_time': float(inference_time),
        'total_time': float(training_time + inference_time),
        'predictions': y_pred.tolist(),
        'confusion_matrix': cm.tolist(),
        'sentiment_mapping': sentiment_map
    }

def save_results(results, output_dir):
    """Save evaluation results to files"""
    # Create output directory if it doesn't exist
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save detailed results
    for result in results:
        model_name = result['model'].replace(' ', '_').lower()
        output_file = output_dir / f"{model_name}_results_{timestamp}.json"
        
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"Saved {result['model']} results to {output_file}")
    
    # Save summary report
    summary_file = output_dir / f"logistic_regression_summary_{timestamp}.md"
    with open(summary_file, 'w') as f:
        f.write("# Logistic Regression Model Evaluation Summary (Multi-class)\n\n")
        f.write(f"**Evaluation Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Sentiment Mapping\n")
        f.write("| Value | Label |\n")
        f.write("|-------|-------|\n")
        sentiment_map = results[0]['sentiment_mapping']
        for value, label in sorted(sentiment_map.items()):
            f.write(f"| {value} | {label} |\n")
        
        f.write("\n## Model Performance\n\n")
        f.write("| Model | Accuracy | Training Time (s) | Inference Time (s) | Total Time (s) |\n")
        f.write("|-------|----------|-------------------|-------------------|----------------|\n")
        
        for result in results:
            f.write(f"| {result['model']} | {result['accuracy']:.4f} | {result['training_time']:.2f} | {result['inference_time']:.2f} | {result['total_time']:.2f} |\n")
        
        f.write("\n## Key Findings\n\n")
        
        # Find best model
        best_model = max(results, key=lambda x: x['accuracy'])
        f.write(f"1. **Model Performance**: Logistic Regression achieved accuracy {best_model['accuracy']:.4f}\n")
        
        f.write("2. **Training Efficiency**: Logistic Regression trained very quickly\n")
        f.write("3. **Inference Speed**: Provides real-time inference capabilities\n")
        f.write("4. **Interpretability**: Coefficients provide clear feature importance\n")
        
        f.write("\n## Recommendations\n\n")
        f.write("1. **For baseline**: Logistic Regression provides a good baseline model\n")
        f.write("2. **For interpretability**: Coefficients show which features influence each class\n")
        f.write("3. **For further improvement**: Consider regularization tuning and feature selection\n")
    
    print(f"\nSaved summary report to {summary_file}")
    return summary_file

def main():
    """Main function to run Logistic Regression evaluation"""
    print("="*60)
    print("Logistic Regression Model Evaluation (Multi-class)")
    print("Stock Market Sentiment Analysis")
    print("="*60)
    
    # Paths
    data_path = Path("data/processed/full_cleaned_dataset.csv")
    output_dir = Path("results/evaluations/logistic_regression")
    
    # Load data
    df, sentiment_map = load_and_prepare_data(data_path)
    
    # Extract features
    X, y, vectorizer = extract_features(df, max_features=3000)
    
    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nData split:")
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    
    # Train and evaluate Logistic Regression
    all_results = []
    
    lr_results = train_logistic_regression(X_train, X_test, y_train, y_test, vectorizer, sentiment_map)
    all_results.append(lr_results)
    
    # Save results
    summary_file = save_results(all_results, output_dir)
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    
    # Print final results
    print(f"\nLogistic Regression Results:")
    print(f"  Accuracy: {lr_results['accuracy']:.4f}")
    print(f"  Total Time: {lr_results['total_time']:.2f}s")
    
    return all_results

if __name__ == "__main__":
    main()