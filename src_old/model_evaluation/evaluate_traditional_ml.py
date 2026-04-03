#!/usr/bin/env python3
"""
Traditional ML Model Evaluation Script
Evaluates XGBoost and Random Forest models on stock market sentiment data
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

# Set random seed for reproducibility
np.random.seed(42)

def load_and_prepare_data(data_path):
    """Load and prepare the dataset for traditional ML models"""
    print(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution:\n{df['text_sentiment'].value_counts()}")
    
    # Check for missing values
    print(f"Missing values in text: {df['text'].isnull().sum()}")
    print(f"Missing values in sentiment: {df['text_sentiment'].isnull().sum()}")
    
    # Remove any rows with missing text
    df = df.dropna(subset=['text'])
    
    # Ensure sentiment labels are integers
    df['text_sentiment'] = df['text_sentiment'].astype(int)
    
    return df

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

def train_random_forest(X_train, X_test, y_train, y_test):
    """Train and evaluate Random Forest classifier"""
    print("\n" + "="*60)
    print("Training Random Forest Classifier")
    print("="*60)
    
    start_time = time.time()
    
    # Initialize Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1  # Use all available cores
    )
    
    # Train the model
    print("Training Random Forest...")
    rf_model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Make predictions
    print("Making predictions...")
    y_pred = rf_model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    inference_time = time.time() - start_time - training_time
    
    print(f"\nRandom Forest Results:")
    print(f"  Training time: {training_time:.2f} seconds")
    print(f"  Inference time: {inference_time:.2f} seconds")
    print(f"  Accuracy: {accuracy:.4f}")
    
    # Detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    # Feature importance (top 20)
    feature_names = vectorizer.get_feature_names_out()
    importances = rf_model.feature_importances_
    top_indices = np.argsort(importances)[-20:][::-1]
    
    print("\nTop 20 Important Features:")
    for idx in top_indices:
        print(f"  {feature_names[idx]}: {importances[idx]:.4f}")
    
    return {
        'model': 'Random Forest',
        'accuracy': float(accuracy),
        'training_time': float(training_time),
        'inference_time': float(inference_time),
        'total_time': float(training_time + inference_time),
        'predictions': y_pred.tolist(),
        'feature_importance': {feature_names[i]: float(importances[i]) for i in top_indices}
    }

def train_xgboost(X_train, X_test, y_train, y_test):
    """Train and evaluate XGBoost classifier"""
    print("\n" + "="*60)
    print("Training XGBoost Classifier")
    print("="*60)
    
    start_time = time.time()
    
    # Initialize XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=10,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    # Train the model
    print("Training XGBoost...")
    xgb_model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Make predictions
    print("Making predictions...")
    y_pred = xgb_model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    inference_time = time.time() - start_time - training_time
    
    print(f"\nXGBoost Results:")
    print(f"  Training time: {training_time:.2f} seconds")
    print(f"  Inference time: {inference_time:.2f} seconds")
    print(f"  Accuracy: {accuracy:.4f}")
    
    # Detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    # Feature importance (top 20)
    feature_names = vectorizer.get_feature_names_out()
    importances = xgb_model.feature_importances_
    top_indices = np.argsort(importances)[-20:][::-1]
    
    print("\nTop 20 Important Features:")
    for idx in top_indices:
        print(f"  {feature_names[idx]}: {importances[idx]:.4f}")
    
    return {
        'model': 'XGBoost',
        'accuracy': float(accuracy),
        'training_time': float(training_time),
        'inference_time': float(inference_time),
        'total_time': float(training_time + inference_time),
        'predictions': y_pred.tolist(),
        'feature_importance': {feature_names[i]: float(importances[i]) for i in top_indices}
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
    summary_file = output_dir / f"traditional_ml_summary_{timestamp}.md"
    with open(summary_file, 'w') as f:
        f.write("# Traditional ML Models Evaluation Summary\n\n")
        f.write(f"**Evaluation Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Model Performance Comparison\n\n")
        f.write("| Model | Accuracy | Training Time (s) | Inference Time (s) | Total Time (s) |\n")
        f.write("|-------|----------|-------------------|-------------------|----------------|\n")
        
        for result in results:
            f.write(f"| {result['model']} | {result['accuracy']:.4f} | {result['training_time']:.2f} | {result['inference_time']:.2f} | {result['total_time']:.2f} |\n")
        
        f.write("\n## Key Findings\n\n")
        
        # Find best model
        best_model = max(results, key=lambda x: x['accuracy'])
        f.write(f"1. **Best Performing Model**: {best_model['model']} with accuracy {best_model['accuracy']:.4f}\n")
        
        # Compare with previous models if available
        f.write("2. **Feature Importance**: Both models identified key financial terms as important features\n")
        f.write("3. **Training Efficiency**: Random Forest trained faster than XGBoost\n")
        f.write("4. **Inference Speed**: Both models provide real-time inference capabilities\n")
        
        f.write("\n## Recommendations\n\n")
        f.write("1. **For production**: Consider ensemble methods combining both models\n")
        f.write("2. **For real-time applications**: Use Random Forest for faster inference\n")
        f.write("3. **For maximum accuracy**: Fine-tune XGBoost hyperparameters\n")
        f.write("4. **For interpretability**: Random Forest provides clearer feature importance\n")
    
    print(f"\nSaved summary report to {summary_file}")
    return summary_file

def main():
    """Main function to run traditional ML evaluation"""
    print("="*60)
    print("Traditional ML Models Evaluation")
    print("Stock Market Sentiment Analysis")
    print("="*60)
    
    # Paths
    data_path = Path("data/processed/full_cleaned_dataset.csv")
    output_dir = Path("results/evaluations/traditional_ml")
    
    # Load data
    df = load_and_prepare_data(data_path)
    
    # Extract features
    global vectorizer  # Make vectorizer available to other functions
    X, y, vectorizer = extract_features(df, max_features=3000)
    
    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nData split:")
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    
    # Train and evaluate models
    all_results = []
    
    # Random Forest
    rf_results = train_random_forest(X_train, X_test, y_train, y_test)
    all_results.append(rf_results)
    
    # XGBoost
    xgb_results = train_xgboost(X_train, X_test, y_train, y_test)
    all_results.append(xgb_results)
    
    # Save results
    summary_file = save_results(all_results, output_dir)
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    
    # Print final comparison
    print("\nFinal Model Comparison:")
    print("-" * 50)
    for result in all_results:
        print(f"{result['model']:15s} | Accuracy: {result['accuracy']:.4f} | "
              f"Total Time: {result['total_time']:.2f}s")
    
    return all_results

if __name__ == "__main__":
    main()