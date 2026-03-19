#!/usr/bin/env python3
"""
Random Forest Model Evaluation Script (Multi-class)
Evaluates Random Forest model on stock market sentiment data with 3 classes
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

def train_random_forest(X_train, X_test, y_train, y_test, vectorizer, sentiment_map):
    """Train and evaluate Random Forest classifier"""
    print("\n" + "="*60)
    print("Training Random Forest Classifier (Multi-class)")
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
    target_names = [sentiment_map[i] for i in sorted(sentiment_map.keys())]
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Confusion matrix
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, 
                         index=[f'True {name}' for name in target_names],
                         columns=[f'Pred {name}' for name in target_names])
    print(cm_df)
    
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
        'feature_importance': {feature_names[i]: float(importances[i]) for i in top_indices},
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
    summary_file = output_dir / f"random_forest_summary_{timestamp}.md"
    with open(summary_file, 'w') as f:
        f.write("# Random Forest Model Evaluation Summary (Multi-class)\n\n")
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
        f.write(f"1. **Model Performance**: Random Forest achieved accuracy {best_model['accuracy']:.4f}\n")
        
        # Feature importance insights
        f.write("2. **Feature Importance**: Key financial terms identified as important features\n")
        f.write("3. **Training Efficiency**: Random Forest trained in reasonable time\n")
        f.write("4. **Inference Speed**: Provides real-time inference capabilities\n")
        
        f.write("\n## Recommendations\n\n")
        f.write("1. **For production**: Random Forest is suitable for real-time applications\n")
        f.write("2. **For interpretability**: Feature importance provides insights into model decisions\n")
        f.write("3. **For further improvement**: Consider hyperparameter tuning and feature engineering\n")
        f.write("4. **For class imbalance**: Consider class weighting or sampling techniques\n")
    
    print(f"\nSaved summary report to {summary_file}")
    return summary_file

def main():
    """Main function to run Random Forest evaluation"""
    print("="*60)
    print("Random Forest Model Evaluation (Multi-class)")
    print("Stock Market Sentiment Analysis")
    print("="*60)
    
    # Paths
    data_path = Path("data/processed/full_cleaned_dataset.csv")
    output_dir = Path("results/evaluations/random_forest")
    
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
    
    # Train and evaluate Random Forest
    all_results = []
    
    rf_results = train_random_forest(X_train, X_test, y_train, y_test, vectorizer, sentiment_map)
    all_results.append(rf_results)
    
    # Save results
    summary_file = save_results(all_results, output_dir)
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    
    # Print final results
    print(f"\nRandom Forest Results:")
    print(f"  Accuracy: {rf_results['accuracy']:.4f}")
    print(f"  Total Time: {rf_results['total_time']:.2f}s")
    
    return all_results

if __name__ == "__main__":
    main()