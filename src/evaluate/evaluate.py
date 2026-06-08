import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)
import yaml
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config():
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def plot_confusion_matrix(y_true, y_pred, save_path='plots/confusion_matrix.png'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")

def plot_roc_curve(y_true, y_pred_proba, save_path='plots/roc_curve.png'):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"ROC curve saved to {save_path}")
    return auc

def plot_feature_importance(model, feature_names, save_path='plots/feature_importance.png'):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:20]  # Top 20 features
        
        plt.figure(figsize=(10, 6))
        plt.title('Feature Importances (Top 20)')
        plt.bar(range(len(indices)), importances[indices])
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        logger.info(f"Feature importance plot saved to {save_path}")

def plot_learning_curve(train_scores, val_scores, save_path='plots/learning_curve.png'):
    plt.figure(figsize=(8, 6))
    plt.plot(train_scores, label='Training Score', marker='o')
    plt.plot(val_scores, label='Validation Score', marker='s')
    plt.xlabel('Training Iterations')
    plt.ylabel('Score')
    plt.title('Learning Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Learning curve saved to {save_path}")

def evaluate_model():
    config = load_config()
    eval_config = config['evaluate']
    
    logger.info("Loading model and test data...")
    
    # Load model
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # Load test data
    X_test = np.load('data/splits/X_test.npy')
    y_test = np.load('data/splits/y_test.npy')
    
    logger.info(f"Test data shape: {X_test.shape}")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='binary')
    recall = recall_score(y_test, y_pred, average='binary')
    f1 = f1_score(y_test, y_pred, average='binary')
    
    # Calculate ROC AUC if probabilities available
    roc_auc = None
    if hasattr(model, 'predict_proba'):
        roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc) if roc_auc is not None else None
    }
    
    # Save metrics
    os.makedirs('metrics', exist_ok=True)
    with open('metrics/test_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Generate classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    with open('metrics/classification_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    # Create plots directory
    os.makedirs('plots', exist_ok=True)
    
    # Generate plots
    plot_confusion_matrix(y_test, y_pred, 'plots/confusion_matrix.png')
    
    if roc_auc is not None:
        plot_roc_curve(y_test, y_pred_proba, 'plots/roc_curve.png')
    
    # Generate feature importance (for tree-based models)
    feature_names = [f'feature_{i}' for i in range(X_test.shape[1])]
    plot_feature_importance(model, feature_names, 'plots/feature_importance.png')
    
    # Log results
    logger.info("=" * 50)
    logger.info("Model Evaluation Results:")
    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall: {recall:.4f}")
    logger.info(f"F1-Score: {f1:.4f}")
    if roc_auc:
        logger.info(f"ROC-AUC: {roc_auc:.4f}")
    logger.info("=" * 50)
    
    return metrics

if __name__ == '__main__':
    evaluate_model()