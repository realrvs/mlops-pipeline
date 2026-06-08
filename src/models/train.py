import numpy as np
import pickle
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import yaml
import logging
import os
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config():
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_best_params():
    try:
        with open('models/best_params.json', 'r') as f:
            params = json.load(f)
            return params.get('params', {})
    except FileNotFoundError:
        logger.warning("Best params file not found, using default config")
        return {}

def train_model():
    config = load_config()
    train_config = config['train']
    
    logger.info("Loading training data...")
    X_train = np.load('data/splits/X_train.npy')
    y_train = np.load('data/splits/y_train.npy')
    
    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Training labels shape: {y_train.shape}")
    
    # Load best params from tuning
    best_params = load_best_params()
    
    # Merge with config (best params take precedence)
    model_type = train_config['model_type']
    
    logger.info(f"Training {model_type} model with parameters: {best_params if best_params else 'default'}")
    
    # Initialize model with best params
    if model_type == 'random_forest':
        model_params = {
            'n_estimators': best_params.get('n_estimators', train_config.get('n_estimators', 100)),
            'max_depth': best_params.get('max_depth', train_config.get('max_depth', 10)),
            'min_samples_split': best_params.get('min_samples_split', 2),
            'min_samples_leaf': best_params.get('min_samples_leaf', 1),
            'random_state': train_config['random_state']
        }
        model = RandomForestClassifier(**model_params)
        
    elif model_type == 'logistic_regression':
        model_params = {
            'C': best_params.get('C', 1.0),
            'penalty': best_params.get('penalty', 'l2'),
            'solver': best_params.get('solver', 'lbfgs'),
            'random_state': train_config['random_state']
        }
        model = LogisticRegression(**model_params)
        
    elif model_type == 'svm':
        model_params = {
            'C': best_params.get('C', 1.0),
            'gamma': best_params.get('gamma', 'scale'),
            'kernel': best_params.get('kernel', 'rbf'),
            'random_state': train_config['random_state']
        }
        model = SVC(**model_params, probability=True)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train model
    logger.info("Training model...")
    model.fit(X_train, y_train)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Calculate training metrics
    train_accuracy = model.score(X_train, y_train)
    
    # Save model metadata
    model_metadata = {
        'model_type': model_type,
        'model_params': model.get_params(),
        'training_date': datetime.now().isoformat(),
        'n_features': X_train.shape[1],
        'n_samples': X_train.shape[0],
        'n_classes': len(np.unique(y_train)),
        'feature_names': [f'feature_{i}' for i in range(X_train.shape[1])]
    }
    
    with open('models/model_metadata.json', 'w') as f:
        json.dump(model_metadata, f, indent=2)
    
    # Save training metrics
    train_metrics = {
        'train_accuracy': float(train_accuracy),
        'model_type': model_type,
        'n_features': X_train.shape[1],
        'n_samples': X_train.shape[0],
        'training_time': datetime.now().isoformat()
    }
    
    os.makedirs('metrics', exist_ok=True)
    with open('metrics/train_metrics.json', 'w') as f:
        json.dump(train_metrics, f, indent=2)
    
    logger.info(f"Model saved to {model_path}")
    logger.info(f"Training accuracy: {train_accuracy:.4f}")
    logger.info(f"Model parameters: {model.get_params()}")
    
    return model_path

if __name__ == '__main__':
    train_model()