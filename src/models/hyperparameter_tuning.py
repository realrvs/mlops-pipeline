import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import json
import yaml
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config():
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def hyperparameter_tuning():
    config = load_config()
    train_config = config['train']
    
    logger.info("Loading validation data...")
    X_train = np.load('data/splits/X_train.npy')
    y_train = np.load('data/splits/y_train.npy')
    X_val = np.load('data/splits/X_val.npy')
    y_val = np.load('data/splits/y_val.npy')
    
    model_type = train_config['model_type']
    tuning_config = train_config.get('hyperparameter_tuning', {})
    
    if not tuning_config.get('enabled', False):
        logger.info("Hyperparameter tuning disabled")
        # Save default params
        default_params = {
            'model_type': model_type,
            'params': train_config
        }
        os.makedirs('models', exist_ok=True)
        with open('models/best_params.json', 'w') as f:
            json.dump(default_params, f, indent=2)
        return default_params
    
    logger.info(f"Starting hyperparameter tuning for {model_type}")
    
    if model_type == 'random_forest':
        model = RandomForestClassifier(random_state=train_config['random_state'])
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    elif model_type == 'logistic_regression':
        model = LogisticRegression(random_state=train_config['random_state'])
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
    elif model_type == 'svm':
        model = SVC(random_state=train_config['random_state'])
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.0001],
            'kernel': ['rbf', 'linear']
        }
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Use GridSearch or RandomizedSearch
    search_type = tuning_config.get('search_type', 'random')
    n_iter = tuning_config.get('n_iter', 20)
    cv_folds = tuning_config.get('cv_folds', 3)
    
    if search_type == 'grid':
        search = GridSearchCV(
            model, param_grid,
            cv=cv_folds,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
    else:
        search = RandomizedSearchCV(
            model, param_grid,
            n_iter=n_iter,
            cv=cv_folds,
            scoring='accuracy',
            n_jobs=-1,
            random_state=train_config['random_state'],
            verbose=1
        )
    
    logger.info("Fitting search...")
    search.fit(X_train, y_train)
    
    best_params = {
        'model_type': model_type,
        'params': search.best_params_,
        'best_score': float(search.best_score_),
        'validation_score': float(search.score(X_val, y_val))
    }
    
    # Save results
    os.makedirs('models', exist_ok=True)
    os.makedirs('metrics', exist_ok=True)
    
    with open('models/best_params.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    
    # Save tuning metrics
    tuning_metrics = {
        'best_params': search.best_params_,
        'best_cv_score': float(search.best_score_),
        'validation_score': float(search.score(X_val, y_val)),
        'search_type': search_type,
        'n_candidates': len(search.cv_results_['mean_test_score']) if hasattr(search, 'cv_results_') else 0
    }
    
    with open('metrics/tuning_metrics.json', 'w') as f:
        json.dump(tuning_metrics, f, indent=2)
    
    logger.info(f"Best parameters: {search.best_params_}")
    logger.info(f"Best CV score: {search.best_score_:.4f}")
    logger.info(f"Validation score: {tuning_metrics['validation_score']:.4f}")
    
    return best_params

if __name__ == '__main__':
    hyperparameter_tuning()