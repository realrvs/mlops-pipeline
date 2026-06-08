import numpy as np
from sklearn.model_selection import train_test_split
import yaml
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config():
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def split_data():
    config = load_config()
    split_config = config['split']
    
    logger.info("Loading preprocessed data...")
    features = np.load('data/processed/features.npy')
    target = np.load('data/processed/target.npy')
    
    logger.info(f"Features shape: {features.shape}")
    logger.info(f"Target shape: {target.shape}")
    
    # First split: train+val and test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        features, target,
        test_size=0.2,
        random_state=split_config['random_state'],
        stratify=target
    )
    
    # Second split: train and validation
    val_size = split_config['validation_size'] / 0.8  # Adjust for 20% test size
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_size,
        random_state=split_config['random_state'],
        stratify=y_train_val
    )
    
    # Create directories
    os.makedirs('data/splits', exist_ok=True)
    
    # Save splits
    np.save('data/splits/X_train.npy', X_train)
    np.save('data/splits/X_test.npy', X_test)
    np.save('data/splits/X_val.npy', X_val)
    np.save('data/splits/y_train.npy', y_train)
    np.save('data/splits/y_test.npy', y_test)
    np.save('data/splits/y_val.npy', y_val)
    
    logger.info(f"Training set: {X_train.shape}")
    logger.info(f"Validation set: {X_val.shape}")
    logger.info(f"Test set: {X_test.shape}")
    
    # Save split info
    split_info = {
        'train_size': len(X_train),
        'validation_size': len(X_val),
        'test_size': len(X_test),
        'train_ratio': len(X_train) / len(features),
        'val_ratio': len(X_val) / len(features),
        'test_ratio': len(X_test) / len(features)
    }
    
    with open('metrics/split_info.json', 'w') as f:
        import json
        json.dump(split_info, f, indent=2)
    
    return X_train, X_test, X_val, y_train, y_test, y_val

if __name__ == '__main__':
    split_data()