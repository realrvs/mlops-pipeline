#!/usr/bin/env python3
import json
import time
import smtplib
from email.mime.text import MIMEText
from datetime import datetime
import subprocess
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PipelineMonitor:
    def __init__(self, config_path='config/config.yaml'):
        self.config_path = config_path
        self.metrics_history = []
        
    def load_metrics(self):
        """Load current metrics"""
        try:
            with open('metrics/test_metrics.json', 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning("Metrics file not found")
            return None
    
    def check_performance(self, metrics, threshold=0.7):
        """Check if metrics meet threshold"""
        if metrics and metrics.get('accuracy', 0) < threshold:
            logger.warning(f"Accuracy {metrics['accuracy']:.3f} below threshold {threshold}")
            return False
        return True
    
    def track_history(self, metrics):
        """Track metrics history"""
        self.metrics_history.append({
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics
        })
        
        # Keep last 100 entries
        if len(self.metrics_history) > 100:
            self.metrics_history = self.metrics_history[-100:]
        
        # Save history
        with open('metrics/history.json', 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
    