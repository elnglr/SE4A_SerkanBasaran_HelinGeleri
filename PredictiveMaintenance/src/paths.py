"""
Project paths for working space for each individual user.
"""

import os

# src/paths.py -> src -> project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(ROOT, "data", "ai4i2020.csv") # Data Source
MODEL_DIR = os.path.join(ROOT, "models")               # Saved Trained Models
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json") # Metrics Result
LOGS_DIR = os.path.join(ROOT, "logs")                  # Alert and History logs

ALERT_LOG = os.path.join(LOGS_DIR, "alerts.csv")      # AlertManager
HISTORY_LOG = os.path.join(LOGS_DIR, "history.csv")   # HistoryLog
