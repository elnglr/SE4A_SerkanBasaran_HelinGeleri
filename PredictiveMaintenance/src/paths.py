"""
Project paths for working space for each individual user.
"""

import os

# src/paths.py -> src -> project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(ROOT, "data", "ai4i2020.csv")
MODEL_DIR = os.path.join(ROOT, "models")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
LOGS_DIR = os.path.join(ROOT, "logs")
