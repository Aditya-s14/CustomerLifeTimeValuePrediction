"""
Configuration settings for the CLV Prediction project.
"""
from pathlib import Path

# Project Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = PROJECT_ROOT / "models"

# Data Settings
RAW_DATA_FILE = "customer_segmentation.csv"
TARGET_COUNTRY = "United Kingdom"

# Date Ranges for CLV Analysis
CLV_FEATURE_START = "2011-03-01"
CLV_FEATURE_END = "2011-06-01"
CLV_TARGET_START = "2011-06-01"
CLV_TARGET_END = "2011-12-01"

# Clustering Settings
RECENCY_CLUSTERS = 4
FREQUENCY_CLUSTERS = 4
REVENUE_CLUSTERS = 4
LTV_CLUSTERS = 3
KMEANS_MAX_ITER = 1000

# Segmentation Thresholds
LOW_VALUE_THRESHOLD = 2
HIGH_VALUE_THRESHOLD = 4

# Model Settings
TEST_SIZE = 0.05
RANDOM_STATE = 56
XGB_MAX_DEPTH = 5
XGB_LEARNING_RATE = 0.1

# Outlier Removal
REVENUE_QUANTILE_THRESHOLD = 0.99

