# config.py
# project 'NLP Disaster Tweets' 
# updated 12.07.2026

import sys
import os
from dotenv import load_dotenv
load_dotenv()
#print(sys.path)

# Detect cloud or local environment
IS_LOCAL = os.path.exists(r'Q:\scripts\projects\nlp-disaster-tweets')
# Ensure project root is in path
PROJECT_PATH = r'Q:\scripts\projects\nlp-disaster-tweets' if IS_LOCAL else os.path.dirname(os.path.abspath(__file__))
if PROJECT_PATH not in sys.path:
    sys.path.insert(0, PROJECT_PATH)


# Paths
SRC_PATH     = os.path.join(PROJECT_PATH, 'src')
DATA_PATH    = os.path.join(PROJECT_PATH, 'data')
UTILS_PATH   = os.path.join(PROJECT_PATH, 'utils')
OUTPUTS_PATH = os.path.join(PROJECT_PATH, 'outputs')
EXPORTS_PATH = os.path.join(PROJECT_PATH, 'exports')

# Dataset
TRAIN_FILE     = os.path.join(DATA_PATH, 'train.csv')

# Columns
TEXT_COLUMN    = 'text'
KEYWORD_COLUMN = 'keyword'
TARGET_COLUMN  = 'target'

# MLflow
os.environ['GIT_PYTHON_REFRESH'] = 'quiet'
MLFLOW_URI    = os.getenv('MLFLOW_URI', 'http://localhost:5000')
EXPERIMENT    = "nlp-disaster-tweets"
MODELS_PATH   = os.getenv('MODELS_PATH',   os.path.join(PROJECT_PATH, 'models'))

# Reproducibility
RANDOM_SEED  = 53