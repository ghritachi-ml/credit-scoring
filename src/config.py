import os
from dotenv import load_dotenv

load_dotenv()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "./models/mlruns")
MODEL_PATH = os.getenv("MODEL_PATH", "./models/model.pkl")
METADATA_PATH = os.getenv("METADATA_PATH", "./models/metadata.json")
DEFAULT_THRESHOLD = float(os.getenv("THRESHOLD", 0.35))
SEED = 42