from pathlib import Path
from src.evaluation.metrics import LABELS
ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "ProsusAI/finbert"
DIRECTORY = ROOT / "models/model_d"
MAX_LENGTH = 512
