from pathlib import Path
from src.evaluation.metrics import LABELS
ROOT = Path(__file__).resolve().parents[2]
MODEL = "google-bert/bert-base-uncased"
SEED = 42
LABEL_TO_ID = {label:i for i,label in enumerate(LABELS)}
