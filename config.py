"""Central settings, read from environment variables (or a .env file in the repo root).

Defaults reproduce the original hardcoded behaviour (e.g. cosine-distance threshold 0.6).
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _path(env_name: str, default: str) -> Path:
    value = Path(os.getenv(env_name, default))
    return value if value.is_absolute() else ROOT / value


# Folder with one sub-folder of face images per user: <dataset>/<user_id>/*.jpg
DATASET_DIR = _path("FACE_DATASET_DIR", "face_dataset")
# Where embedding.py writes <user_id>.npy and face_recognition.py reads them
EMBEDDINGS_DIR = _path("EMBEDDINGS_DIR", "embeddings")
# JSON mapping user_id -> display name, e.g. {"1": "Alice"} (see labels.example.json)
LABELS_FILE = _path("LABELS_FILE", "labels.json")
# A face is recognised if its cosine distance to a stored embedding is below this value
MAX_COSINE_DISTANCE = float(os.getenv("MAX_COSINE_DISTANCE", "0.6"))

# PostgreSQL (user database)
DB_SETTINGS = {
    "dbname": os.getenv("DB_NAME", ""),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", ""),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
}


def load_labels() -> dict:
    """Return the user_id -> name mapping; empty if labels.json doesn't exist."""
    if LABELS_FILE.exists():
        with open(LABELS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}
