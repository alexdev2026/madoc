from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
REPOSITORIES_DIR = DATA_DIR / "repositories"
PROCESSED_DIR = DATA_DIR / "processed"
DATABASE_PATH = DATA_DIR / "madoc.db"
NLTK_DATA_DIR = DATA_DIR / "nltk_data"
