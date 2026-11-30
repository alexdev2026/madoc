from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
REPOSITORIES_DIR = DATA_DIR / "repositories"
PROCESSED_DIR = DATA_DIR / "processed"


def cleaned_dir(repository_id: str) -> Path:
    """Return the folder that holds a repository's cleaned files."""
    return PROCESSED_DIR / repository_id / "cleaned"
