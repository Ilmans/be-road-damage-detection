import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
STORAGE_ROOT = Path(os.getenv("STORAGE_DIR", BACKEND_DIR / "storage")).resolve()
ORIGINALS_DIR = STORAGE_ROOT / "originals"
ANALYSES_DIR = STORAGE_ROOT / "analyses"


def ensure_storage_directories() -> None:
    ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSES_DIR.mkdir(parents=True, exist_ok=True)


def storage_path(storage_key: str) -> Path:
    path = (STORAGE_ROOT / storage_key).resolve()
    if not path.is_relative_to(STORAGE_ROOT):
        raise ValueError("Storage key berada di luar direktori penyimpanan.")
    return path


def remove_storage_file(storage_key: str) -> None:
    path = storage_path(storage_key)
    path.unlink(missing_ok=True)
