import sys
from pathlib import Path

# Ensure the project root is on sys.path so `python3 train.py` works from any folder
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.create_mixed_dataset import build_mixed_dataset


def main():
    df, X_train, X_test, y_train, y_test = build_mixed_dataset(num_tickers=20)
    print(f"Loaded {len(df)} rows | Train: {len(X_train)} | Test: {len(X_test)}")


if __name__ == "__main__":
    main()
