from pathlib import Path
import pandas as pd

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)

# The UCI file is an .xls with header row in the second line

def load_uci_credit(path: str | Path | None = None) -> pd.DataFrame:
    if path and Path(path).exists():
        return pd.read_csv(path)
    # load from URL (fallback); you may pre-download to data/raw
    df = pd.read_excel(UCI_URL, header=1)
    # standardize target column name
    df = df.rename(columns={"default payment next month": "target"})
    return df


def train_val_test_split(df: pd.DataFrame, seed: int = 42):
    from sklearn.model_selection import train_test_split

    y = df["target"].astype(int)
    X = df.drop(columns=["target"])  # keep all features for baseline

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)