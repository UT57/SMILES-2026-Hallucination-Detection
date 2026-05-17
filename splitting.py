from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def split_data(
    y: np.ndarray,
    df: pd.DataFrame | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
    idx = np.arange(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    splits = []
    for idx_trainval, idx_test in skf.split(idx, y):
        idx_train, idx_val = train_test_split(
            idx_trainval,
            test_size=val_size,
            random_state=random_state,
            stratify=y[idx_trainval],
        )
        splits.append((idx_train, idx_val, idx_test))
    return splits
