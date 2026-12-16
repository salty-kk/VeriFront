"""Source applicability for the MASS geyser data (Methods: source applicability).

MASS 7.3-30 changed the documented meaning of `waiting`. The applicable correction requires (i) the data object of the
installed version to match the fingerprint of the version whose documentation states the change and (ii) an explicit
publisher statement that the definition changed. Its output is a one-row pairing offset: each eruption duration is
paired with the following waiting measurement (298 pairs) instead of the same row (299 pairs).
Export the objects from R with: write.csv(MASS::geyser, 'geyser_7.3-xx.csv', row.names=FALSE)
"""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd


def data_fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df[['waiting', 'duration']], index=False).values.tobytes()).hexdigest()


def correction_offset(installed: pd.DataFrame, documented: pd.DataFrame, help_text: str) -> int | None:
    stated = 'waiting' in help_text.lower() and any(w in help_text.lower() for w in ('changed', 'corrected', 'following', 'next'))
    if data_fingerprint(installed) == data_fingerprint(documented) and stated:
        return 1
    return None


def fit(duration: np.ndarray, waiting: np.ndarray) -> dict:
    X = np.c_[np.ones(len(duration)), duration]
    b = np.linalg.lstsq(X, waiting, rcond=None)[0]
    r = waiting - X @ b
    return dict(n=len(duration), slope=float(b[1]), rmse=float(np.sqrt(np.mean(r ** 2))),
                r=float(np.corrcoef(duration, waiting)[0, 1]))


def evaluate(df: pd.DataFrame, offset: int) -> dict:
    d, w = df.duration.to_numpy(float), df.waiting.to_numpy(float)
    return fit(d[:-offset], w[offset:]) if offset else fit(d, w)


def faithful(df: pd.DataFrame) -> dict:
    return fit(df.eruptions.to_numpy(float), df.waiting.to_numpy(float))
