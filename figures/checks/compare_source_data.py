"""Compare regenerated Source Data (outputs/source_data/) with the submitted copies (plotting/).

Rows are matched in order; numeric columns are compared with a relative tolerance and text columns exactly.
Exit status is non-zero if any regenerated file differs.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import SRC, OUT_SRC

NUM = ['x', 'value', 'lower', 'upper', 'n']
TXT = ['figure', 'panel', 'label', 'series', 'unit', 'status', 'note']


def compare(name, rtol=1e-9, atol=1e-9):
    a = pd.read_csv(SRC / name, encoding='utf-8-sig')
    b = pd.read_csv(OUT_SRC / name, encoding='utf-8-sig')
    if a.shape != b.shape:
        return f'shape {a.shape} vs {b.shape}'
    bad = []
    for c in TXT:
        m = a[c].fillna('').astype(str).values != b[c].fillna('').astype(str).values
        if m.any():
            bad.append(f'{c}: {m.sum()} rows')
    for c in NUM:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        m = ~np.isclose(x, y, rtol=rtol, atol=atol, equal_nan=True)
        if m.any():
            bad.append(f'{c}: {m.sum()} rows (max abs diff {np.nanmax(np.abs(x[m] - y[m])):.3g})')
    return '; '.join(bad) or 'identical'


if __name__ == '__main__':
    files = sorted(p.name for p in OUT_SRC.glob('*.csv'))
    if not files:
        sys.exit('No regenerated Source Data found; run the figure scripts first.')
    fail = False
    for f in files:
        r = compare(f)
        fail |= r != 'identical'
        print(f'{f:12s} {r}')
    sys.exit(1 if fail else 0)
