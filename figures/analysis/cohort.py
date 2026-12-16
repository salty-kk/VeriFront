"""Arm-level success counts of the 22-state primary cohort.

Uses raw_sources/core_count_reanalysis_2026_11_06/arm_counts.csv when present. Otherwise counts are rebuilt from
plotting/Fig2.csv panel a, which lists, for every state, the frontier success and run count and each substitute's
effect and run count; success counts are recovered as success x runs (integral to <1e-10) and reproduce the run
totals of Supplementary Table S2 (95 frontier, 91 Mini, 91 DeepSeek runs).

The rebuilt table contains task, key, armc, n and k only. It is sufficient for the uncertainty analyses
(unc.py, nulls.py) but not for the annotation-based prediction models (core.py, predboot.py), which need the
step annotations F1-F6, action type, step position and repository that only the archived file contains.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ARM_COUNTS, SRC

ARM_MAP = {'control:gpt-5.5-2026-04-23': 'F', 'deepseek-v3.2': 'DS', 'gpt-5.4-mini-2026-03-17': 'Mini'}


def from_archive():
    A = pd.read_csv(ARM_COUNTS)
    A['armc'] = A.arm.map(ARM_MAP)
    return A


def from_source_data():
    d = pd.read_csv(SRC / 'Fig2.csv', encoding='utf-8-sig')
    a = d[d.panel == 'a']
    rows = []
    for _, f in a[a.series == 'Frontier success'].iterrows():
        key, task = f.label, int(f.label.split('s')[0][1:])
        rows.append(dict(task=task, key=key, armc='F', n=f.n, k=f.value * f.n / 100))
        for series, armc in (('Mini', 'Mini'), ('DeepSeek', 'DS')):
            s = a[(a.series == series) & (a.label == key)].iloc[0]
            rows.append(dict(task=task, key=key, armc=armc, n=s.n, k=(f.value + s.value) * s.n / 100))
    A = pd.DataFrame(rows)
    if np.abs(A.k - A.k.round()).max() > 1e-6:
        raise ValueError('Fig2.csv panel a does not resolve to integral success counts')
    A['k'] = A.k.round().astype(int)
    A['n'] = A.n.astype(int)
    return A


def load(require_annotations=False):
    if ARM_COUNTS.exists():
        return from_archive()
    if require_annotations:
        raise FileNotFoundError(
            f'{ARM_COUNTS} is required: the prediction models need the step annotations F1-F6, action type, '
            'step position and repository of each state. Place the archived arm-level counts there (see README).')
    return from_source_data()


A = load()
