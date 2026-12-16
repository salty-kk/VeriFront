"""Retrospective predictor scores F1-F6 (Methods: operational definitions).

export_sheet writes, for each selected parent step, the task instruction, the complete executed program and the
first 1,200 characters of its observation, with empty 0/1/2 columns for two independent annotators.
merge combines two annotators: equal scores are kept, adjacent scores (difference 1) are averaged to a half-level,
and larger disagreements are returned for adjudication.
"""
from __future__ import annotations
import pandas as pd
from ..agent.loop import Trajectory

FEATURES = {
    'F1': 'objective correctness criterion: 0 judgement-dependent, 1 partly checkable intermediate, 2 directly testable',
    'F2': 'artifact stage: 0 exploration, 1 checkable intermediate artifact, 2 benchmark delivery under pred_results/',
    'F3': 'feedback availability: 0 none, 1 generic execution signal, 2 task-specific feedback',
    'F4': 'localization: 0 binary/absent, 1 module-level, 2 specific line or value',
    'F5': 'dependence on earlier state: 0 self-contained, 1 explicit earlier artifacts, 2 accumulated/implicit',
    'F6': 'structural recoverability: 0 hard to detect/propagates, 1 fixed by re-execution, 2 locally detectable and repairable',
}
STEP_TYPES = ['data_inspection', 'data_prep', 'compute_run', 'fix_rerun', 'method_design']


def export_sheet(items: list[tuple[str, Trajectory, int]], annotator: str) -> pd.DataFrame:
    rows = []
    for key, traj, j in items:
        s = traj.steps[j - 1]
        rows.append(dict(key=key, annotator=annotator, task_instruction=traj.user, program=s.code,
                         observation=s.observation[:1200], step_type='', **{f: '' for f in FEATURES}))
    return pd.DataFrame(rows)


def merge(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = a.merge(b, on='key', suffixes=('_a', '_b'))
    out, conflicts = m[['key']].copy(), []
    for f in FEATURES:
        x, y = m[f + '_a'].astype(float), m[f + '_b'].astype(float)
        d = (x - y).abs()
        out[f] = (x + y) / 2
        for k in m.key[d > 1]:
            conflicts.append(dict(key=k, feature=f))
    out['step_type'] = m.step_type_a.where(m.step_type_a == m.step_type_b, 'ADJUDICATE')
    return out, pd.DataFrame(conflicts)
