"""Meta-research review task: original vs replication effects by discipline, each original study weighted equally
(Methods: research aggregation; equation for equal-study aggregation).

Input table columns (configurable): study id, discipline, original effect, replication effect. Plan fields:
table, group, study_key, weight_unit ('study' | 'row'), effect_scale, statistic ('mean').
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ...checks import Check

CANON = 'paired_effects'
ALIASES = {'paired_effects', 'pairs', 'effects', 'study_pairs'}   # unambiguous aliases normalized by the interface


class MetaResearch:
    name = 'meta_research'
    output_cap = 448
    placebo_note = 'The executor runs plans in the order received; output files are written as CSV with UTF-8 encoding.'

    def __init__(self, data: pd.DataFrame, cols=dict(study='study', discipline='discipline',
                                                    orig='original_effect', rep='replication_effect'), tol=1e-9):
        self.d, self.c, self.tol = data, cols, tol

    def task_prompt(self):
        c = self.c
        return ("Compare original and replication effects by discipline. Each original study must contribute equally. "
                f"Table '{CANON}' has columns {list(self.d.columns)}. Return a JSON plan with fields table, group, "
                "study_key, weight_unit (study or row), effect_scale, statistic.")

    def normalize(self, plan):
        if plan.get('table') in ALIASES:
            plan = {**plan, 'table': CANON}
        return plan

    def execute(self, plan):
        plan = self.normalize(plan)
        if plan.get('table') != CANON:
            return None
        g, s = plan.get('group', self.c['discipline']), plan.get('study_key', self.c['study'])
        d = self.d.assign(diff=self.d[self.c['rep']] - self.d[self.c['orig']])
        if plan.get('weight_unit') == 'study':
            per_study = d.groupby([g, s])['diff'].mean().reset_index()
            out = per_study.groupby(g)['diff'].mean()
        else:
            out = d.groupby(g)['diff'].mean()
        return out.to_dict()

    def reference(self):
        """Independent accumulation of the raw paired effects: sum within study, divide, then average studies."""
        ref = {}
        for disc, dd in self.d.groupby(self.c['discipline']):
            means = []
            for _, ss in dd.groupby(self.c['study']):
                diffs = (ss[self.c['rep']] - ss[self.c['orig']]).to_numpy()
                means.append(diffs.sum() / len(diffs))
            ref[disc] = sum(means) / len(means)
        return ref

    def score(self, art):
        if not art:
            return 'no_artifact'
        ref = self.reference()
        ok = set(art) == set(ref) and all(abs(art[k] - ref[k]) <= self.tol for k in ref)
        return 'correct' if ok else 'science_error'

    def checks(self):
        return [Check('equal_study_weighting', lambda p: p.get('weight_unit') == 'study', {'weight_unit': 'study'}),
                Check('canonical_table', lambda p: self.normalize(p).get('table') == CANON, {'table': CANON})]

    def findings(self, plan, art):
        f = []
        if plan.get('weight_unit') != 'study':
            n = self.d.groupby(self.c['study']).size()
            f.append(f"Rows per original study range from {n.min()} to {n.max()}; averaging rows gives studies with more "
                     "rows more weight, but the task requires each original study to contribute equally.")
        if self.normalize(plan).get('table') != CANON:
            f.append(f"Table '{plan.get('table')}' does not exist; the study table is '{CANON}'.")
        return f
