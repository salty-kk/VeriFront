"""Single-action substitution and continuation (Methods: cohort construction; substitution protocol).

For every selected state and physical arm (frontier resampling, Mini, DeepSeek) and every repeat:
reconstruct the state, let the assigned model generate the action at step j from the shared visible history,
execute it, return all later actions to the frontier, evaluate. Outputs:
  branches.csv     one row per run: outcome, frontier/substitute calls and tokens (resource analysis)
  arm_counts.csv   one row per physical arm in the schema of raw_sources/core_count_reanalysis_2026_11_06/arm_counts.csv
"""
from __future__ import annotations
import csv, json
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from ..agent.loop import Trajectory, run_agent
from ..agent.state import reconstruct, prefix_compatible, state_key, profile_hash
from ..config import RunConfig, MODELS, ARM_ID


@dataclass
class StateSpec:
    task: int
    parent_path: Path
    stage_no: int        # ordinal of the selected step within the parent (s1, s2, ...)
    j: int               # step number of the intervention
    label: str           # 'critical_success' | 'neutral' (annotation of the parent step)
    step_type: str
    repository: str


def select_states(annotated: pd.DataFrame) -> pd.DataFrame:
    """Keep steps labelled consequential, plus the earliest eligible neutral step within each task x parent-outcome
    group. `annotated` needs columns task, parent, parent_outcome, step_no, label, eligible."""
    a = annotated[annotated.eligible]
    keep = a[a.label != 'neutral']
    neu = a[a.label == 'neutral'].sort_values('step_no').groupby(['task', 'parent_outcome']).head(1)
    return pd.concat([keep, neu]).sort_values(['task', 'parent', 'step_no'])


def run_branch(spec: StateSpec, arm: str, rep: int, inputs: dict, evaluate, pool, cfg: RunConfig, workdir: Path) -> dict:
    parent = Trajectory.load(spec.parent_path)
    stamp = parent.run_id
    key = state_key(str(spec.task), spec.stage_no, stamp)
    ws = workdir / key.replace('@', '_') / f'{arm}_{rep}'
    st = reconstruct(parent, spec.j, ws, inputs, cfg, key, MODELS['F'].model_id)
    row = dict(key=key, task=spec.task, arm=ARM_ID[arm], armc=arm, rep=rep, step_no=spec.j,
               profile=profile_hash(st.profile), prefix_ok=prefix_compatible(parent, st))
    if not row['prefix_ok']:
        return dict(row, success=None, excluded='incompatible prefix execution status')
    traj = st.trajectory
    traj.run_id = f'{key}|{arm}|{rep}'
    sched = lambda step: arm if step == spec.j else 'F'
    run_agent(traj, ws, pool, sched, cfg, start=spec.j, ctx=dict(scope='substitution', workflow_id=traj.run_id, arm=arm))
    traj.save(ws / 'trajectory.json')
    succ, log = evaluate(ws)
    post = traj.steps[spec.j - 1:]
    row.update(success=int(succ), eval_log=log[:500], excluded='',
               frontier_calls=sum(s.model == 'F' for s in post), substitute_calls=sum(s.model != 'F' for s in post),
               frontier_prompt_tokens=sum(s.prompt_tokens for s in post if s.model == 'F'),
               frontier_completion_tokens=sum(s.completion_tokens for s in post if s.model == 'F'),
               substitute_prompt_tokens=sum(s.prompt_tokens for s in post if s.model != 'F'),
               substitute_completion_tokens=sum(s.completion_tokens for s in post if s.model != 'F'))
    return row


def arm_table(branches: pd.DataFrame, states: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    """Aggregate runs to physical arms and attach annotations (F1-F6, step_type) in the arm_counts.csv schema."""
    b = branches[branches.excluded.fillna('') == '']
    g = b.groupby(['key', 'task', 'arm']).success.agg(n='size', k='sum').reset_index()
    g = g.merge(states[['key', 'parent_stamp', 'step_no', 'repository']], on='key').merge(
        annotations[['key', 'step_type', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6']], on='key')
    g['role'] = (g.arm == ARM_ID['F']).map({True: 'control', False: 'replace'})
    cols = ['key', 'task', 'parent_stamp', 'step_no', 'step_type', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'arm', 'n', 'k',
            'role', 'repository']
    return g[cols].sort_values(['task', 'key', 'arm']).reset_index(drop=True)
