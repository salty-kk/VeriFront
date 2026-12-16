"""Reconstruction of the pre-action state h = (x, H_<j, W_j, b_j) (Methods: reconstruction of the intervention state).

Message layer: system instruction, initial user message, earlier assistant actions and recorded observations
(including error, timeout and format-error observations). Workspace layer: the saved prefix programs re-executed
in their original order in a fresh task directory with the task's interpreter and input data.
"""
from __future__ import annotations
import copy, hashlib, json
from dataclasses import dataclass
from pathlib import Path
from .loop import Trajectory, prepare_workspace
from .sandbox import run_program
from ..config import RunConfig


@dataclass
class State:
    key: str                  # e.g. t18s1@<parent_stamp>
    trajectory: Trajectory    # prefix trajectory (steps < j)
    j: int                    # step about to be generated
    remaining: int            # b_j = cap - (j - 1)
    profile: dict
    replay_status: list[str]


def state_key(task: str, stage_no: int, parent_stamp: str) -> str:
    return f't{task}s{stage_no}@{parent_stamp}'


def profile_hash(profile: dict) -> str:
    return hashlib.sha1(json.dumps(profile, sort_keys=True).encode()).hexdigest()[:12]


def reconstruct(parent: Trajectory, j: int, workspace: Path, inputs: dict, cfg: RunConfig, key: str,
                frontier_id: str) -> State:
    prefix = copy.deepcopy(parent)
    prefix.steps = prefix.steps[:j - 1]
    prefix.finished = False
    prepare_workspace(workspace, inputs)
    statuses = []
    for s in prefix.steps:
        if s.kind == 'code':
            statuses.append(run_program(s.code, workspace, s.j, cfg.python, cfg.exec_timeout_s).status)
        else:
            statuses.append(s.kind)
    return State(key, prefix, j, cfg.max_actions - (j - 1), cfg.profile(frontier_id), statuses)


def prefix_compatible(parent: Trajectory, state: State) -> bool:
    """Exclusion rule: the replayed prefix must reproduce each recorded execution status."""
    rec = [s.status if s.kind == 'code' else s.kind for s in parent.steps[:state.j - 1]]
    return rec == state.replay_status
