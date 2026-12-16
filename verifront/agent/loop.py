"""The scientific agent: alternate between generating an action and observing its execution.

A Trajectory stores every step (generator, response, code, observation, status, token usage), which is what state
reconstruction and substitution need. `schedule` maps step index -> model key, so a single-action substitution is
the schedule {j: substitute} with the frontier everywhere else.
"""
from __future__ import annotations
import json, shutil
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable
from .actions import parse
from .sandbox import run_program
from ..config import RunConfig

SYSTEM = ("You are a scientific data-analysis agent working in a task directory. At each turn reply with exactly one "
          "standalone Python program in a ```python block; it runs in a fresh process in the task directory, so files "
          "persist between turns but variables do not. You will see its printed output. When the task is complete "
          "and all required files are written, reply with FINAL and no code.")


@dataclass
class Step:
    j: int
    model: str
    response: str
    kind: str
    code: str
    observation: str
    status: str
    prompt_tokens: int
    completion_tokens: int


@dataclass
class Trajectory:
    task_id: str
    run_id: str
    system: str
    user: str
    steps: list[Step] = field(default_factory=list)
    finished: bool = False
    meta: dict = field(default_factory=dict)

    def messages(self, upto: int | None = None) -> list[dict]:
        """Message layer: system, initial user message, earlier actions and their observations."""
        m = [dict(role='system', content=self.system), dict(role='user', content=self.user)]
        for s in self.steps[:upto]:
            m.append(dict(role='assistant', content=s.response))
            if s.kind != 'final':
                m.append(dict(role='user', content=s.observation))
        return m

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding='utf-8')

    @classmethod
    def load(cls, path: Path) -> 'Trajectory':
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        d['steps'] = [Step(**s) for s in d['steps']]
        return cls(**d)


def run_agent(traj: Trajectory, workspace: Path, pool, schedule: Callable[[int], str], cfg: RunConfig,
              start: int = 1, ctx: dict | None = None) -> Trajectory:
    """Continue `traj` from step `start` (1-based) until FINAL or the action cap."""
    ctx = ctx or {}
    for j in range(start, cfg.max_actions + 1):
        key = schedule(j)
        r = pool(key, traj.messages(), max_tokens=cfg.max_output_tokens, **ctx)
        a = parse(r.text)
        if a.kind == 'final':
            traj.steps.append(Step(j, key, r.text, 'final', '', '', 'final', r.prompt_tokens, r.completion_tokens))
            traj.finished = True
            break
        if a.kind == 'format_error':
            obs, status = a.text, 'format_error'
        else:
            o = run_program(a.code, workspace, j, cfg.python, cfg.exec_timeout_s)
            obs, status = o.render(cfg.observation_chars), o.status
        traj.steps.append(Step(j, key, r.text, a.kind, a.code, obs, status, r.prompt_tokens, r.completion_tokens))
    return traj


def prepare_workspace(workspace: Path, inputs: dict[str, Path]):
    """Fresh task directory with the task's input files copied in (name -> source path)."""
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    for name, src in inputs.items():
        dst = workspace / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if Path(src).is_dir() else shutil.copy2)(src, dst)
