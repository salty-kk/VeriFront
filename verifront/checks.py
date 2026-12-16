"""Executable checks and deterministic correction (Methods: executable checks).

A check is a named predicate on a candidate plan, optionally paired with a correction dictionary. decide() returns
'accept', 'repair' or 'escalate' following the Methods exactly:
  * escalate if the candidate is missing or no check applies;
  * accept if every predicate holds;
  * otherwise merge the corrections of all failed predicates; escalate if one is missing or two assignments
    conflict; apply the merged corrections, re-run every check, and return repair only if all now pass.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Check:
    name: str
    predicate: Callable[[dict], bool]
    correction: Optional[dict] = None
    applies: Callable[[dict], bool] = lambda plan: True


@dataclass
class Decision:
    action: str                      # accept | repair | escalate
    plan: Optional[dict]
    failed: list = field(default_factory=list)
    reason: str = ''


def decide(plan: Optional[dict], checks: list[Check]) -> Decision:
    if plan is None:
        return Decision('escalate', None, reason='missing candidate')
    active = [c for c in checks if c.applies(plan)]
    if not active:
        return Decision('escalate', plan, reason='no applicable checks')
    failed = [c for c in active if not c.predicate(plan)]
    if not failed:
        return Decision('accept', plan)
    merged = {}
    for c in failed:
        if c.correction is None:
            return Decision('escalate', plan, [c.name for c in failed], f'no correction for {c.name}')
        for k, v in c.correction.items():
            if k in merged and merged[k] != v:
                return Decision('escalate', plan, [c.name for c in failed], f'conflicting assignments for {k}')
            merged[k] = v
    revised = {**plan, **merged}
    still = [c.name for c in active if not c.predicate(revised)]
    if still:
        return Decision('escalate', revised, still, 'revised plan still fails checks')
    return Decision('repair', revised, [c.name for c in failed])
