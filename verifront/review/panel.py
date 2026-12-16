"""Paired scientific candidates, review conditions and recovery accounting (Methods: paired candidates; success
retention, terminal recovery and diagnostic gap closure).

Each task supplies a frontier and a Mini candidate. Review branches start from the candidate and its observed
intermediate result and are continued by the frontier under one of three conditions:
  ordinary   - asked for a final revision, no candidate-specific findings
  placebo    - administrative information, no scientific diagnosis
  diagnostic - findings derived from public inputs and the candidate's executed choices
A task module supplies: generate_prompt, parse_plan, execute(plan) -> artifact, score(artifact) -> (status, detail),
findings(candidate, artifact) -> list[str], placebo_note, and its request cap.
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass
from typing import Protocol

STATUS = ('correct', 'science_error', 'no_artifact')

ORDINARY = ("Here is a candidate analysis plan and the result it produced when executed. Review it and return your "
            "final revised plan as one JSON object in a ```json block.")
PLACEBO = ORDINARY + "\n\nAdministrative note: {note}"
DIAGNOSTIC = ORDINARY + "\n\nFindings from checking this candidate against the task's public inputs and requirements:\n{findings}"


class ReviewTask(Protocol):
    name: str
    output_cap: int
    placebo_note: str
    def task_prompt(self) -> str: ...
    def execute(self, plan: dict) -> dict: ...
    def score(self, artifact: dict) -> str: ...
    def findings(self, plan: dict, artifact: dict) -> list[str]: ...


def parse_json_plan(text: str) -> dict | None:
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def generate_candidate(task: ReviewTask, pool, model: str, ctx: dict) -> dict:
    r = pool(model, [dict(role='user', content=task.task_prompt())], max_tokens=task.output_cap, **ctx)
    plan = parse_json_plan(r.text)
    art = task.execute(plan) if plan is not None else None
    status = task.score(art) if art is not None else 'no_artifact'
    return dict(generator=model, plan=plan, artifact=art, initial_status=status)


def review(task: ReviewTask, cand: dict, condition: str, pool, ctx: dict) -> dict:
    shown = json.dumps(dict(plan=cand['plan'], result=cand['artifact']), ensure_ascii=False, default=str)[:12000]
    if condition == 'ordinary':
        instr = ORDINARY
    elif condition == 'placebo':
        instr = PLACEBO.format(note=task.placebo_note)
    elif condition == 'diagnostic':
        f = task.findings(cand['plan'], cand['artifact']) if cand['plan'] is not None else ['No parseable plan was delivered.']
        instr = DIAGNOSTIC.format(findings='\n'.join(f'- {x}' for x in f) or '- No findings.')
    else:
        raise ValueError(condition)
    msgs = [dict(role='user', content=task.task_prompt()), dict(role='user', content=instr + '\n\nCandidate:\n' + shown)]
    r = pool('F', msgs, max_tokens=task.output_cap, **ctx)
    plan = parse_json_plan(r.text)
    art = task.execute(plan) if plan is not None else None
    final = task.score(art) if art is not None else 'no_artifact'
    return dict(condition=condition, revised_plan=plan, terminal_status=final, Y=int(final == 'correct'),
                initial_status=cand['initial_status'])
