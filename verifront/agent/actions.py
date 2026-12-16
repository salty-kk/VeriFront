"""Parsing of model responses into executable actions (Methods: executable actions).

A code action carries one standalone Python program in a ```python fenced block; a final action is a response
containing the token FINAL (and no code block). Anything else is a format error, which is fed back to the model
as an ordinary execution observation.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


@dataclass
class Action:
    kind: str          # 'code' | 'final' | 'format_error'
    code: str = ''
    text: str = ''


def parse(response: str) -> Action:
    blocks = CODE_RE.findall(response)
    if len(blocks) == 1:
        return Action('code', blocks[0].strip() + '\n', response)
    if not blocks and re.search(r'\bFINAL\b', response):
        return Action('final', '', response)
    reason = 'more than one code block' if blocks else 'no code block and no FINAL marker'
    return Action('format_error', '', f'Format error: {reason}. Reply with exactly one ```python block, or FINAL when done.')
