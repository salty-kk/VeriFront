"""Execution of code actions: a fresh Python process per action inside a persistent task workspace."""
from __future__ import annotations
import subprocess, time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Observation:
    status: str        # 'ok' | 'error' | 'timeout'
    stdout: str
    stderr: str
    returncode: int | None
    seconds: float

    def render(self, max_chars: int) -> str:
        body = (self.stdout + ('\n[stderr]\n' + self.stderr if self.stderr.strip() else '')).strip()
        if len(body) > max_chars:
            body = body[:max_chars // 2] + '\n...[truncated]...\n' + body[-max_chars // 2:]
        return f'[execution status: {self.status}]\n{body}'


def run_program(code: str, workspace: Path, step: int, python: str = 'python3', timeout_s: int = 300) -> Observation:
    workspace.mkdir(parents=True, exist_ok=True)
    script = workspace / '.actions' / f'step_{step:02d}.py'
    script.parent.mkdir(exist_ok=True)
    script.write_text(code, encoding='utf-8')
    t0 = time.time()
    try:
        p = subprocess.run([python, str(script)], cwd=workspace, capture_output=True, text=True, timeout=timeout_s)
        return Observation('ok' if p.returncode == 0 else 'error', p.stdout, p.stderr, p.returncode, time.time() - t0)
    except subprocess.TimeoutExpired as e:
        return Observation('timeout', (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or ''),
                           f'Timed out after {timeout_s} s', None, time.time() - t0)
