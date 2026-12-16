"""Model clients and the call ledger.

OpenAICompatibleClient talks to any /chat/completions endpoint (OpenAI API; DeepSeek through Vercel AI Gateway).
Every request is written to a Ledger with the token-usage fields reported by the provider, so calls, tokens and
cost are measured rather than estimated (Methods: calls, tokens and the cost of continuation).
ScriptedClient replays fixed responses and exists only for offline tests.
"""
from __future__ import annotations
import csv, json, os, time, urllib.request, urllib.error
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, Sequence
from .config import ModelSpec, MODELS


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model_id: str
    raw_usage: dict = field(default_factory=dict)
    latency_s: float = 0.0


class Ledger:
    """Append-only CSV of model requests. One row per request."""
    FIELDS = ['time', 'scope', 'workflow_id', 'arm', 'phase', 'model_key', 'model_id', 'prompt_tokens',
              'completion_tokens', 'cost_usd', 'latency_s', 'provider_charge']

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.rows: list[dict] = []
        if self.path and not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, 'w', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, self.FIELDS).writeheader()

    def record(self, spec: ModelSpec, resp: LLMResponse, **ctx):
        row = dict(time=time.time(), scope=ctx.get('scope', ''), workflow_id=ctx.get('workflow_id', ''),
                   arm=ctx.get('arm', ''), phase=ctx.get('phase', ''), model_key=spec.key, model_id=resp.model_id,
                   prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                   cost_usd=spec.cost(resp.prompt_tokens, resp.completion_tokens), latency_s=resp.latency_s,
                   provider_charge=json.dumps(resp.raw_usage.get('cost', '')))
        self.rows.append(row)
        if self.path:
            with open(self.path, 'a', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, self.FIELDS).writerow(row)


class OpenAICompatibleClient:
    def __init__(self, spec: ModelSpec, max_retries: int = 5, timeout_s: int = 600):
        self.spec = spec
        self.base_url = os.environ.get(spec.base_url_env, spec.default_base_url).rstrip('/')
        self.api_key = os.environ.get(spec.api_key_env)
        self.max_retries, self.timeout_s = max_retries, timeout_s

    def complete(self, messages: Sequence[dict], max_tokens: int, temperature: float = 0.0) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(f'{self.spec.api_key_env} is not set (needed for {self.spec.model_id})')
        body = json.dumps(dict(model=self.spec.model_id, messages=list(messages), temperature=temperature,
                               max_completion_tokens=max_tokens)).encode()
        req = urllib.request.Request(self.base_url + '/chat/completions', data=body, method='POST',
                                     headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {self.api_key}'})
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    out = json.load(r)
                u = out.get('usage', {})
                return LLMResponse(out['choices'][0]['message'].get('content') or '', int(u.get('prompt_tokens', 0)),
                                   int(u.get('completion_tokens', 0)), out.get('model', self.spec.model_id), u,
                                   time.time() - t0)
            except urllib.error.HTTPError as e:
                if e.code not in (408, 409, 429, 500, 502, 503, 504) or attempt == self.max_retries - 1:
                    raise RuntimeError(f'{self.spec.model_id}: HTTP {e.code}: {e.read()[:500]!r}') from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.max_retries - 1:
                    raise
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError('unreachable')


class ScriptedClient:
    """Offline test double: returns responses from a list or a function of the messages. Never use for results."""

    def __init__(self, spec: ModelSpec, script: Sequence[str] | Callable[[Sequence[dict]], str]):
        self.spec, self.script, self.i = spec, script, 0

    def complete(self, messages, max_tokens, temperature=0.0):
        if callable(self.script):
            text = self.script(messages)
        else:
            text = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        p = sum(len(m['content']) for m in messages) // 4
        return LLMResponse(text, p, len(text) // 4, self.spec.model_id + '(scripted)')


class ModelPool:
    """Routes requests by model key and records each one in the ledger."""

    def __init__(self, clients: dict, ledger: Ledger, max_tokens: int = 8192, temperature: float = 0.0):
        self.clients, self.ledger, self.max_tokens, self.temperature = clients, ledger, max_tokens, temperature

    @classmethod
    def from_env(cls, ledger: Ledger, **kw):
        return cls({k: OpenAICompatibleClient(s) for k, s in MODELS.items()}, ledger, **kw)

    def __call__(self, key: str, messages, max_tokens: int | None = None, **ctx) -> LLMResponse:
        c = self.clients[key]
        r = c.complete(messages, max_tokens or self.max_tokens, self.temperature)
        self.ledger.record(c.spec, r, **ctx)
        return r
