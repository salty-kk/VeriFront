"""Models, prices and execution configuration (Methods: substitution protocol; prospective experiment)."""
from dataclasses import dataclass, field
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / 'raw_sources'
ADDITIONAL_DATA = RAW_DATA / 'Additional'
TASK_DATA = ADDITIONAL_DATA / 'task'
SOURCE_DATA = ROOT / 'plotting'
ARM_COUNTS = RAW_DATA / 'core_count_reanalysis_2026_11_06' / 'arm_counts.csv'


@dataclass(frozen=True)
class ModelSpec:
    key: str                 # short name used in tables: F, Mini, DS
    model_id: str            # provider model identifier
    provider: str            # pricing provider label (SD5)
    base_url_env: str        # environment variable holding the OpenAI-compatible base URL
    api_key_env: str         # environment variable holding the API key
    default_base_url: str
    input_usd_per_1m: float
    output_usd_per_1m: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_usd_per_1m + completion_tokens * self.output_usd_per_1m) / 1e6


MODELS = {
    'F': ModelSpec('F', 'gpt-5.5-2026-04-23', 'OpenAI API', 'OPENAI_BASE_URL', 'OPENAI_API_KEY',
                   'https://api.openai.com/v1', 5.00, 30.00),
    'Mini': ModelSpec('Mini', 'gpt-5.4-mini-2026-03-17', 'OpenAI API', 'OPENAI_BASE_URL', 'OPENAI_API_KEY',
                      'https://api.openai.com/v1', 0.75, 4.50),
    'DS': ModelSpec('DS', 'deepseek-v3.2', 'Vercel AI Gateway', 'AI_GATEWAY_BASE_URL', 'AI_GATEWAY_API_KEY',
                    'https://ai-gateway.vercel.sh/v1', 0.26, 0.38),
}
ARM_ID = {'F': 'control:gpt-5.5-2026-04-23', 'Mini': 'gpt-5.4-mini-2026-03-17', 'DS': 'deepseek-v3.2'}


@dataclass(frozen=True)
class RunConfig:
    max_actions: int = 12            # generated actions per trajectory
    max_output_tokens: int = 8192    # per request
    temperature: float = 0.0
    exec_timeout_s: int = 300
    observation_chars: int = 4000    # characters of stdout/stderr shown back to the model
    python: str = 'python3'
    benchmark_version: str = 'sab-verified-c26e151'

    def profile(self, frontier_id: str) -> dict:
        """Execution-condition profile that enters the state identity (Methods: cohort construction)."""
        return dict(frontier=frontier_id, benchmark=self.benchmark_version, interpreter=self.python,
                    step_cap=self.max_actions, output_cap=self.max_output_tokens, temperature=self.temperature,
                    timeout=self.exec_timeout_s)


def load_price_list(path: Path | None = None) -> dict:
    path = path or (ADDITIONAL_DATA / 'SD5_price_list.csv')
    with open(path, encoding='utf-8-sig') as f:
        return {r['model']: (float(r['input_usd_per_1m']), float(r['output_usd_per_1m'])) for r in csv.DictReader(f)}
