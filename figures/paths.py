"""Central path configuration for the VeriFront reproduction package.

Input data are kept in the manuscript project layout: Source Data in plotting/,
Supplementary Data in raw_sources/Additional/, task datasets in its task/
subdirectory, and archived raw records in raw_sources/. Generated outputs are
written separately under outputs/ (override with VERIFRONT_OUT).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LATEX = ROOT / 'LaTeX源文件'
RAW = ROOT / 'raw_sources'
SD = RAW / 'Additional'                 # Supplementary Data 1-6
TASK_DATA = SD / 'task'                 # 12 held-out task datasets
SRC = ROOT / 'plotting'                 # submitted Source Data CSVs
ARM_COUNTS = RAW / 'core_count_reanalysis_2026_11_06' / 'arm_counts.csv'

OUT = Path(os.environ.get('VERIFRONT_OUT', ROOT / 'outputs'))
OUT_FIG = OUT / 'figures'
OUT_SRC = OUT / 'source_data'
OUT_TAB = OUT / 'intermediate'

for _p in (OUT_FIG, OUT_SRC, OUT_TAB):
    _p.mkdir(parents=True, exist_ok=True)
