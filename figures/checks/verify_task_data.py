"""Verify the 12 held-out task files against Supplementary Data 1 (SHA-256, rows and columns)."""
import csv, hashlib, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import SD

d = pd.read_csv(SD / 'SD1_task_definitions.csv', encoding='utf-8-sig')
fail = False
for _, r in d.iterrows():
    f = SD / r['输入文件']
    raw = f.read_bytes()
    rows = list(csv.reader(raw.decode('utf-8-sig').splitlines()))
    ok_sha = hashlib.sha256(raw).hexdigest() == r.SHA256
    ok_shape = len(rows) - 1 == r['样本行数'] and len(rows[0]) == r['变量列数']
    fail |= not (ok_sha and ok_shape)
    print(f"{r.task_id} {f.name:22s} sha256={'ok' if ok_sha else 'MISMATCH'} shape={'ok' if ok_shape else 'MISMATCH'}")
sys.exit(1 if fail else 0)
