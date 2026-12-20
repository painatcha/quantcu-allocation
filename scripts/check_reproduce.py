"""Check that a fresh `python run_all.py` reproduces the committed results.

Usage (after running run_all.py):  python scripts/check_reproduce.py [git-ref]
Compares every results/*.csv and *.json with the version committed at git-ref
(default HEAD). Numbers must match to 1e-5 relative or 1e-8 absolute (CSV files
store 6 significant digits; BLAS and scipy differ in the last digits between
machines); text must match exactly. In self_vs_library.csv the differences are
numerical noise, so the check there is that they stay below 1e-6.
Ignored: run timestamps and the run log (they change on every run).
"""
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
SKIP_FILES = {"test_run_log.json", "summary.md"}
SKIP_KEYS = {"decided_at_utc", "run_at_utc", "computed_at_utc"}
SKIP_COLS = {"run_at_utc", "logged_at_utc"}


def committed(rel):
    return subprocess.run(["git", "show", f"{REF}:{rel}"], cwd=ROOT, capture_output=True, text=True).stdout


def same_json(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        keys = (set(a) | set(b)) - SKIP_KEYS
        return all(same_json(a.get(k), b.get(k), f"{path}.{k}") for k in keys)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_json(x, y, path) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        ok = np.isclose(a, b, rtol=1e-5, atol=1e-8)
    else:
        ok = a == b
    if not ok:
        print(f"  differs at {path}: {a!r} vs {b!r}")
    return bool(ok)


def same_csv(new_text, old_text):
    a, b = pd.read_csv(StringIO(new_text)), pd.read_csv(StringIO(old_text))
    a = a.drop(columns=[c for c in a.columns if c in SKIP_COLS])
    b = b.drop(columns=[c for c in b.columns if c in SKIP_COLS])
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        print(f"  shape/columns differ: {a.shape} vs {b.shape}")
        return False
    for c in a.columns:
        if c == "max_abs_diff":
            if not (a[c] < 1e-6).all():
                print(f"  self-written vs library difference too large: {a[c].tolist()}")
                return False
        elif pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.allclose(a[c], b[c], rtol=1e-5, atol=1e-8, equal_nan=True):
                d = (a[c] - b[c]).abs()
                print(f"  column {c} differs: max abs diff {d.max():.3g} at row {int(d.idxmax())}")
                return False
        elif not a[c].astype(str).equals(b[c].astype(str)):
            print(f"  column {c} differs")
            return False
    return True


bad = []
for f in sorted((ROOT / "results").glob("*")):
    if f.name in SKIP_FILES or f.suffix not in {".csv", ".json"}:
        continue
    old = committed(f"results/{f.name}")
    if not old:
        print(f"NEW (not committed): {f.name}")
        bad.append(f.name)
        continue
    new = f.read_text()
    ok = same_json(json.loads(new), json.loads(old)) if f.suffix == ".json" else same_csv(new, old)
    print(("ok      " if ok else "DIFFERS ") + f.name)
    if not ok:
        bad.append(f.name)
sys.exit(1 if bad else 0)
