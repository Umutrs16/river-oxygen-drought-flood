"""Compare a rerun of final_results.py with the committed results.

    python src/compare_results.py --save   # keep a copy of the committed file
    python src/final_results.py
    python src/compare_results.py          # compare the rerun with that copy

The exit code is 1 if any value differs by more than the tolerance (default 1e-9)
or if the two files do not contain the same estimates.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys

from utils import TABLES

CURRENT = TABLES / "final_results.json"
SAVED = TABLES / "final_results.committed.json"


def _walk(a, b, path: str, out: dict) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out["structure"].append(f"{path}/{key}")
            else:
                _walk(a[key], b[key], f"{path}/{key}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["structure"].append(path)
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return
        out["n"] += 1
        diff = abs(float(a) - float(b))
        out["largest"] = max(out["largest"], diff)
        out["diffs"].append((path, a, b, diff))
        if round(float(a), 3) != round(float(b), 3):
            out["rounded"].append(path)
    elif a != b:
        out["structure"].append(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", action="store_true", help="copy the committed final_results.json before a rerun")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()
    if args.save:
        shutil.copy2(CURRENT, SAVED)
        print(f"saved {SAVED}")
        return 0
    if not SAVED.exists():
        print("run `python src/compare_results.py --save` before rerunning final_results.py")
        return 1
    out = {"n": 0, "largest": 0.0, "diffs": [], "rounded": [], "structure": []}
    _walk(json.loads(SAVED.read_text(encoding="utf-8")), json.loads(CURRENT.read_text(encoding="utf-8")), "", out)
    over = [item for item in out["diffs"] if item[3] > args.tolerance]
    print(f"{out['n']} values compared; largest absolute difference {out['largest']:.3g}")
    print(f"values differing by more than {args.tolerance:g}: {len(over)}")
    print(f"values differing after rounding to 3 decimals: {len(out['rounded'])}")
    print(f"entries missing or not numeric in one file: {len(out['structure'])}")
    for path, a, b, diff in over[:20]:
        print(f"  {path}: {a!r} -> {b!r}")
    for path in out["structure"][:20]:
        print(f"  {path}")
    return 1 if over or out["structure"] else 0


if __name__ == "__main__":
    sys.exit(main())
