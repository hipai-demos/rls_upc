#!/usr/bin/env python3
"""ah35_attn bitmatch: run/out/ref_out.hex vs dsw log. Does not read the .v."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CASE = "ah35_attn"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "run" / "out").is_dir() and (p / "run" / "scripts").is_dir():
            return p
    return Path.cwd()


def main() -> int:
    ap = argparse.ArgumentParser(description=f"A-grade check {CASE}")
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--log0", default="run/out/dsw_di1.log")
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    base = Path(args.root).resolve() if args.root else repo_root()
    sys.path.insert(0, str(base / "run" / "scripts"))
    from checker_lib import compare_exact

    ref_path = base / "run/out/ref_out.hex"
    print("=================================== ")
    print(f"{CASE} bitmatch check")
    print(f"root: {base}")
    print(f"ref: {ref_path}")
    if not ref_path.is_file():
        print("RESULT: FAIL (no ref_out.hex)")
        print("=================================== ")
        return 1
    expect = [int(word, 16) for word in ref_path.read_text(encoding="utf-8").split()]
    print(f"ref words={len(expect)}")
    print()
    di1 = base / "run/out/dsw_di1.log"
    do28 = base / "run/out/dsw_do28.log"
    log0 = base / args.log0
    if args.log0 == "run/out/dsw_di1.log":
        log0 = di1 if di1.is_file() else do28
    r = compare_exact(f"ref_out.hex vs {log0.name} ({CASE})", expect, log0)
    print("=== SUMMARY ===")
    print(f"bit_match     : {r['match']}")
    print(f"bit_mismatch  : {r['mismatch']}")
    print(f"extra_beats   : {r['extra']}")
    print(f"missing_beats : {r['missing']}")
    print(f"RESULT        : {'PASS' if r['pass'] else 'FAIL'}")
    print("=================================== ")
    if not getattr(args, "no_perf", False):
        from checker_lib import report_dsw_performance
        _in_n = len(expect)
        report_dsw_performance(
            f"{log0.name} / expect",
            log0,
            input_num=_in_n,
            base=base,
            max_beats=_in_n if _in_n > 0 else None,
        )
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
