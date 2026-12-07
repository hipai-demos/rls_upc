#!/usr/bin/env python3
"""A-grade checker for cw02_l1_times_table: stub=>FAIL; else exact C vs dsw_di1 (no trim)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CASE = "cw02_l1_times_table"
V_REL = "app/case_world/02_times_table/cw02_l1_times_table.v"
# C times_table(n=4): i=1..5, j=1..i -> 10 products (v default TEST_N=5)
EXPECT = [1, 2, 4, 3, 6, 9, 4, 8, 12, 16, 5, 10, 15, 20, 25, 6]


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
    from checker_lib import compare_exact, fail_no_expect, fail_stub, is_stub_asm

    vpath = base / V_REL
    print("=================================== ")
    print(f"{CASE} A-grade bitmatch check")
    print(f"root: {base}")
    print(f"v: {vpath}")
    if is_stub_asm(vpath):
        return fail_stub(CASE, vpath)
    if EXPECT is None:
        return fail_no_expect(CASE)
    print(f"C expect={EXPECT}")
    print()
    di1 = base / "run/out/dsw_di1.log"
    do28 = base / "run/out/dsw_do28.log"
    log0 = base / args.log0
    if args.log0 == "run/out/dsw_di1.log":
        if di1.is_file() and di1.stat().st_size > 0:
            log0 = di1
        elif do28.is_file() and do28.stat().st_size > 0:
            log0 = do28
        else:
            print("ERROR: missing dsw_di1.log / dsw_do28.log after sim")
            print("RESULT        : FAIL")
            print("=================================== ")
            return 1
    r = compare_exact(f"C vs {log0.name} ({CASE})", EXPECT, log0)
    print("=== SUMMARY ===")
    print(f"bit_match     : {r['match']}")
    print(f"bit_mismatch  : {r['mismatch']}")
    print(f"extra_beats   : {r['extra']}")
    print(f"missing_beats : {r['missing']}")
    print(f"RESULT        : {'PASS' if r['pass'] else 'FAIL'}")
    print("=================================== ")
    if not getattr(args, "no_perf", False):
        from checker_lib import report_dsw_performance
        _in_n = len(EXPECT) if EXPECT is not None else 0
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
