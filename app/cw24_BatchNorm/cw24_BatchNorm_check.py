#!/usr/bin/env python3
"""A-grade cw24_BatchNorm: C fused BN y=x*scale+bias vs dsw_di1 (exact, no trim)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CASE = "cw24_BatchNorm"
V_REL = "app/case_world/24_BatchNorm/cw24_BatchNorm.v"
IN_LEN = 16
# Match BatchNorm.c / .v defaults: mean=10 var=4 gamma=6 beta=5 eps=0
SCALE = 3
BIAS = -25


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "run" / "out").is_dir() and (p / "run" / "scripts").is_dir():
            return p
    return Path.cwd()


def c_expect() -> list[int]:
    # INIT_DATA_LINEAR: x[i] = 0x01230000 + i  (udm_file<<28 omitted for mb0 file0)
    xs = [(0x01230000 + i) & 0xFFFFFFFF for i in range(IN_LEN)]
    return [((x * SCALE) + BIAS) & 0xFFFFFFFF for x in xs]


def main() -> int:
    ap = argparse.ArgumentParser(description="A-grade check cw24_BatchNorm")
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--log0", default="run/out/dsw_di1.log")
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    base = Path(args.root).resolve() if args.root else repo_root()
    sys.path.insert(0, str(base / "run" / "scripts"))
    from checker_lib import compare_exact, fail_stub, is_stub_asm

    vpath = base / V_REL
    print("=================================== ")
    print(f"{CASE} A-grade bitmatch check")
    print(f"root: {base}")
    print(f"v: {vpath}")
    if is_stub_asm(vpath):
        return fail_stub(CASE, vpath)
    expect = c_expect()
    print(f"C formula: y = x * {SCALE} + ({BIAS}); x[i]=0x01230000+i")
    print(f"C expect[0:4]={expect[:4]} ...")
    print()
    di1 = base / "run/out/dsw_di1.log"
    do28 = base / "run/out/dsw_do28.log"
    log0 = di1 if di1.is_file() else do28
    r = compare_exact(f"C vs {log0.name} ({CASE})", expect, log0)
    print("=== SUMMARY ===")
    print(f"bit_match     : {r['match']}")
    print(f"bit_mismatch  : {r['mismatch']}")
    print(f"extra_beats   : {r['extra']}")
    print(f"missing_beats : {r['missing']}")
    print(f"RESULT        : {'PASS' if r['pass'] else 'FAIL'}")
    print("=================================== ")
    if not getattr(args, "no_perf", False):
        from checker_lib import report_dsw_performance
        report_dsw_performance(
            f"{log0.name} / expect",
            log0,
            input_num=IN_LEN,
            base=base,
            max_beats=IN_LEN,
        )
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
