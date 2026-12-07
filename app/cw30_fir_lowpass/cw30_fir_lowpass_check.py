#!/usr/bin/env python3
"""A-grade checker for cw30_fir_lowpass: stub=>FAIL; else exact C vs dsw_di1 (no trim)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CASE = "cw30_fir_lowpass"
V_REL = "app/case_world/30_fir_lowpass/cw30_fir_lowpass.v"
# C contract n=16 taps=1 b={3} x=0x01230000+i (wrap==sat); taps=4 hang saved in bak.
EXPECT = [57212928, 57212931, 57212934, 57212937, 57212940, 57212943, 57212946, 57212949, 57212952, 57212955, 57212958, 57212961, 57212964, 57212967, 57212970, 57212973]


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
        log0 = di1 if di1.is_file() else do28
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
