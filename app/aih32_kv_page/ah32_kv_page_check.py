#!/usr/bin/env python3
"""ah32_kv_page: POPC di1 + PRMT di9, N_REP beats for throughput."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
N_REP = 16
EXPECT_DI1 = [4] * N_REP
EXPECT_DI9 = [0x04030201] * N_REP

def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "run" / "out").is_dir():
            return parent
    return here.parents[3]

def main() -> int:
    ap = argparse.ArgumentParser(description="ah32_kv_page check")
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    base = Path(args.root).resolve() if args.root else repo_root()
    sys.path.insert(0, str(base / "run" / "scripts"))
    from checker_lib import compare_exact, fail_stub, is_stub_asm, report_dsw_performance
    vpath = base / "app/aihot/ah32_kv_page/ah32_kv_page.v"
    if (not vpath.is_file()) or is_stub_asm(vpath):
        raise SystemExit(fail_stub("ah32_kv_page", vpath))
    log_di1 = base / "run" / "out" / "dsw_di1.log"
    log_di9 = base / "run" / "out" / "dsw_di9.log"
    print("=================================== ")
    print("ah32_kv_page A-grade bitmatch check")
    print(f"root: {base}")
    print(f"N_REP={N_REP} POPC->di1 PRMT->di9")
    print()
    r1 = compare_exact("C vs dsw_di1 (POPC)", EXPECT_DI1, log_di1)
    r9 = compare_exact("C vs dsw_di9 (PRMT)", EXPECT_DI9, log_di9)
    ok = r1["pass"] and r9["pass"]
    print("=== SUMMARY ===")
    print(f"bit_match     : {r1['match'] + r9['match']}")
    print(f"bit_mismatch  : {r1['mismatch'] + r9['mismatch']}")
    print(f"extra_beats   : {r1['extra'] + r9['extra']}")
    print(f"missing_beats : {r1['missing'] + r9['missing']}")
    print(f"RESULT        : {'PASS' if ok else 'FAIL'}")
    print("=================================== ")
    if not args.no_perf:
        report_dsw_performance(
            "dsw_di1 / POPC", log_di1, input_num=N_REP, base=base, max_beats=N_REP
        )
        report_dsw_performance(
            "dsw_di9 / PRMT", log_di9, input_num=N_REP, base=base, max_beats=N_REP
        )
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
