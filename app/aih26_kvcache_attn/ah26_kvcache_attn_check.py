#!/usr/bin/env python3
"""A-grade checker for ah26_kvcache: stub=>FAIL; else exact C vs dsw_di1 (no trim)."""
# 修订 2026-11-30，Codex：性能段输出本实现的 int32 主精度。
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CASE = "ah26_kvcache_attn"
V_REL = "app/aihot_fp32/ah26_kvcache_attn/ah26_kvcache_attn.v"
EXPECT = [2, 4]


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
    print(f"C expect={EXPECT} (hard-attn O=V[argmax])")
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
        report_dsw_performance(
            f"{log0.name} / expect",
            log0,
            input_num=len(EXPECT),
            base=base,
            max_beats=len(EXPECT),
            dtype="int32",
        )
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
