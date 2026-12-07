#!/usr/bin/env python3
"""A-grade checker: 16 CNT-loop iterations vs dsw_di1, else dsw_do28."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CASE = "cw23_SearchTopK"
V_REL = "app/case_world/23_SearchTopK/cw23_SearchTopK.v"
EXPECT = [17105668, 34144260, 524552, 50791430, 327940, 67698689, 393734, 17433354, 132098, 34078727, 590082, 67436804, 67174400, 786699, 33882885, 17235974]


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "run" / "out").is_dir() and (p / "run" / "scripts").is_dir():
            return p
    return Path.cwd()


def main() -> int:
    ap = argparse.ArgumentParser(description="A-grade check " + CASE)
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    base = Path(args.root).resolve() if args.root else repo_root()
    sys.path.insert(0, str(base / "run" / "scripts"))
    from checker_lib import compare_exact, fail_stub, is_stub_asm

    vpath = base / V_REL
    print("=================================== ")
    print(CASE + " A-grade bitmatch check")
    print("v: " + str(vpath))
    if is_stub_asm(vpath):
        return fail_stub(CASE, vpath)
    print("C expect=" + str(EXPECT))
    di1 = base / "run/out/dsw_di1.log"
    do28 = base / "run/out/dsw_do28.log"
    log0 = di1 if di1.is_file() and di1.stat().st_size > 64 else do28
    r = compare_exact("C vs " + log0.name + " (" + CASE + ")", EXPECT, log0)
    print("RESULT        : " + ("PASS" if r["pass"] else "FAIL"))
    if not args.no_perf:
        from checker_lib import report_dsw_performance
        report_dsw_performance(
            log0.name + " / expect", log0, input_num=len(EXPECT), base=base, max_beats=len(EXPECT),
        )
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
