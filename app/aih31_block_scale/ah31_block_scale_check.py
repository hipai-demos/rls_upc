#!/usr/bin/env python3
"""ah31_block_scale: FLO(6)=2 then x<<28, exact dsw_di1."""

from __future__ import annotations

import sys
from pathlib import Path

EXPECT = [2, 0x10000000, 0x60000000, 0x30000000, 0x20000000]


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "run" / "out").is_dir():
            return parent
    return here.parents[3]


def load_vld(path: Path) -> list[int]:
    beats: list[int] = []
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        if parts[1] in ("0", "1") and parts[2] not in ("0", "1"):
            vld, data_tok = parts[1], parts[2]
        else:
            data_tok, vld = parts[1], parts[2]
        if vld != "1" or "x" in data_tok.lower():
            continue
        beats.append(int(data_tok, 16) & 0xFFFFFFFF)
    return beats


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="ah31_block_scale check")
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    base = Path(args.root).resolve() if args.root else repo_root()
    sys.path.insert(0, str(base / "run" / "scripts"))
    from checker_lib import fail_stub, is_stub_asm, report_dsw_performance

    vpath = base / "app/aihot/ah31_block_scale/ah31_block_scale.v"
    if (not vpath.is_file()) or is_stub_asm(vpath):
        raise SystemExit(fail_stub("ah31_block_scale", vpath))

    log0 = base / "run" / "out" / "dsw_di1.log"
    got = load_vld(log0)
    print("ah31_block_scale")
    print("expect", [hex(x) for x in EXPECT])
    print("got   ", [hex(x) for x in got])
    ok = got == EXPECT
    print("RESULT:", "PASS" if ok else "FAIL")
    if not args.no_perf:
        report_dsw_performance(
            "dsw_di1 / expect",
            log0,
            input_num=len(EXPECT),
            base=base,
            max_beats=len(EXPECT),
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
