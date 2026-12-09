#!/usr/bin/env python3
"""Compare the routed K1, K2 and K7 streams against the independent C reference."""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

CASE = "l1_all"
CASE_DIR = Path("app/l1/0_all")
K1_WORDS = 16
K2_WORDS = 16
K2_OFFSET = 16
K7_WORDS = 32


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "run" / "scripts").is_dir():
            return parent
    return Path.cwd()


def run_c_reference(base: Path) -> tuple[list[int], list[int]]:
    input_dir = base / "run" / "in"
    image_words = []
    for bank, count in ((0, K2_OFFSET + K2_WORDS), (2, K1_WORDS)):
        path = input_dir / f"udm_mb{bank}_init.hex"
        words = path.read_text(encoding="utf-8").split()
        if len(words) != 1024:
            raise ValueError(f"{path.name}: expected 1024 input words, got {len(words)}")
        image_words.extend(words[:count])

    with tempfile.TemporaryDirectory(prefix="l1-all-reference-") as tmp:
        exe = Path(tmp) / "reference"
        source = Path(__file__).resolve().parent / f"{CASE}.c"
        subprocess.run(
            ["gcc", "-DL1_REFERENCE_ONLY", "-std=c11", "-O2", "-Wall", "-Wextra",
             "-Werror", str(source), "-o", str(exe)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        result = subprocess.run(
            [str(exe)], input="\n".join(image_words) + "\n",
            capture_output=True, text=True, check=True, timeout=60,
        )

    words = [int(word, 16) for word in result.stdout.split()]
    stream0_count = K1_WORDS + K2_WORDS + K7_WORDS
    if len(words) != stream0_count + K1_WORDS:
        raise ValueError(f"C reference returned {len(words)} words")
    return words[:stream0_count], words[stream0_count:]


def main() -> int:
    ap = argparse.ArgumentParser(description=f"A-grade check {CASE}")
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--log0", default="run/out/dsw_do28.log")
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    base = Path(args.root).resolve() if args.root else repo_root()
    sys.path.insert(0, str(base / "run" / "scripts"))
    from checker_lib import compare_exact, fail_stub, is_stub_asm, report_dsw_performance

    from release_bitmatch import stream_upus

    vpath = base / CASE_DIR / f"{CASE}.v"
    if is_stub_asm(vpath):
        return fail_stub(CASE, vpath)
    print(f"{CASE} A-grade bitmatch check")
    print("Coverage: K1 (both channels), K2, K7")

    # The cascade switches which DI feeds DO28. DI1 is also used for K2/K7
    # traffic that does not belong to the result stream.
    out = base / "run" / "out"
    log0 = base / args.log0
    log1 = out / "dsw_di9.log"
    try:
        expect0, expect1 = run_c_reference(base)
        data = [
            compare_exact("K1 ch0 / K2 / K7", expect0, log0),
            compare_exact("K1 ch1", expect1, log1),
        ]
        addresses = [
            compare_exact("K1 ch0 / K2 read addresses",
                          list(range(0x04000400, 0x04000400 + K2_OFFSET + K2_WORDS)),
                          out / "dsw_do26.log"),
            compare_exact("K1 ch0 write addresses",
                          list(range(0x04000800, 0x04000800 + K1_WORDS)),
                          out / "dsw_do27.log"),
            compare_exact("K1 ch1 write addresses",
                          list(range(0x04002000, 0x04002000 + K1_WORDS)),
                          out / "dsw_di10.log"),
        ]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {getattr(exc, 'stderr', None) or exc}")
        print("RESULT        : FAIL")
        return 1

    passed = all(result["pass"] for result in data + addresses)
    print("=== SUMMARY ===")
    print(f"bit_match     : {sum(result['match'] for result in data)}")
    print(f"bit_mismatch  : {sum(result['mismatch'] for result in data)}")
    print(f"extra_beats   : {sum(result['extra'] for result in data)}")
    print(f"missing_beats : {sum(result['missing'] for result in data)}")
    print(f"address_checks: {sum(result['pass'] for result in addresses)}/{len(addresses)}")
    print(f"RESULT        : {'PASS' if passed else 'FAIL'}")
    if passed and not args.no_perf:
        for label, log, count, port in (("K1 ch0 / K2 / K7", log0, len(expect0), "dsw_do28.log"),
                                        ("K1 ch1", log1, len(expect1), "dsw_di9.log")):
            report_dsw_performance(label, log, input_num=count, base=base, used_upus=stream_upus(CASE, port))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
