#!/usr/bin/env python3
"""Bit-exact, cardinality, termination, and II checker for l1_relu."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _release_or_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parent, *here.parents):
        if (p / "run_all.py").is_file() and (p / "run").is_dir():
            return p
    return here.parents[2]

ROOT = _release_or_repo_root()
OUT = ROOT / "run" / "out"


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def read_hex(path: Path) -> list[int]:
    if not path.is_file():
        fail(f"missing file: {path.relative_to(ROOT)}")
    values: list[int] = []
    for lineno, raw in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if any(ch in text.lower() for ch in "xz"):
            fail(f"unknown value at {path.name}:{lineno}: {text}")
        try:
            values.append(int(text, 16))
        except ValueError:
            fail(f"invalid hex at {path.name}:{lineno}: {text}")
    return values


def read_commits(path: Path) -> list[tuple[int, int]]:
    if not path.is_file():
        fail(f"missing file: {path.relative_to(ROOT)}")
    commits: list[tuple[int, int]] = []
    raw_text = path.read_bytes().replace(b"\x00", b"").decode("ascii", errors="ignore")
    for lineno, raw in enumerate(raw_text.splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) != 4:
            continue
        cyc_s, vld, data_s, rdy = fields
        if not cyc_s.isdigit():
            continue
        if vld == "1" and rdy == "1":
            if any(ch in data_s.lower() for ch in "xz"):
                fail(f"unknown committed data at {path.name}:{lineno}: {data_s}")
            try:
                commits.append((int(cyc_s), int(data_s, 16)))
            except ValueError:
                continue
    return commits


def require_count(label: str, values: list[object], expected: int) -> None:
    if len(values) != expected:
        fail(f"{label} cardinality is {len(values)}, expected {expected}")


def require_ii2(label: str, commits: list[tuple[int, int]], expected: int) -> None:
    gaps = [b[0] - a[0] for a, b in zip(commits, commits[1:])]
    if gaps != [2] * (expected - 1):
        fail(f"{label} II sequence is {gaps}, expected all 2")


def read_uctl_start_cycle(path: Path) -> int:
    """Return the cycle of the first UCTL instruction after reset."""
    for lineno, raw in enumerate(
        path.read_text(encoding="ascii", errors="replace").splitlines(), 1
    ):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) < 2:
            fail(f"bad UCTL row at {path.name}:{lineno}: {text}")
        try:
            return int(fields[0])
        except ValueError:
            fail(f"invalid UCTL cycle at {path.name}:{lineno}: {text}")
    fail(f"no UCTL instruction found in {path.name}")


def main() -> int:

        # --- A-grade stub gate (auto) ---
    import sys as _sys
    from pathlib import Path as _Path
    _base = None
    for _p in [_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents]:
        if (_p / "run" / "scripts" / "checker_lib.py").is_file():
            _base = _p
            break
    if _base is None:
        _base = _Path.cwd()
    _sys.path.insert(0, str(_base / "run" / "scripts"))
    from checker_lib import fail_stub, is_stub_asm
    _v = _base / "app/case_world/03_relu/cw03_l1_relu.v"
    if (not _v.is_file()) or is_stub_asm(_v):
        raise SystemExit(fail_stub("cw03_l1_relu", _v))
    # --- end stub gate ---
    reference = read_hex(OUT / "ref_out.hex")
    n = len(reference)
    if n < 1:
        fail("reference is empty")
    mra = read_commits(OUT / "dsw_do26.log")
    mwa = read_commits(OUT / "dsw_do27.log")
    mwd = read_commits(OUT / "dsw_do28.log")

    for label, values in (
        ("reference", reference),
        ("MRA", mra),
        ("MWA", mwa),
        ("MWD", mwd),
    ):
        require_count(label, values, n)

    expected_mra = [0x04000410 + i for i in range(n)]
    expected_mwa = [i + 1 for i in range(n)]
    if [data for _, data in mra] != expected_mra:
        fail("MRA address sequence mismatch")
    if [data for _, data in mwa] != expected_mwa:
        fail("MWA address sequence mismatch")
    actual = [data for _, data in mwd]
    if actual != reference:
        for index, (got, want) in enumerate(zip(actual, reference)):
            if got != want:
                fail(f"result[{index}] got 0x{got:08x}, expected 0x{want:08x}")
        fail("result sequence mismatch")

    mwa_cycles = [cyc for cyc, _ in mwa]
    mwd_cycles = [cyc for cyc, _ in mwd]
    if mwa_cycles != mwd_cycles:
        fail(f"MWA/MWD commit cycles differ: {mwa_cycles} vs {mwd_cycles}")

    require_ii2("MRA", mra, n)
    require_ii2("MWA", mwa, n)
    require_ii2("MWD", mwd, n)

    uctl_log = OUT / "uctl_inst.log"
    if not uctl_log.is_file() or not uctl_log.read_text(
        encoding="ascii", errors="replace"
    ).strip():
        fail("missing UCTL execution trace")
    uctl_start = read_uctl_start_cycle(uctl_log)
    case_log_name = os.environ.get("PUT_CASE_LOG", "")
    if not case_log_name:
        fail("PUT_CASE_LOG is not set")
    case_log = Path(case_log_name)
    log_text = case_log.read_text(encoding="utf-8", errors="replace")
    finished = ("$finish called" in log_text) or ("Verilog $finish" in log_text)
    if ">> Simulation End" not in log_text or not finished:
        fail("simulation did not terminate through the expected end path")
    if "Reached max sim time" in log_text:
        fail("simulation reached MAX_SIM_TIME")

    first_request = mra[0][0]
    first_result = mwd[0][0]
    last_result = mwd[-1][0]
    result_cycles = [cyc for cyc, _ in mwd]
    result_gaps = [
        result_cycles[i + 1] - result_cycles[i]
        for i in range(len(result_cycles) - 1)
    ]
    net_throughput = (
        sum(result_gaps) / len(result_gaps) if result_gaps else None
    )
    e2e_end = last_result + 2
    e2e_delay = e2e_end - uctl_start
    e2e_throughput = e2e_delay / n
    print("RESULT: PASS")
    print(f"configured len  : {n}")
    print(f"bit_match       : {n}")
    print(f"bit_mismatch    : 0")
    print(f"bit-exact       : {n}/{n}")
    print(f"cardinality     : MRA={len(mra)} MWA={len(mwa)} MWD={len(mwd)}")
    print("termination     : autonomous UCTL simulation end")
    print("=== PERFORMANCE ===")
    print(f"input num      : {n}")
    if net_throughput is None:
        print("net throughput : N/A (need >=2 committed results)")
    else:
        print(f"net throughput : {net_throughput:.4g} cyc/result")
    print(f"e2e start      : cyc={uctl_start} (uctl first inst after reset)")
    print(f"e2e end        : cyc={e2e_end} (last result cyc={last_result} + 2 udm)")
    print(f"e2e delay      : {e2e_delay} cycles")
    print(
        f"e2e throughput : {e2e_throughput:.4g} cyc/input "
        "(e2e_delay / input_num)"
    )
    print("steady-state II : 2 cyc/result")
    print(f"pipeline fill   : {first_result - first_request} cycles")
    print(f"result window   : cycles {first_result}..{last_result}")
    print(f"request-to-last : {last_result - first_request + 1} cycles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
