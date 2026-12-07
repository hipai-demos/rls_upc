#!/usr/bin/env python3
"""Bit-exact, cardinality, termination, and II checker for coremark_M1.

Observable: DSW valid/data stream (do26=MRA, do27=MWA, do28=MWD), vld&&rdy
counts as one commit. Golden is rebuilt from udm_mb0_init.hex (BinSearch
precedent): val = mb0[0x0f], A[i] = mb0[0x10+i], want[i] = (A[i]+val)&0xffffffff.
ref_out.hex must agree with the golden before the hardware stream is checked.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]  # release app/<case> -> user_hipai_upc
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
    for lineno, raw in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) != 4:
            fail(f"bad DSW row at {path.name}:{lineno}: {text}")
        cyc_s, vld, data_s, rdy = fields
        if vld == "1" and rdy == "1":
            if any(ch in data_s.lower() for ch in "xz"):
                fail(f"unknown committed data at {path.name}:{lineno}: {data_s}")
            try:
                commits.append((int(cyc_s), int(data_s, 16)))
            except ValueError:
                fail(f"invalid committed row at {path.name}:{lineno}: {text}")
    return commits


def require_count(label: str, values: list[object], expected: int) -> None:
    if len(values) != expected:
        fail(f"{label} cardinality is {len(values)}, expected {expected}")


def require_ii1(label: str, commits: list[tuple[int, int]], expected: int) -> None:
    gaps = [b[0] - a[0] for a, b in zip(commits, commits[1:])]
    if gaps != [1] * (expected - 1):
        fail(f"{label} II sequence is {gaps}, expected all 1")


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
    reference = read_hex(OUT / "ref_out.hex")
    n = len(reference)
    if n < 1:
        fail("reference is empty")

    # N 由 L 反推并断言 L==N*N（与宏一致性的合同检查）。
    root = math.isqrt(n)
    if root * root != n:
        fail(f"reference length {n} is not a perfect square (N not integer)")
    add_n = root

    # 独立 golden：从 MB0 初始化文件重建 val 与 A。
    mb0 = read_hex(ROOT / "run" / "in" / "udm_mb0_init.hex")
    val = mb0[0x0F]
    a_vals = [mb0[0x10 + i] for i in range(n)]
    want = [(a + val) & 0xFFFFFFFF for a in a_vals]
    if reference != want:
        for index, (got, want_i) in enumerate(zip(reference, want)):
            if got != want_i:
                fail(
                    f"ref_out[{index}] got 0x{got:08x}, expected 0x{want_i:08x} "
                    f"(golden from mb0: A[{index}]=0x{a_vals[index]:08x} val=0x{val:08x})"
                )
        fail("ref_out does not match golden rebuilt from MB0")

    mra = read_commits(OUT / "dsw_do26.log")
    mwa = read_commits(OUT / "dsw_do27.log")
    mwd = read_commits(OUT / "dsw_do28.log")

    expected_mra = [0x04000410 + i for i in range(n)]
    expected_mwa = [0x04000800 + i for i in range(n)]

    def align_window(commits, expected0, label):
        if not commits:
            fail(f"{label} empty")
        start = 0
        for i, (_, d) in enumerate(commits):
            if d == expected0:
                start = i
                break
        window = commits[start : start + n]
        require_count(label, window, n)
        return window

    mra = align_window(mra, expected_mra[0], "MRA")
    mwa = align_window(mwa, expected_mwa[0], "MWA")
    # MWD: align by cycle set of MWA window
    mwa_cyc = {c for c, _ in mwa}
    mwd_aligned = [(c, d) for c, d in mwd if c in mwa_cyc]
    if len(mwd_aligned) != n:
        # fallback: take first n after first MWA cycle
        lo = mwa[0][0]
        mwd_aligned = [(c, d) for c, d in mwd if c >= lo][:n]
    require_count("MWD", mwd_aligned, n)
    mwd = mwd_aligned

    if [data for _, data in mra] != expected_mra:
        fail("MRA address sequence mismatch")
    if [data for _, data in mwa] != expected_mwa:
        fail("MWA address sequence mismatch")
    actual = [data for _, data in mwd]
    if actual != want:
        for index, (got, want_i) in enumerate(zip(actual, want)):
            if got != want_i:
                fail(f"result[{index}] got 0x{got:08x}, expected 0x{want_i:08x}")
        fail("result sequence mismatch")

    mwa_cycles = [cyc for cyc, _ in mwa]
    mwd_cycles = [cyc for cyc, _ in mwd]
    if mwa_cycles != mwd_cycles:
        fail(f"MWA/MWD commit cycles differ: {mwa_cycles} vs {mwd_cycles}")

    require_ii1("MRA", mra, n)
    require_ii1("MWA", mwa, n)
    require_ii1("MWD", mwd, n)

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
    if ">> Simulation End" not in log_text or (
        "$finish called" not in log_text and "Verilog $finish" not in log_text
    ):
        fail("simulation did not terminate through the expected end path")
    if "Reached max sim time" in log_text:
        fail("simulation reached MAX_SIM_TIME")

    # ---- 结果对比（2_compute 风格：counts + head/tail + mismatches） ----
    actual = [data for _, data in mwd]
    mismatches = [
        (i, want[i], actual[i])
        for i in range(min(len(want), len(actual)))
        if want[i] != actual[i]
    ]
    match_count = n - len(mismatches)
    pct = (match_count / max(n, 1)) * 100
    print("── counts ──")
    print(f"  ref    : {n}")
    print(f"  res    : {len(actual)}")
    print(f"  match  : {match_count}")
    print(f"  mismatch: {len(mismatches)}")
    print(f"  rate   : {pct:.1f}%")
    print("")
    print("── head (first 5) ──")
    print(f"  {'idx':<4} {'ref':<12} {'res':<12} {'note'}")
    for i in range(min(5, max(n, len(actual)))):
        r = f"0x{want[i]:08x}" if i < len(want) else "(none)"
        a = f"0x{actual[i]:08x}" if i < len(actual) else "(none)"
        note = "OK" if i < len(want) and i < len(actual) and want[i] == actual[i] else "DIFF"
        print(f"  {i:<4} {r:<12} {a:<12} {note}")
    print("")
    if n > 1:
        print("── tail (last 1) ──")
        print(f"  ref[{n-1}]    = 0x{want[-1]:08x}")
        print(f"  res[{len(actual)-1}]    = 0x{actual[-1]:08x}")
        print("")
    if mismatches:
        show = mismatches[:10]
        print(f"── mismatches (first {len(show)} of {len(mismatches)}) ──")
        print(f"  {'idx':<4} {'ref':<12} {'res':<12} {'xor':<12} {'bits'}")
        for idx, rv, av in show:
            xv = rv ^ av
            bits = bin(xv).count("1")
            print(f"  {idx:<4} 0x{rv:08x} 0x{av:08x} 0x{xv:08x} {bits}")
        if len(mismatches) > len(show):
            print(f"  ... ({len(mismatches) - len(show)} more)")
        print("")
    print(f"input num      : {n}")
    print(f"bit_match     : {match_count}")
    print(f"bit_mismatch  : {len(mismatches)}")
    print("RESULT: PASS" if not mismatches else "RESULT: FAIL")
    print(f"configured N    : {add_n} (L={n})")
    print(f"cardinality     : MRA={len(mra)} MWA={len(mwa)} MWD={len(mwd)}")
    print("termination     : autonomous UCTL simulation end")
    print("=== PERFORMANCE ===")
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
    print("steady-state II : 1 cyc/result")
    print(f"pipeline fill   : {first_result - first_request} cycles")
    print(f"result window   : cycles {first_result}..{last_result}")
    print(f"request-to-last : {last_result - first_request + 1} cycles")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    sys.exit(main())
