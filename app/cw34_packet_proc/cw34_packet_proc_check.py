#!/usr/bin/env python3
"""Validate cw34_packet_proc against the independent int32 C reference."""
# 修订 2026-11-30，Codex：性能段输出 int32 主精度和 Heavy/UPT0 部署。

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
from itertools import pairwise
import os
from pathlib import Path
import re
import subprocess
import tempfile

BANK_DEPTH = 1024
BANK_MASK = (0x400, 0x800, 0x1000)
FIRST_B = 64
CHUNK_PACKETS = 8
CHUNK_GAP = 64
ROUTE = {0: 20, 1: 4, 2: 23, 8: 1, 9: 20, 26: 0, 27: 2, 28: 3, 30: 8, 31: 9, 35: 5}
IMAGE_NAMES = ("H0 CP", "H0 DP", "H1 CP", "H1 DP", "H2 CP", "H2 DP", "M4", "DSW", "UCTL")
IMAGE_FILES = (
    "upu0_cp_iram_init.hex", "upu0_dp_iram_init.hex",
    "upu1_cp_iram_init.hex", "upu1_dp_iram_init.hex",
    "upu2_cp_iram_init.hex", "upu2_dp_iram_init.hex",
    "upu4_cp_iram_init.hex", "dsw_iram_init.hex", "uctl_iram_init.hex",
)
Beat = tuple[int, int]


@dataclass(frozen=True)
class Frame:
    raw_n: int
    raw_r: int
    has_buf: int
    has_rules: int
    n: int
    r: int
    image: list[list[int]]


@dataclass
class Calendar:
    di: dict[int, list[Beat]]
    first_key_indices: list[list[int]]
    packet_writes: int
    commit: int


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def word_file(path: Path, base: int = 16) -> list[int]:
    return [int(token, base) for token in path.read_text(encoding="utf-8").split()]


def u32(value: int) -> int:
    return value & 0xFFFFFFFF


def load_frame(in_dir: Path) -> Frame:
    raw_n, raw_r, has_buf, has_rules, packet_words, rule_words = word_file(
        in_dir / "cw34_parameters.txt", 10
    )
    require(has_buf in (0, 1) and has_rules in (0, 1), "invalid pointer flags")
    require(all(-(1 << 31) <= v < (1 << 31) for v in (raw_n, raw_r)), "length outside int32")
    n = max(0, raw_n) if has_buf else 0
    r = max(0, raw_r) if n and has_rules else 0
    require(8 * n <= packet_words <= 1016 and packet_words % 8 == 0, "invalid packet extent")
    require(4 * r <= rule_words <= 1020 and rule_words % 4 == 0, "invalid rule extent")
    image = [word_file(in_dir / f"udm_mb{b}_init.hex") for b in range(3)]
    for b, words in enumerate(image):
        require(len(words) == BANK_DEPTH and all(0 <= v <= 0xFFFFFFFF for v in words),
                f"Bank {b} input image size or value")
    for b, words_used in enumerate((packet_words, rule_words, 0)):
        require(image[b][0] == 0 and not any(image[b][1 + words_used :]),
                f"Bank {b} unused words must be zero")
    for p in range(n):
        first = 1 + 8 * p
        require(image[0][first + 5 : first + 8] == [0] * 3,
                f"packet {p}: initial status/port/hit words must be zero")
    return Frame(raw_n, raw_r, has_buf, has_rules, n, r, image)


def c_reference(frame: Frame, source: Path) -> tuple[list[list[int]], int]:
    with tempfile.TemporaryDirectory(prefix="codex_cw34_reference_") as scratch:
        library = Path(scratch) / "packet_proc.so"
        subprocess.run(
            ["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-DCASE_NO_MAIN", "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
        )
        reference = ctypes.CDLL(str(library)).packet_proc
        integer = ctypes.c_int32
        pointer = ctypes.POINTER(integer)
        reference.argtypes = (pointer, integer, pointer, integer)
        reference.restype = integer
        packet = (integer * BANK_DEPTH)(*frame.image[0])
        rules = (integer * BANK_DEPTH)(*frame.image[1])
        packet_ptr = ctypes.cast(ctypes.byref(packet, 4), pointer) if frame.has_buf else None
        rules_ptr = ctypes.cast(ctypes.byref(rules, 4), pointer) if frame.has_rules else None
        count = int(reference(packet_ptr, frame.raw_n, rules_ptr, frame.raw_r))
        final = [list(map(u32, packet)), list(map(u32, rules)), frame.image[2].copy()]
    require(final[1] == frame.image[1] and 0 <= count <= frame.n, "C reference mutated rules or count is out of range")
    final[2][1] = count
    return final, count


def instructions(path: Path):
    with path.open(encoding="utf-8") as trace:
        for row in trace:
            if row.startswith("#") or not row.strip():
                continue
            cycle, pc, word, *_ = row.split()
            yield int(cycle), int(pc), int(word, 16)


def read_start_and_end(out: Path) -> tuple[int, int]:
    console = Path(os.environ.get("PUT_CASE_LOG", out / "run_sim.log")).read_text(encoding="utf-8", errors="replace")
    require(re.search(r"^-case\s*:\s*cw34_packet_proc\s*$", console, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", console, re.M),
            "case or upc_noVCD.vrl run identity mismatch")
    require(console.count(">> Simulation Start") == 1 and console.count(">> Simulation End") == 1,
            "simulation start/end count does not match one frame")
    require(not re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
                          console, re.IGNORECASE), "simulation console reports a failure")
    start, end = [], []
    for upt in range(4):
        prefix = f"upt{upt}_" if upt else ""
        for cycle, _, word in instructions(out / f"{prefix}uctl_inst.log"):
            if word >> 63:
                continue
            if upt == 0 and (word & 0xFFFFFFFFFF) == 0x1500000115:
                start.append(cycle)
            if (word >> 37) & 31 == 15:
                end.append((upt, cycle))
    require(len(start) == 1 and len(end) == 1 and end[0][0] == 0, "incorrect UCTL launch or SIMEND count")
    require(all(word == 0x8A00FFFFFFFC0000 for t, _, word in instructions(out / "uctl_inst.log")
                if t > end[0][1]), "UCTL did not silently park after SIMEND")
    return start[0], end[0][1]


def verify_images(in_dir: Path, out: Path) -> list[tuple[int, int]]:
    counts = word_file(in_dir / "cw34_images.txt", 10)
    require(len(counts) == len(IMAGE_FILES), "image count metadata has wrong length")
    ledger = []
    for i, (name, filename, count) in enumerate(zip(IMAGE_NAMES, IMAGE_FILES, counts)):
        words = word_file(in_dir / filename)
        require(0 < count <= BANK_DEPTH == len(words) and not any(words[count:]),
                f"{name}: effective instruction count or padding")
        targets = []
        for pc, word in enumerate(words[:count]):
            if i < 6 and i % 2 == 0:
                require((word & 1023) < counts[i + 1], f"{name} pc={pc}: DP target outside image")
                if word >> 31:
                    mode = (word >> 28) & 3
                    options = ((word >> 22) & 7, (word >> 25) & 7)
                    if mode < 2:
                        options = (options[mode],)
                    for option in options:
                        if option == 0:
                            targets.append((word >> 12) & 1023)
                        elif option == 3:
                            targets.append(2)
                        elif option == 7:
                            targets.append(0)
                        else:
                            require(option in (4, 5, 6), f"{name}: unsupported branch mode {option}")
                    if word & (1 << 30):
                        require(pc + 1 < count, f"{name}: saved return PC outside image")
            elif i >= 6 and word >> 63:
                conditional = bool(word & (1 << 61))
                br0, br1 = (word >> 59) & 3, (word >> 57) & 3
                value = (word >> 48) & 511
                if (br1 if conditional else br0) == 2:
                    targets.append(value)
                if (br1 if conditional else br0) == 3:
                    targets.append(2)
                if conditional and br0 == 2:
                    require(pc + value < count, f"{name}: relative branch outside image")
                if word & (1 << 62):
                    require(pc + 1 < count, f"{name}: saved return PC outside image")
        require(all(0 <= target < count and (i < 6 or target <= 511) for target in targets),
                f"{name}: absolute branch outside image")
        ledger.append((count, max(targets, default=0)))

    route_words = [((sum((di + 1) << (6 * do) for do, di in ROUTE.items()) >> (32 * i)) & 0xFFFFFFFF)
                   for i in range(14)]
    writes = []
    for cycle, _, word in instructions(out / "dsw_inst.log"):
        dst = (word >> 32) & 31
        if word >> 63 == 0 and 16 <= dst < 30:
            writes.append((cycle, dst, u32(word)))
    require([(d, v) for _, d, v in writes] == list(zip(range(16, 30), route_words)),
            "DSW executed route configuration differs from the static route")
    return ledger


def calendar(frame: Frame, final: list[list[int]], count: int, start: int) -> Calendar:
    b0 = start + FIRST_B
    period = 72 + 22 * max(frame.r, 1)
    di: dict[int, list[Beat]] = {port: [] for port in (0, 1, 2, 3, 4, 5, 8, 9, 20, 23)}
    indices = []
    for p in range(frame.n):
        B = b0 + p * period + (p // CHUNK_PACKETS) * CHUNK_GAP
        D = B + period
        base = 1 + 8 * p
        hit = ctypes.c_int32(final[0][base + 7]).value
        action, arg = (0, 0) if hit < 0 else frame.image[1][3 + 4 * hit : 5 + 4 * hit]
        for i, field in enumerate((3, 0, 2)):
            address = BANK_MASK[0] | (base + field)
            di[4].append((B + i, address))
            di[0].append((B + 6 + i, address))
            di[20].append((B + 8 + i, frame.image[0][base + field]))
        visits = 0
        if ctypes.c_int32(frame.image[0][base + 3]).value > 0:
            visits = frame.r if hit < 0 else hit + 1
        starts = []
        for r in range(visits):
            t = B + 24 + 22 * r
            rule = 1 + 4 * r
            starts.append(len(di[0]))
            for j in range(4 if r == hit else 2):
                issue = t + (j if j < 2 else 18 + j)
                di[0].append((issue, BANK_MASK[1] | (rule + j)))
                di[20].append((issue + 2, frame.image[1][rule + j]))
        indices.append(starts)
        di[1].extend((D - 24 + i, data) for i, data in enumerate((u32(hit), action, arg)))
        writes = [(D + 24, 5), (D + 25, 6), (D + 26, 7)]
        if action == 1:
            writes.append((D - 10, 0))
        if action in (1, 2):
            writes.append((D - 2, 3))
        for t, j in sorted(writes):
            di[8].append((t, BANK_MASK[0] | (base + j)))
            di[9].append((t, final[0][base + j]))

    if frame.n:
        last_D = b0 + frame.n * period + ((frame.n - 1) // CHUNK_PACKETS) * CHUNK_GAP
        q = last_D + 32
        for p in range(frame.n):
            status = 1 + 8 * p + 5
            di[5].append((q + p, BANK_MASK[0] | status))
            di[23].append((q + p + 2, final[0][status]))
        commit = q + frame.n + 12
    else:
        commit = b0 + 45
    di[2].append((commit - 1, BANK_MASK[2] | 1))
    di[3].append((commit - 1, count))
    return Calendar(di, indices, len(di[8]), commit)


def read_port(path: Path, simend: int) -> list[Beat]:
    beats = []
    with path.open(encoding="utf-8") as trace:
        header = trace.readline().strip().removeprefix("#").split()
        require(len(header) == 4 and set(header) == {"cyc", "vld", "data", "rdy"},
                f"{path.name}: unrecognized column names")
        ic, iv, idata, ir = (header.index(k) for k in ("cyc", "vld", "data", "rdy"))
        previous = -1
        for row in trace:
            fields = row.split()
            require(len(fields) == 4, f"{path.name}: incomplete line after {previous}")
            cycle = int(fields[ic])
            valid, ready = fields[iv], fields[ir]
            require(cycle == previous + 1 and valid in ("0", "1") and ready in ("0", "1"),
                    f"{path.name}: bad cycle/handshake after {previous}")
            previous = cycle
            if valid == "1":
                require(ready == "1", f"{path.name}: blocked valid at {cycle}")
                beats.append((cycle, int(fields[idata], 16)))
    require(previous >= simend, f"{path.name}: trace ends before SIMEND, cycle {previous}")
    return beats


def compare_beats(name: str, actual: list[Beat], expected: list[Beat]) -> None:
    for i, (got, want) in enumerate(zip(actual, expected)):
        require(got == want, f"{name} beat {i}: got cyc={got[0]} {got[1]:08x}, "
                             f"expected cyc={want[0]} {want[1]:08x}")
    require(len(actual) == len(expected), f"{name}: {len(actual)} beats, expected {len(expected)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path.cwd(), help="runtime root or archived snapshot")
    work = parser.parse_args().run_dir.resolve()
    in_dir, out = work / "run/in", work / "run/out"
    source = work / "cw34_packet_proc.c"
    if not source.is_file():
        source = Path(__file__).resolve().with_name("cw34_packet_proc.c")
    try:
        frame = load_frame(in_dir)
        final, count = c_reference(frame, source)
        launch, simend = read_start_and_end(out)
        ledger = verify_images(in_dir, out)
        plan = calendar(frame, final, count, launch)
        require(simend == plan.commit + 24, "UCTL end is outside the final commit window")
        parks = []
        for core in (0, 1, 2, 4):
            stem = f"upu{core}"
            image = word_file(in_dir / f"{stem}_cp_iram_init.hex")
            slots = list(instructions(out / f"{stem}_inst.log"))
            require(len(slots) > simend and all(0 <= pc < len(image) and word == image[pc]
                                               for _, pc, word in slots), f"{stem}: incomplete or wrong trace")
            final_pc, final_word = slots[-1][1:]
            park = final_word == 0x8A00FFFFFFFC0000 if core == 4 else final_word & 0xFFFFFC00 == 0x8D800000
            require(park, f"{stem}: terminal park missing")
            parks.append(1 + max(t for t, pc, word in slots if (pc, word) != (final_pc, final_word)))
        require(16 <= simend - max(plan.commit, *parks) <= 32, "SIMEND drain after final commit and park")

        traces = {}
        for port, expected in plan.di.items():
            trace = read_port(out / f"dsw_di{port}.log", simend)
            compare_beats(f"DI{port}", trace, expected)
            traces[port] = trace
        # 预编译模型公开这些目的端口。p2 写对由实际静态路由和完整源写对核对。
        for do in (0, 1, 26, 27, 28):
            trace = read_port(out / f"dsw_do{do}.log", simend)
            compare_beats(f"DO{do}", trace, traces[ROUTE[do]])
        for do in (4, 6, 32, 38, 48, 49, 52, 55, 58):
            compare_beats(f"unused DO{do}", read_port(out / f"dsw_do{do}.log", simend), [])
        for wa, wd in ((2, 3), (8, 9)):
            require([c for c, _ in traces[wa]] == [c for c, _ in traces[wd]],
                    f"unpaired MWA/MWD on DI{wa}/DI{wd}")

        measured = [b - a for indices in plan.first_key_indices for a, b in pairwise(
            traces[0][index][0] for index in indices
        )]
        require(all(1 <= ii <= 2 * 11 for ii in measured), "candidate II exceeds the accepted bound")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"RESULT: FAIL ({exc})")
        return 1

    print(f"cw34_packet_proc int32: {frame.n} packets, {frame.r} rules, n_fwd={count}")
    print(f"read addresses: {len(traces[0])} packet/rule, {frame.n} status")
    print(f"UDM writes: {plan.packet_writes} packet pairs + 1 return, extra_beats=0 missing_beats=0")
    print("IRAM used/max absolute target: " + ", ".join(
        f"{name}={used}/{target}" for name, (used, target) in zip(IMAGE_NAMES, ledger)
    ))
    print(f"SIMEND: cyc={simend}")
    print("=== PERFORMANCE (Packet MAT / UPT0) ===")
    print("dtype          : int32")
    print("core           : Heavy/UPT0")
    print("alu count      : 5 (3 Heavy + 1 dual-lane Medm, 11 occupied groups/lanes)")
    print(f"input num      : {frame.n}")
    print(f"net throughput : {max(measured)} cyc/result" if measured else "net throughput : N/A")
    print(f"per-alu ii     : {max(measured) * 5:.4g} alu*cyc/result" if measured else "per-alu ii     : N/A")
    print("candidate bound: II_bound=11 cyc/candidate")
    if frame.n:
        first = traces[0][0][0]
        last = traces[2][-1][0] + 1
        print(f"e2e start      : cyc={first}")
        print(f"e2e end        : cyc={last} (return UDM commit from source + 1)")
        print(f"e2e delay      : {last-first} cyc")
        print(f"e2e throughput : {(last-first)/frame.n:.4g} cyc/input")
    else:
        print("e2e delay      : N/A (empty packet input)")
        print("e2e throughput : N/A")
    print("=== SUMMARY ===")
    print(f"bit_match      : {frame.n + 1}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
