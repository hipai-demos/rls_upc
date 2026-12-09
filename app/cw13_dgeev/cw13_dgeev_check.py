#!/usr/bin/env python3
"""Check isolated or normal cw13_dgeev runs against the FP32 staged C model."""
# 修订 2026-11-30，Codex：性能段输出 fp32 主精度和 Mixed/UPT0 部署。

from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes
import os
import re
from itertools import groupby
from pathlib import Path
import subprocess
import tempfile


CASE = "cw13_dgeev"
PHASES = ("copy", "identity", "B-column temp", "B-column back", "B-row temp",
          "B-row back", "pivot positive zeros", "V-column temp", "V-column back", "eigval")
PAIRED_PHASES = {2: 4, 3: 6, 4: 4, 5: 6, 7: 4, 8: 6}
ROUTE = {26: 8, 8: 20, 10: 20, 14: 20, 15: 9, 9: 15, 12: 10, 13: 11,
         11: 13, 37: 12, 0: 14, 2: 0, 4: 2, 5: 14, 36: 4}
PASS, ROTATE, ANGLE, CLEAR_SCAN, SCAN_ROW, TAKE_SCAN, DRAIN = range(7)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def addr(bank, offset):
    return (1 << (bank + 10)) | offset


def bank_of(address):
    return (address >> 10).bit_length() - 1


def command(mode):
    return addr(6, 8 + mode)


def hex_image(path):
    return [int(line, 16) for line in path.read_text(encoding="ascii").split()]


def native(path):
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.startswith("#") and line.strip():
                cycle, pc, instr = line.split()
                yield int(cycle), int(pc), int(instr, 16)


def beats(path):
    items = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.startswith("#") and line.strip():
                cycle, valid, data, ready = line.split()
                if valid == "1":
                    require(ready == "1", f"{path.name} backpressure at C{cycle}")
                    items.append((int(cycle), int(data, 16)))
    return items


def check_sequence(expected, actual, label):
    for index, (a, b) in enumerate(zip(expected, actual)):
        if a != b:
            raise ValueError(f"{label}, item {index}: expected {a!r}, got {b!r}")
    require(len(expected) == len(actual),
            f"{label}: expected {len(expected)} items, got {len(actual)}")


def c_reference(raw, n):
    here = Path(__file__).resolve().parent
    floats = ctypes.c_float * len(raw)
    raw_words = (ctypes.c_uint32 * len(raw))(*raw)
    matrix = ctypes.cast(raw_words, ctypes.POINTER(ctypes.c_float))
    values, vectors = (ctypes.c_float * max(0, n))(), floats()
    pivots = ((ctypes.c_int * 2) * 50)()
    observer_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_uint32)
    expected = []

    @observer_type
    def observe(_context, phase, rotation, bank, offset, word):
        expected.append((phase, rotation, addr(bank, offset), word))

    with tempfile.TemporaryDirectory(prefix="codex_cw13_ref_") as temp:
        so = Path(temp) / "ref.so"
        subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC",
                        "-ffp-contract=off", "-fno-fast-math",
                        str(here / f"{CASE}_cmodel.c"), "-o", str(so), "-lm"], check=True)
        ref = ctypes.CDLL(str(so)).dgeev_cmodel_traced
        ref.argtypes = [ctypes.c_int, *([ctypes.POINTER(ctypes.c_float)] * 3),
                        ctypes.POINTER(ctypes.c_int * 2), observer_type, ctypes.c_void_p]
        ref.restype = ctypes.c_int
        count = ref(n, matrix, values, vectors, pivots, observe, None)
    require(0 <= count <= 50, f"invalid reference rotation count {count}")
    return expected, [tuple(pivots[i]) for i in range(count)]


def plan_reads(n, pivots):
    sequence = [addr(6, 0)]
    batches = []

    def xs(bank, offsets):
        sequence.extend(addr(bank, offset) for offset in offsets)

    def header(mode):
        sequence.append(command(mode))

    if n > 0:
        span = n * n
        p_base, q_base = 1 + 2 * span, 1 + 2 * span + n
        header(PASS)
        xs(0, range(1, span + 1))
        xs(6, (2 if i == j else 1 for i in range(n) for j in range(n)))
        scans = len(pivots) + (len(pivots) < 50) if n > 1 else 0
        for r in range(scans):
            header(CLEAR_SCAN)
            header(SCAN_ROW)
            for i in range(n - 1):
                batches.append(("scan", len(sequence), n - i - 1, 1, 8))
                xs(4, (1 + i * n + j for j in range(i + 1, n)))
            header(TAKE_SCAN)
            if r == len(pivots):
                break
            p, q = pivots[r]
            header(ANGLE)
            xs(4, (1 + p * n + p, 1 + q * n + q, 1 + p * n + q))
            for panel in range(3):
                header(ROTATE)
                batches.append(("rotate", len(sequence), 2 * n, 2, 4))
                for i in range(n):
                    if panel == 1:
                        pair = (1 + p * n + i, 1 + q * n + i)
                    else:
                        base = 1 + (span if panel == 2 else 0) + i * n
                        pair = (base + p, base + q)
                    xs(4, pair)
                header(PASS)
                batches.append(("restore", len(sequence), 2 * n, 2, 6))
                for i in range(n):
                    xs(4, (p_base + i, q_base + i))
                if panel == 1:
                    xs(6, (1, 1))
        header(PASS)
        xs(4, (1 + i * (n + 1) for i in range(n)))
    header(DRAIN)
    return sequence, batches


def check_routes(inp):
    words = hex_image(inp / "dsw_iram_init.hex")
    routed = sum((words[i] & 0xffffffff) << (32 * i) for i in range(14))
    require([((routed >> (6 * i)) & 63) for i in range(74)] ==
            [ROUTE.get(i, -1) + 1 for i in range(74)], "unexpected DSW route image")


def check_images(inp, out):
    sizes, targets = {}, {}
    end_cycles = []
    parks = {}
    for name in ("uctl", "dsw", *(f"upu{k}" for k in range(8))):
        filename = f"{name}_{'cp_' if name.startswith('upu') else ''}iram_init.hex"
        image = hex_image(inp / filename)
        require(len(image) == 1024, f"{filename}: expected 1024 words")
        effective = max((pc + 1 for pc, word in enumerate(image) if word), default=1)
        sizes[name] = effective
        largest = 0
        if name in ("upu0", "upu1", "upu2"):
            dp = hex_image(inp / f"{name}_dp_iram_init.hex")
            require(len(dp) == 1024, f"{name} DP: expected 1024 words")
            dp_size = max(pc + 1 for pc, word in enumerate(dp) if word)
            sizes[f"{name}_dp"] = dp_size
            for pc, word in enumerate(image[:effective]):
                require((word & 1023) < dp_size, f"{name} CP{pc} has bad DP reference")
                if word >> 31:
                    no, yes = (word >> 22) & 7, (word >> 25) & 7
                    if 0 in (no, yes):
                        destination = (word >> 12) & 1023
                        require(destination < effective, f"{name} CP{pc} has bad target {destination}")
                        largest = max(largest, destination)
        elif name not in ("upu3",):
            for pc, word in enumerate(image[:effective]):
                if not word >> 63:
                    continue
                stat = bool(word & (1 << 61))
                no, yes = (word >> 59) & 3, (word >> 57) & 3
                v = (word >> 48) & 511
                if no == 2:
                    destination = pc + v if stat else v
                    require(destination < effective, f"{name} PC{pc} has bad target {destination}")
                    largest = max(largest, v if not stat else 0)
                if stat and yes == 2:
                    require(v < effective, f"{name} PC{pc} has bad absolute target {v}")
                    largest = max(largest, v)
            trace = list(native(out / f"{name}_inst.log"))
            for cycle, pc, word in trace:
                require(pc < effective and word == image[pc],
                        f"{name} C{cycle}: execution outside its image at PC{pc}")
                if name == "uctl" and word >> 63 == 0 and (word >> 37) & 31 == 15:
                    end_cycles.append(cycle)
            if name == "uctl":
                require(end_cycles and all(word == 0x8800FFFFFFFFFFFF
                                          for _, _, word in trace[end_cycles[-1]+1:]),
                        "UCTL did not quietly park after SIMEND")
            elif name in ("upu4", "upu5", "upu6", "upu7"):
                _, final_pc, final_word = trace[-1]
                require(final_word in (0x8800FFFFFFFFFFFF, 0xA800FFFFFFFFFFFF),
                        f"{name} did not reach its silent hold state")
                parks[name] = 1 + max(t for t, pc, word in trace if (pc, word) != (final_pc, final_word))
        targets[name] = largest
    require(len(end_cycles) == 1, f"executed {len(end_cycles)} SIMEND instructions")
    return sizes, targets, end_cycles[0], parks


def validate(inp, out):
    check_routes(inp)
    images = {bank: hex_image(inp / f"udm_mb{bank}_init.hex") for bank in (0, 3, 4, 6)}
    require(all(len(words) == 1024 for words in images.values()), "UDM images must be complete")
    n_word = images[6][0]
    n = ctypes.c_int32(n_word).value
    require(n <= 22, f"unexpected matrix order {n}")
    raw = images[0][1:1 + max(n, 0) ** 2]
    require(images[6][1:3] == [0, 0x3f800000] and images[6][8:15] == list(range(7)),
            "unexpected UDM control constants")
    require(images[3] == [0] * 1024 and images[4] == [0] * 1024,
            "work and output banks must start with zeros")
    reference, pivots = c_reference(raw, n)
    reads, responses = (beats(out / f"dsw_di{i}.log") for i in (8, 20))
    addresses, data = (beats(out / f"dsw_di{i}.log") for i in (4, 12))
    check_sequence([c for c, _ in addresses], [c for c, _ in data], "full MWA/MWD valid cycles")
    for index, ((cycle, wa), (_, wd), (phase, rotation, exp_addr, exp_data)) in enumerate(
            zip(addresses, data, reference)):
        require((wa, wd) == (exp_addr, exp_data),
                f"write {index} C{cycle} {PHASES[phase]} rotation {rotation+1}: "
                f"expected {exp_addr:08x}/{exp_data:08x}, got {wa:08x}/{wd:08x}")
    require(len(addresses) == len(reference),
            f"expected {len(reference)} complete write pairs, got {len(addresses)}")
    read_plan, batches = plan_reads(n, pivots)
    check_sequence(read_plan, [a for _, a in reads], "actual MRA words")
    writes = iter(zip(addresses, data))
    pending = next(writes, None)
    return_plan = []
    for cycle, location in reads:
        bank = bank_of(location)
        while pending and pending[0][0] < cycle:
            (_, wa), (_, wd) = pending
            images[bank_of(wa)][wa & 1023] = wd
            pending = next(writes, None)
        if pending and pending[0][0] == cycle:
            require(bank != bank_of(pending[0][1]), f"same-bank read/write conflict at C{cycle}")
        return_plan.append((cycle + 2, images[bank][location & 1023]))
    check_sequence(return_plan, responses, "complete business MRD data")
    intervals = defaultdict(set)
    for label, first, count, group, planned in batches:
        points = [cycle for cycle, _ in reads[first:first + count]]
        if group == 2:
            require(all(b - a == 1 for a, b in zip(points[::2], points[1::2])),
                    f"{label} pair not consecutive")
        starts = points[::group]
        differences = {b - a for a, b in zip(starts, starts[1:])}
        require(not differences or differences == {planned}, f"{label} II {differences}, planned {planned}")
        intervals[label].update(differences)
    for (phase, rotation), batch in groupby(zip(reference, addresses), key=lambda entry: entry[0][:2]):
        points = [addr_beat[0] for _, addr_beat in batch]
        if phase in PAIRED_PHASES:
            require(all(b - a == 1 for a, b in zip(points[::2], points[1::2])),
                    f"{PHASES[phase]} round {rotation+1}: writes not adjacent")
            ii = {b - a for a, b in zip(points[::2], points[2::2])}
            require(not ii or ii == {PAIRED_PHASES[phase]}, f"{PHASES[phase]} write II {ii}")
    sizes, targets, simend, parks = check_images(inp, out)
    last_commit = addresses[-1][0] + 1 if addresses else responses[-1][0]
    last_park = max(parks.values())
    require(simend >= max(last_commit, last_park) + 16, "SIMEND precedes the required drain")
    require(not addresses or addresses[-1][0] + 1 < simend, "write at or after SIMEND")
    print(f"{CASE} n={n} rotations={len(pivots)} pivots={pivots}")
    count = max(0, n) * (max(0, n) + 1)
    print(f"bitmatch PASS {count}/{count}, full write pairs={len(reference)}, "
          "extra_beats=0 missing_beats=0, 0 ULP")
    print(f"IRAM {sizes}; largest direct targets {targets}; SIMEND C{simend} once")
    print(f"steady II {dict(intervals)}; bounds scan=4 rotate=4 restore=4")
    if addresses:
        first, last = reads[0][0], addresses[-1][0] + 1
        delay = last - first
        print(f"e2e_delay = {delay} cycles (descriptor MRA C{first} through commit C{last})")
    else:
        delay = None
    import sys
    repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
    sys.path.insert(0, str(repo / "run/scripts/utilities"))
    from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
    cu = detect_used_compute_units(inp.parent.parent)
    rot_ii = max(intervals.get("rotate", set()), default=None)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print("core           : Mixed/UPT0")
    print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
    print(f"input num      : {max(1, n)}")
    print(f"net throughput : {f'{rot_ii} cyc/result' if rot_ii is not None else 'N/A'}")
    print(f"per-alu ii     : {format_per_alu_ii(rot_ii, cu['alu_count'], 'cyc/result')}")
    print(f"e2e delay      : {f'{delay} cyc' if delay is not None else 'N/A'}")
    print(f"e2e throughput : {f'{delay / max(1, n):.4g} cyc/input' if delay is not None else 'N/A'}")
    print("=== SUMMARY ===")
    print(f"bit_match      : {count}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        out = args.run_dir / "run/out"
        console = Path(os.environ.get("PUT_CASE_LOG", out / "run_sim.log")).read_text(encoding="utf-8")
        require(re.search(r"^-case\s*:\s*" + CASE + r"\s*$", console, re.M)
                and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", console, re.M)
                and console.count(">> Simulation Start") == console.count(">> Simulation End") == 1
                and not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time", console, re.I),
                "missing case/model binding or clean simulator completion")
        return validate(args.run_dir / "run/in", out)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"{CASE} FAIL: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
