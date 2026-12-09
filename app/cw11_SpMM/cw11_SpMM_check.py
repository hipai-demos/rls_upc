#!/usr/bin/env python3
"""Check CSR and B transactions, native loops, and clean C versus written and read-back C."""
# 修订 2026-11-30，Codex：性能段输出本实现的 int32 主精度。
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


CASE = "cw11_SpMM"
MASK = 0xFFFFFFFF
GUARD = 0x5AA55AA5
PARK = 0x8A00FFFFFFFFFFFF
SIMEND = 0x1EF00000000
PAIR_BASE = 0x0C000C00
WRITE_BASE = 0x04004000
MB2, MB3, MB4, MB5 = 0x1000, 0x2000, 0x4000, 0x8000
ROUTES = {8:20, 10:20, 11:21, 12:22, 13:11, 15:9, 26:8, 32:10, 36:15, 37:12}
GROUP = 0x0000000C00002000
FRAME_END = 0x0000000C00004000
FRAME_PULSE = 0x0000001500005500
CNT0_DOWN = 0x00000002000001E1
CNT1_DOWN = 0x0000000201E10000
NATIVE_MAC = 0x1A


@dataclass(frozen=True)
class Fixture:
    name: str
    base: int
    limit: int
    m: int
    k: int
    n: int
    rowptr: tuple[int, ...] = ()


FIXTURES = (
    Fixture("default",        0,   24,  3, 4,  3, (0, 2, 2, 5)),
    Fixture("one-wrap",      24,   32,  1, 1,  1, (0, 1)),
    Fixture("offset-empty",  32,   72,  4, 3,  5, (2, 5, 5, 5, 7)),
    Fixture("long-65",       72,  144,  1, 4,  2, (0, 65)),
    Fixture("wide-33",      144,  248,  1, 3, 33, (0, 3)),
    Fixture("zero-m",       248,  256,  0, 0,  3),
    Fixture("zero-n",       256,  264,  3, 0,  0),
    Fixture("negative-n",   264,  272,  1, 0, -7),
    Fixture("negative-m",   272, 1024, -2, 0,  3),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    if not isinstance(actual, (list, tuple)):
        raise ValueError(f"{label}: {actual!r} != {expected!r}")
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label} item {index}: {got!r} != {want!r} (counts {len(actual)}/{len(expected)})")
    raise ValueError(f"{label}: count {len(actual)}/{len(expected)}")


def words(path):
    return [int(word, 16) for word in path.read_text(encoding="ascii").split()]


def transactions(path, end):
    events = []
    header = None
    last = -1
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip():
                continue
            if line.startswith("#"):
                columns = line.lstrip("# ").lower().split()
                if columns in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]):
                    header = columns
                continue
            fields = line.split()
            require(header and len(fields) == 4, f"{path.name}: malformed row")
            row = dict(zip(header, fields))
            cycle = int(row["cyc"])
            require(cycle == last+1 and row["vld"] in ("0", "1") and row["rdy"] in ("0", "1"),
                    f"{path.name}: invalid or missing row at C{cycle}")
            if row["vld"] == "1":
                require(row["rdy"] == "1", f"{path.name}: blocked at C{cycle}")
                events.append((cycle, int(row["data"], 16)))
            last = cycle
    require(last >= end, f"{path.name}: trace ends before SIMEND")
    return events


def native_trace(path, image, used):
    trace = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            cycle, pc, word = line.split()
            pc, word = int(pc), int(word, 16)
            require(int(cycle) == len(trace) and 0 <= pc < used and word == image[pc],
                    f"{path.name}: incomplete trace or image mismatch at C{cycle}")
            trace.append((pc, word))
    require(trace, f"{path.name}: empty trace")
    return trace


def inspect_image(image):
    require(len(image) == 1024, "wrong number of capacity words in image")
    used = max((index+1 for index, word in enumerate(image) if word), default=0)
    require(used, "empty active IRAM")
    absolute = set()
    relative = set()
    for pc, word in enumerate(image[:used]):
        if not word >> 63:
            continue
        cond, false, true = (word >> 61) & 1, (word >> 59) & 3, (word >> 57) & 3
        value = (word >> 48) & 511
        if false == 2:
            (relative if cond else absolute).add(pc+value if cond else value)
        if cond and true == 2:
            absolute.add(value)
    require(all(0 <= target < used for target in absolute | relative), "jump outside effective image")
    require(all(target <= 511 for target in absolute), "direct target wider than nine bits")
    return used, sorted(absolute), sorted(relative)


def verify_control(images, out):
    traces = {}
    for unit in ("uctl", "dsw", "upu4", "upu5", "upu6", "upu7"):
        suffix = "_cp" if unit.startswith("upu") else ""
        image = words(images / f"{unit}{suffix}_iram_init.hex")
        used, absolute, relative = inspect_image(image)
        trace = native_trace(out / f"{unit}_inst.log", image, used)
        traces[unit] = trace
        print(f"{unit} IRAM={used}/1024 absolute={absolute} relative={relative}")
        if unit == "dsw":
            exact("DSW route", sum((word & MASK) << (32*i) for i, word in enumerate(image[:14])),
                  sum((di+1) << (6*do) for do, di in ROUTES.items()))
            require(all(word >> 32 == 16+i for i, word in enumerate(image[:14]))
                    and image[14] == PARK and all(pc == 14 for pc, _ in trace[14:]),
                    "DSW must adopt one static route")
        if unit.startswith("upu"):
            exact(f"{unit} ALU mode", [word & MASK for _, word in trace if word >> 32 == 15], [0])
    ends = [cycle for cycle, (_, word) in enumerate(traces["uctl"]) if word == SIMEND]
    require(len(ends) == 1 and all(len(trace) > ends[0] for trace in traces.values()),
            "expected one SIMEND and all six instruction traces")
    require(all(word == PARK for _, word in traces["uctl"][ends[0]+1:]),
            "UCTL must park after SIMEND")
    for unit in ("upu4", "upu5", "upu6", "upu7"):
        require(traces[unit][ends[0]][1] == PARK, f"{unit} did not park before SIMEND")
    return traces, ends[0]


def run_binding(log):
    source = log.read_text(encoding="utf-8")
    for pattern in (rf"^-case\s*:\s*{CASE}\s*$", r"^-simulator\s*:\s*verilator\b",
                    r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$"):
        require(re.search(pattern, source, re.M), f"run binding missing: {pattern}")
    body = source.split("======== [4/5] run_sim ========", 1)[-1].split("======== [5/5]", 1)[0]
    require(">> Simulation Start" in body and ">> Simulation End" in body
            and not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time|not found", body, re.I),
            "incomplete simulation or model diagnostic")


def clean_results(images, source):
    i32 = ctypes.c_int32
    with tempfile.TemporaryDirectory(prefix="codex_cw11_check_") as tmp:
        library = Path(tmp) / "spmm.so"
        subprocess.run(["/usr/bin/gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-DCASE_NO_MAIN",
                        "-shared", "-fPIC", str(source), "-o", str(library)],
                       check=True, capture_output=True, text=True)
        ref = ctypes.CDLL(str(library))
        multiply = ref.SpMM
        multiply.argtypes = [i32, i32] + [ctypes.POINTER(i32)] * 5
        multiply.restype = None
        results = []
        for fixture in FIXTURES:
            begin = fixture.base+1
            rowptr = images[3][begin:begin+len(fixture.rowptr)]
            exact(f"{fixture.name} rowptr image", rowptr, list(fixture.rowptr))
            exact(f"{fixture.name} descriptor", images[5][fixture.base:begin+1],
                  [fixture.m & MASK, fixture.n & MASK])
            cols = images[0][begin:begin+(rowptr[-1] if rowptr else 0)]
            vals = images[1][begin:begin+len(cols)]
            dense = images[2][begin:begin+fixture.k*max(0, fixture.n)]
            require(all(0 <= col < fixture.k for col in cols[rowptr[0]:]) if rowptr else True,
                    f"{fixture.name}: non-prefix column index outside B")
            size = fixture.m*fixture.n if rowptr else 0
            result = (i32 * (size+2))(*([GUARD] * (size+2)))
            reference_args = [(i32 * len(items))(*items) for items in (rowptr, cols, vals, dense)]
            result_addr = ctypes.cast(ctypes.byref(result, ctypes.sizeof(i32)), ctypes.POINTER(i32))
            multiply(fixture.m, fixture.n, *reference_args, result_addr)
            exact(f"{fixture.name} clean C protection", [result[0], result[-1]], [GUARD, GUARD])
            results.append([word & MASK for word in result[1:-1]])
    exact("default clean C example", results[0], [x & MASK for x in (-4,-1,6,0,0,0,28,2,-18)])
    exact("n=1 clean C wrap", results[1], [2147483645])
    return results


def select_events(events, begin, end):
    return [(cycle, value) for cycle, value in events if begin <= cycle < end]


def values(events):
    return [value for _, value in events]


def cycles(events):
    return [cycle for cycle, _ in events]


def verify_frame(fixture, result, banks, ports, traces, start, stop):
    name, base, m, k, n, rowptr = (
        fixture.name, fixture.base, fixture.m, fixture.k, fixture.n, fixture.rowptr)
    p0, meta4, b_addr, from5, c_data, c_addr, mrd0, mrd1, mrd2 = (
        select_events(ports[di], start, stop) for di in (8,9,10,11,12,15,20,21,22))
    addresses = [MB5+base, MB5+base+1]
    data = banks[5][base:base+2]
    groups = []
    for row, (lo, hi) in enumerate(zip(rowptr, rowptr[1:])):
        boundary = [MB3+base+row+1, MB3+base+row+2]
        endpoints = [lo, hi]
        addresses.extend(boundary)
        data.extend(endpoints)
        for col in range(0, n, 2):
            groups.append((row, col, lo, hi, len(addresses)))
            addresses.extend(boundary)
            addresses.extend(PAIR_BASE+base+1+p for p in range(lo, hi))
            data.extend(endpoints)
            data.extend(banks[0][base+1+lo:base+1+hi])
    exact(f"{name} p0 MRA", values(p0), addresses)
    exact(f"{name} p0 business MRD", mrd0,
          [(cycle+2, expected) for (cycle, _), expected in zip(p0, data)])
    exact(f"{name} C addresses", values(c_addr), [WRITE_BASE+base+1+i for i in range(len(result))])
    exact(f"{name} C data vs clean C", values(c_data), result)
    exact(f"{name} paired address and data", cycles(c_addr), cycles(c_data))
    group_pulses = [cycle for cycle in range(start, stop) if traces["upu4"][cycle][1] == GROUP]
    frame_ends = [cycle for cycle in range(start, stop) if traces["upu4"][cycle][1] == FRAME_END]
    require(len(frame_ends) == 1 and (not c_addr or c_addr[-1][0]+1 < frame_ends[0]),
            f"{name}: frame-end ordering")
    exact(f"{name} group notification count", len(group_pulses), len(groups))
    exact(f"{name} CNT1 segments",
          sum(word == CNT1_DOWN for _, word in traces["upu4"][start:stop]),
          m * ((n+15)//16) if rowptr else 0)

    exp_meta, exp_from5, exp_mrd1 = [], [], []
    exp_b_addr, exp_mrd2, exp_mac, exp_writes = [], [], [], []
    interval_samples = []
    for pulse, (row, col, lo, hi, at) in zip(group_pulses, groups):
        width, length = min(2, n-col), hi-lo
        r = p0[at][0]-4
        exact(f"{name} row {row} col {col} group start", r, pulse+4)
        exact(f"{name} row {row} col {col} second row pointer", p0[at+1][0], r+5)
        pair_slots = cycles(p0[at+2:at+2+length])
        exact(f"{name} row {row} col {col} CSR sequence", pair_slots, list(range(r+29, r+29+2*length, 2)))
        interval_samples.extend(b-a for a, b in zip(pair_slots, pair_slots[1:]))
        meta = [(r+17, length), (r+18, width-1)]
        exp_meta.extend(meta)
        exp_from5.extend(meta)
        for cycle, p in zip(pair_slots, range(lo, hi)):
            col_id, val = banks[0][base+1+p], banks[1][base+1+p]
            exp_mrd1.append((cycle+2, val))
            exp_from5.append((cycle+8, val))
            for lane in range(width):
                offset = base+1+col_id*n+col+lane
                exp_b_addr.append((cycle+7+lane, MB2+offset))
                exp_mrd2.append((cycle+9+lane, banks[2][offset]))
                exp_mac.append(cycle+12+lane)
        exp_writes.extend(r+47+2*length+lane for lane in range(width))

    exact(f"{name} M4 group commands", meta4, exp_meta)
    exact(f"{name} M5 group and term values", from5, exp_from5)
    exact(f"{name} p1 paired val return", mrd1, exp_mrd1)
    exact(f"{name} actual B addresses and width", b_addr, exp_b_addr)
    exact(f"{name} actual B read data", mrd2, exp_mrd2)
    exact(f"{name} M6 MAC issue", [
        cycle for cycle in range(start, stop)
        if (word := traces["upu6"][cycle][1]) >> 63 and ((word >> 36) & 63) == NATIVE_MAC
    ], exp_mac)
    exact(f"{name} C source window", cycles(c_addr), exp_writes)
    for core in ("upu5", "upu6", "upu7"):
        exact(f"{name} {core} CNT0 launches",
              sum(word == CNT0_DOWN for _, word in traces[core][start:stop]),
              sum(hi > lo or core == "upu7" for _, _, lo, hi, _ in groups))

    ii = max(interval_samples) if interval_samples else None
    latency = c_addr[-1][0]+1-p0[0][0] if c_addr else None
    print(f"{name} m={m} k={k} n={n} groups={len(groups)} CSR={len(exp_mrd1)} "
          f"B/MAC={len(exp_mac)} C={len(result)} "
          f"start={p0[0][0]} commit={c_addr[-1][0]+1 if c_addr else '-'} "
          f"e2e={latency if latency is not None else '-'} II={ii if ii is not None else '-'}")
    return len(result), len(exp_mac), len(exp_mrd1), len(interval_samples), latency, ii


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive with run/in and run/out")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    try:
        if args.directory:
            root = args.directory.resolve()
            log = root / "run/out/run_sim.log"
            source = root / f"{CASE}.c"
            if not source.is_file():
                source = here / f"{CASE}.c"
        else:
            root = next(parent for parent in here.parents if (parent / "run_all.py").is_file())
            log = Path(os.environ.get("PUT_CASE_LOG", root / "run/out/run_sim.log"))
            source = here / f"{CASE}.c"
        run_binding(log)
        images, out = root / "run/in", root / "run/out"
        banks = [words(images / f"udm_mb{bank}_init.hex") for bank in range(6)]
        require(all(len(bank) == 1024 for bank in banks), "UDM bank capacity mismatch")
        exact("MB4 initial zeros", banks[4], [0] * 1024)
        results = clean_results(banks, source)
        traces, end = verify_control(images, out)
        ports = {di: transactions(out / f"dsw_di{di}.log", end) for di in set(ROUTES.values())}
        for do in (26,32):
            di = ROUTES[do]
            exact(f"DSW DI{di}/DO{do}", transactions(out / f"dsw_do{do}.log", end), ports[di])
        launches = [cycle for cycle, (_, word) in enumerate(traces["uctl"]) if word == FRAME_PULSE]
        exact("boot plus frame pulses", len(launches), len(FIXTURES)+1)
        starts = launches[1:]
        require(all(starts[0] <= cycle < end for events in ports.values() for cycle, _ in events),
                "business traffic outside frames")
        counts = [
            verify_frame(fixture, result, banks, ports, traces, start, stop)
            for fixture, result, start, stop in zip(FIXTURES, results, starts, starts[1:]+[end])
        ]
        last_commit = ports[15][-1][0] + 1
        last_park = max(1 + max(t for t, (_, word) in enumerate(traces[core]) if word != PARK)
                        for core in ("upu4", "upu5", "upu6", "upu7"))
        require(16 <= end - max(last_commit, last_park) <= 32, "SIMEND drain after final core park")
        written = sum(c[0] for c in counts)
        macs = sum(c[1] for c in counts)
        pairs = sum(c[2] for c in counts)
        intervals = sum(c[3] for c in counts)
        rep = next((c for c in counts if c[4] is not None), counts[0])
        require(intervals > 0, "steady-state II was not observed")
        print(f"{len(FIXTURES)} frames; CSR pairs={pairs}; true B reads and MACs={macs}; "
              f"write bitmatch={written}/{written}; extra_beats=0 missing_beats=0; "
              f"steady II=2 cycles/term ({intervals} intervals); SIMEND=C{end}")
        repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
        sys.path.insert(0, str(repo / "run/scripts/utilities"))
        from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
        cu = detect_used_compute_units(root)
        rep_e2e, rep_ii = rep[4], rep[5] if rep[5] is not None else 2
        rep_macs = rep[1]
        print("=== PERFORMANCE (UPT0) ===")
        print("dtype          : int32")
        print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
        print(f"input num      : {rep_macs}")
        print(f"net throughput : {rep_ii} cyc/product")
        print(f"per-alu ii     : {format_per_alu_ii(rep_ii, cu['alu_count'], 'cyc/product')}")
        print(f"e2e delay      : {f'{rep_e2e} cyc' if rep_e2e is not None else 'N/A'}")
        print(f"e2e throughput : {f'{rep_e2e / rep_macs:.4g} cyc/product' if (rep_e2e is not None and rep_macs > 0) else 'N/A'}")
        print("=== SUMMARY ===")
        print(f"bit_match      : {written}")
        print("bit_mismatch   : 0")
        print("RESULT         : PASS")
        return 0
    except (ValueError, OSError, StopIteration, subprocess.CalledProcessError) as exc:
        print(f"{CASE}: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            print(exc.stderr, file=sys.stderr)
        print("RESULT        : FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
