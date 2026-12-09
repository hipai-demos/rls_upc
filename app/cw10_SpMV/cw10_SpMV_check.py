#!/usr/bin/env python3
"""Check the clean C result and the complete CSR reads and writes."""
# 修订 2026-11-30，Codex：性能段输出本实现的 int32 主精度。
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import tempfile

CASE = "cw10_SpMV"
WORD_MASK = 0xFFFFFFFF
BANK_WORDS = 1024
COL_VAL = 0x0C000C00
X, ROWPTR, Y, NROWS = 0x1000, 0x2000, 0x4000, 0x8000
PORTS = ("di8", "di9", "di10", "di11", "di12", "di13", "di20", "di21", "di22",
         "do26", "do27", "do28", "do32")
ROUTES = {26: 8, 32: 10, 36: 9, 37: 12, 8: 20, 10: 20, 11: 21, 12: 22, 13: 11}
START_ROWS, START_TERMS = 0x01E101E0, 0x01E001E1
SIMEND = 0x1EF00000000
PARK = 0x8A00FFFFFFFFFFFF


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label}[{index}]: got {got!r}, expected {want!r}; "
                             f"counts {len(actual)}/{len(expected)}")
    raise ValueError(f"{label}: got {len(actual)} entries, expected {len(expected)}")


def image_words(path, bits):
    values = [int(word, 16) for word in path.read_text(encoding="ascii").split()]
    require(len(values) == BANK_WORDS and all(0 <= word < 1 << bits for word in values),
            f"{path.name}: invalid {bits}-bit image")
    return values


def read_ports(out, last_cycle):
    ports = {}
    for port in PORTS:
        name = f"dsw_{port}.log"
        events = []
        last = -1
        header = None
        with (out / name).open(encoding="ascii") as log:
            for line in log:
                if not line.strip():
                    continue
                if line.startswith("#"):
                    fields = line.lstrip("# ").lower().split()
                    if fields in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]):
                        header = fields
                    continue
                fields = line.split()
                require(header and len(fields) == 4, f"{name}: invalid port format")
                row = dict(zip(header, fields))
                cycle = int(row["cyc"])
                require(cycle == last + 1 and row["vld"] in ("0", "1")
                        and row["rdy"] in ("0", "1"), f"{name}: invalid or missing C{last+1}")
                last = cycle
                if row["vld"] == "1":
                    require(row["rdy"] == "1", f"{name}: backpressure at C{cycle}")
                    data = int(row["data"], 16)
                    require(0 <= data <= WORD_MASK, f"{name}: invalid word at C{cycle}")
                    events.append((cycle, data))
        require(last >= last_cycle, f"{name}: trace ends before UCTL")
        ports[port] = events
    return ports


def read_program(name, inputs, out):
    suffix = "_cp" if name.startswith("upu") else ""
    image = image_words(inputs / f"{name}{suffix}_iram_init.hex", 64)
    used = max((index + 1 for index, word in enumerate(image) if word), default=0)
    require(used > 0, f"{name}: empty program")
    direct, relative = set(), set()
    for pc, word in enumerate(image[:used]):
        if word >> 63 == 0:
            continue
        tested = (word >> 61) & 1
        target = (word >> 48) & 511
        if (word >> 59) & 3 == 2:
            if tested:
                relative.add(pc + target)
            else:
                direct.add(target)
        if tested and (word >> 57) & 3 == 2:
            direct.add(target)
    require(all(0 <= target < used and target <= 511 for target in direct)
            and all(0 <= target < used for target in relative), f"{name}: invalid jump target")
    trace = []
    for line in (out / f"{name}_inst.log").read_text(encoding="ascii").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cycle_text, pc_text, word_text = line.split()
        cycle, pc, word = int(cycle_text), int(pc_text), int(word_text, 16)
        require(cycle == len(trace) and 0 <= pc < used and word == image[pc],
                f"{name}: instruction/image mismatch or missing trace at C{cycle} PC{pc}")
        trace.append((pc, word))
    require(trace, f"{name}: empty trace")
    print(f"{name} IRAM={used}/1024 direct_targets={sorted(direct)}"
          f" relative_targets={sorted(relative)}")
    return image, trace


def model_completed(log, formal):
    console = log.read_text(encoding="utf-8")
    if formal:
        require(re.search(rf"^-case\s*:\s*{CASE}\s*$", console, re.M) and re.search(r"^-simulator\s*:\s*verilator\b", console, re.M), f"{log}: missing formal case/model configuration")
        console = console.split("======== [4/5] run_sim ========", 1)[-1]
        console = console.split("======== [5/5] check_result ========", 1)[0]
    require(re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", console, re.M)
            and console.count(">> Simulation Start") == console.count(">> Simulation End") == 1
            and "Verilog $finish" in console, f"{log}: missing model completion")
    require(not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time",
                          console, re.I), f"{log}: simulation diagnostic")


def clean_c(reference, banks, rows):
    with tempfile.TemporaryDirectory(prefix="codex_cw10_spmv_ref_") as temp:
        library = Path(temp) / "spmv.so"
        subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-DCASE_NO_MAIN", "-fPIC", "-shared", str(reference),
                        "-o", str(library)], check=True)
        spmv = ctypes.CDLL(str(library)).SpMV
        pointer = ctypes.POINTER(ctypes.c_int32)
        spmv.argtypes = [ctypes.c_int32, pointer, pointer, pointer, pointer, pointer]
        spmv.restype = None
        array = ctypes.c_int32 * BANK_WORDS
        column, value, vector, rowptr = [array(*bank[1:], 0) for bank in banks[:4]]
        result = array(*banks[4][1:], 0)
        spmv(rows, rowptr, column, value, vector, result)
        return [banks[4][0], *(word & WORD_MASK for word in result[:BANK_WORDS-1])]


def input_contract(inputs):
    banks = [image_words(inputs / f"udm_mb{k}_init.hex", 32) for k in range(6)]
    require(all(bank[0] == bank[-1] == 0 for bank in banks[:4]),
            "input bank padding must be zero")
    require(not any(banks[4]), "output bank must start with all zeros")
    rows = ctypes.c_int32(banks[5][0]).value
    require(rows <= 1021, "row count exceeds the CSR bank layout")
    pointers = banks[3][1:max(rows, 0)+2] if rows > 0 else []
    require(all(0 <= lo <= hi <= 1022 for lo, hi in zip(pointers, pointers[1:])),
            "rowptr outside legal monotonic CSR range")
    if pointers:
        require(all(0 <= col < 1022 for col in banks[0][pointers[0]+1:pointers[-1]+1]),
                "column index outside the x bank layout")
    return banks, rows, pointers


def pc_is(trace, cycle, pc, label):
    require(0 <= cycle < len(trace) and trace[cycle][0] == pc,
            f"{label}: missing PC{pc} at C{cycle}")


def check_pair_capture(trace, cycle, x_gpr, val_gpr, label):
    require(0 <= cycle < len(trace), f"{label}: capture outside Native trace")
    _, word = trace[cycle]
    require(word >> 63 == 1 and (word >> 24) & 7 == x_gpr and (word >> 33) & 7 == val_gpr,
            f"{label}: both input words must enter the same A/B slot at C{cycle}")


def registers(trace, destination):
    return [(cycle, (word >> 37) & 31, word & WORD_MASK)
            for cycle, (_, word) in enumerate(trace)
            if word >> 63 == 0 and (word >> 32) & 31 == destination]


def check_work(inputs, out, banks, rows, pointers, result):
    _, controller = read_program("uctl", inputs, out)
    ends = [cycle for cycle, (_, word) in enumerate(controller) if word == SIMEND]
    require(len(ends) == 1 and all(word == PARK for _, word in controller[ends[0]+1:]),
            "UCTL must execute one SIMEND and park")
    image, dsw = read_program("dsw", inputs, out)
    route_word = sum((word & WORD_MASK) << (32*index) for index, word in enumerate(image[:14]))
    routes = sum((di+1) << (6*do) for do, di in ROUTES.items())
    require(route_word == routes and all(word >> 32 == 0x10+index
                for index, word in enumerate(image[:14]))
            and image[14] == PARK and all(pc == 14 for pc, _ in dsw[14:]),
            "unexpected route or DSW reconfiguration")

    m4 = read_program("upu4", inputs, out)[1]
    m5 = read_program("upu5", inputs, out)[1]
    m6 = read_program("upu6", inputs, out)[1]
    for core, trace in ((4, m4), (5, m5), (6, m6)):
        require(len(trace) == len(controller), f"M{core}: incomplete Native trace")
        exact(f"M{core} ALU mode", [(src, word) for _, src, word in registers(trace, 15)], [(0, 0)])

    actual = read_ports(out, len(controller)-1)
    require(actual["di8"], "no description read")
    first = actual["di8"][0][0]
    frame = first-18
    for trace in (m4, m5, m6):
        pc_is(trace, frame, 2, "same UCTL start")
    expected = {name: [] for name in PORTS}

    def read_p0(cycle, address, value):
        expected["di8"].append((cycle, address))
        expected["di20"].append((cycle+2, value))

    terms = pointers[-1]-pointers[0] if pointers else 0
    frame_span = 48*max(rows, 0)+2*terms
    for_run = {core: [(frame+100, 0, START_ROWS)] if rows > 0 else []
               for core in (4, 5, 6)}
    read_p0(first, NROWS, banks[5][0])
    expected["di11"].append((frame+46, frame_span))
    if rows > 0:
        read_p0(frame+29, ROWPTR+1, pointers[0])
        read_p0(frame+30, ROWPTR+rows+1, pointers[-1])

    row_start = frame+104
    row_checks = []
    for i, (start, stop) in enumerate(zip(pointers, pointers[1:])):
        length = stop-start
        read_p0(row_start+4, ROWPTR+i+1, start)
        read_p0(row_start+5, ROWPTR+i+2, stop)
        expected["di11"].append((row_start+18, length))
        if length:
            for core, offset in ((4, 20), (5, 27), (6, 34)):
                for_run[core].append((row_start+offset, 0, START_TERMS))
        prefix = 0
        for j, k in enumerate(range(start, stop)):
            cycle = row_start+26+2*j
            col, val = banks[0][k+1], banks[1][k+1]
            x = banks[2][col+1]
            prefix = (prefix + val*x) & WORD_MASK
            read_p0(cycle, COL_VAL+k+1, col)
            expected["di21"].append((cycle+2, val))
            expected["di10"].append((cycle+7, X+col+1))
            expected["di22"].append((cycle+9, x))
            expected["di11"].append((cycle+8, val))
            expected["di13"].append((cycle+14, prefix))
            x_slot = 2 if j % 2 == 0 else 4
            label = f"row {i} k={k}"
            pc_is(m4, cycle-2, 130, label)
            pc_is(m4, cycle-1, 132 if j+1 == length else 131, f"{label} M4 carry")
            pc_is(m5, cycle+5, 137 + j%2*2, label)
            coeff_pc = (141 if j % 2 == 0 else 142) if j+1 == length else 138 + j%2*2
            pc_is(m5, cycle+6, coeff_pc, f"{label} M5 carry")
            check_pair_capture(m5, cycle+4, x_slot, x_slot+1, f"{label} col/val")
            check_pair_capture(m6, cycle+11, x_slot, x_slot+1, f"{label} x/val")
            pc_is(m6, cycle+12, 144 + j%2*2, label)
            pc_is(m6, cycle+13, 148 if j+1 == length else 145 + j%2*2, f"{label} M6 carry")
            mac = m6[cycle+12][1]
            require((mac >> 36) & 63 == 0x1A and (mac & 0x1FF) == (x_slot | ((x_slot+1) << 3))
                    and (mac >> 18) & 7 == 0, f"{label}: incorrect MAC sources or destination")
        require(prefix == result[i+1], f"row {i}: prefix calculation differs from clean C")
        write = row_start+43+2*length
        expected["di9"].append((write, Y+i+1))
        expected["di12"].append((write, result[i+1]))
        row_checks.append((length, write+1))
        final = i+1 == rows
        for trace, pc, end_pc in ((m4, 155, 240), (m5, 158, 266), (m6, 157, 240)):
            pc_is(trace, write+3, pc, f"row {i} CNT1 test")
            pc_is(trace, write+4, end_pc if final else pc+1, f"row {i} CNT1 exit")
        row_start += 48+2*length

    for core, trace in ((4, m4), (5, m5), (6, m6)):
        exact(f"M{core} hardware counter starts", registers(trace, 2), for_run[core])
    last_commit = row_checks[-1][1] if row_checks else first+2
    last_park = max(1 + max(t for t, (_, word) in enumerate(trace) if word != PARK)
                    for trace in (m4, m5, m6))
    require(16 <= ends[0] - max(last_commit, last_park) <= 32, "SIMEND drain after final core park")
    expected["do26"] = expected["di8"]
    expected["do32"] = expected["di10"]
    for port in PORTS:
        exact(f"DSW {port}", actual[port], expected[port])

    intervals = []
    coeff_ticks = [cycle for cycle, _ in actual["di21"]]
    at = 0
    for length, _ in row_checks:
        ticks = coeff_ticks[at:at+length]
        intervals.extend(next_tick-tick for tick, next_tick in zip(ticks, ticks[1:]))
        at += length
    ii = max(intervals) if intervals else None
    span = row_checks[-1][1]-first if row_checks else None
    print(f"nrows={rows} start={pointers[0] if pointers else 'NA'} nnz={terms} "
          f"first_MRA=C{first} row_lengths={[n for n, _ in row_checks]} "
          f"commits={[c for _, c in row_checks]} e2e={span} row_II={ii}")
    print(f"p0_business_reads={len(actual['di8'])} "
          f"col_val_pairs={terms}/{terms} x_gathers={terms}/{terms} prefixes={terms}/{terms} "
          f"row_writes={max(rows, 0)}/{max(rows, 0)} extra_beats=0 missing_beats=0")
    print(f"SIMEND=C{ends[0]}")
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print("alu count       : 5 (3 Medm, 6 physical lanes; 1 MAC, 4 address/control/transfer)")
    print(f"input num       : {terms}")
    print(f"net throughput  : {f'{ii} cyc/product' if ii is not None else 'N/A'} (within one row)")
    print(f"per-alu ii      : {f'{ii * 5:.4g} alu*cyc/product' if ii is not None else 'N/A'}")
    print(f"e2e delay       : {f'{span} cyc' if span is not None else 'N/A'} (descriptor MRA to last y commit)")
    print(f"e2e throughput  : {f'{span / terms:.4g} cyc/product' if (span is not None and terms > 0) else 'N/A'}")
    print("=== SUMMARY ===")
    print(f"bit_match       : {max(rows, 0)}")
    print("bit_mismatch    : 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd(),
                        help="root containing run/in and run/out, including an archived run")
    parser.add_argument("--model-log", type=Path, help="console output of direct model replay")
    args = parser.parse_args()
    inputs = args.root / "run/in"
    out = args.root / "run/out"
    try:
        console = args.model_log or Path(os.getenv("PUT_CASE_LOG", out / "run_sim.log"))
        model_completed(console, args.model_log is None)
        banks, rows, pointers = input_contract(inputs)
        reference = Path(__file__).resolve().with_name(f"{CASE}.c")
        result = clean_c(reference, banks, rows)
        check_work(inputs, out, banks, rows, pointers, result)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"{CASE}: {exc}")
        print("RESULT          : FAIL")
        return 1
    print("RESULT          : PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
