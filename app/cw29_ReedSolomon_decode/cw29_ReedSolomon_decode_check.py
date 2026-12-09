#!/usr/bin/env python3
"""Check RS(15,11) in-place decode against clean C and independent UDM reads."""
# 修订 2026-11-30，Codex：性能段输出 uint8 主精度和 Medm/UPT0 部署。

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


CASE = "cw29_ReedSolomon_decode"
CODE_BASE, TERM_BASE, DIV_BASE, MUL_BASE, STATUS_ADDR = 0x410, 0x810, 0x1000, 0x1100, 0x2010
SYMBOLS = 15
WORD_MASK = 0xFFFFFFFF
II_BOUND = 2
START_PULSE = 0x5501
SIMEND = 0x1EF00000000
PARK = 0x8A00FFFFFFFC0000
VERIFIED_DO = (0, 26, 32, 38)
ROUTES = {0: 24, 8: 20, 10: 21, 12: 10, 13: 22, 14: 13,
          26: 0, 29: 9, 32: 12, 33: 14, 34: 15, 38: 1}
CLEAN = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 8, 4, 6, 9)


@dataclass(frozen=True)
class Fixture:
    name: str
    status: int | None
    flips: tuple[tuple[int, int], ...] = ()
    all_zero: bool = False
    upper_bytes: bool = False


FIXTURES = (
    Fixture("default", 1, ((9, 11),)),
    Fixture("clean", 0),
    Fixture("zero-codeword", 0, all_zero=True),
    Fixture("first-position", 1, ((0, 1),)),
    Fixture("last-position", 1, ((14, 15),)),
    Fixture("double-S2-reject", -1, ((2, 5), (9, 11))),
    Fixture("zero-S0", -1, ((0, 2), (1, 1))),
    Fixture("zero-S1", -1, ((0, 4), (1, 1))),
    Fixture("triple-S3-reject", -1, ((0, 1), (1, 1), (2, 2))),
    Fixture("four-errors-other-codeword", 1, ((0, 7), (1, 8), (2, 12), (3, 13))),
    Fixture("other-valid-codeword", 0, ((0, 7), (1, 8), (2, 12), (3, 13), (4, 1))),
    Fixture("upper-bytes", 1, ((9, 11),), upper_bytes=True),
    Fixture("no-frame", None),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        for index, (got, want) in enumerate(zip(actual, expected)):
            if got != want:
                raise ValueError(f"{label}: item {index} got {got!r}, expected {want!r}")
        raise ValueError(f"{label}: got {len(actual)} items, expected {len(expected)}")
    raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def image(path, bits):
    words = [int(word, 16) for word in path.read_text(encoding="ascii").split()]
    require(len(words) == 1024 and all(0 <= word < 1 << bits for word in words),
            f"{path.name}: expected 1024 words of {bits} bits")
    return words


def gf_mul(a, b):
    result = 0
    for bit in range(4):
        if b & (1 << bit):
            result ^= a
        a <<= 1
        if a & 16:
            a ^= 0x13
    return result


def gf_tables():
    powers = [1]
    for _ in range(1, SYMBOLS):
        powers.append(gf_mul(powers[-1], 2))
    logs = {value: j for j, value in enumerate(powers)}
    terms = [
        sum(gf_mul(value, powers[(j * (r + 1)) % SYMBOLS]) << (8 * r) for r in range(4))
        for j in range(SYMBOLS) for value in range(16)
    ]
    div = [
        (logs.get(b, 255) << 8) | (gf_mul(a, powers[(-logs[b]) % SYMBOLS]) if b else 0)
        for a in range(16) for b in range(16)
    ]
    mul = [gf_mul(a, b) for a in range(16) for b in range(16)]
    return terms, div, mul


def fixture_inputs(inputs):
    selector = inputs / "cw29_fixture.txt"
    number = int(selector.read_text(encoding="ascii").strip()) if selector.exists() else 0
    require(0 <= number < len(FIXTURES), f"invalid fixture number {number}")
    fixture = FIXTURES[number]
    received = [0] * SYMBOLS if fixture.all_zero else list(CLEAN)
    for position, magnitude in fixture.flips:
        received[position] ^= magnitude
    if fixture.upper_bytes:
        received = [value | 0xA5A50000 | (j << 8) for j, value in enumerate(received)]

    expected_code_bank = [0] * 1024
    if fixture.status is not None:
        expected_code_bank[16:31] = received
    terms, div, mul = gf_tables()
    expected_tables = [0] * 16 + terms + [0] * (1024 - 16 - len(terms))
    expected_gf = div + mul + [0] * (1024 - len(div) - len(mul))
    for bank, expected in enumerate((expected_code_bank, expected_tables,
                                     expected_gf, [0] * 1024)):
        exact(f"initial MB{bank}", image(inputs / f"udm_mb{bank}_init.hex", 32), expected)
    return fixture, received, terms, div, mul


def reference_decode(source, received):
    with tempfile.TemporaryDirectory(prefix="codex_cw29_ref_") as directory:
        library_path = Path(directory) / "reference.so"
        subprocess.run(
            ["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-DCASE_NO_MAIN", "-fPIC", "-shared", str(source), "-o", str(library_path)],
            check=True, capture_output=True, text=True,
        )
        decode = ctypes.CDLL(str(library_path)).ReedSolomon_decode
        decode.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        decode.restype = ctypes.c_int32
        data = (ctypes.c_uint8 * SYMBOLS)(*(value & 255 for value in received))
        status = decode(data)
        final_words = [(word & ~255) | low for word, low in zip(received, data)]
    return status, final_words


def read_lanes(path, end):
    rows = []
    columns = None
    last = -1
    with path.open(encoding="ascii") as trace:
        for line in trace:
            if not line.strip():
                continue
            if line.startswith("#"):
                heading = line.lstrip("# ").lower().split()
                if heading in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]):
                    columns = heading
                continue
            fields = line.split()
            require(columns and len(fields) == 4, f"{path.name}: malformed port row")
            record = dict(zip(columns, fields))
            cycle = int(record["cyc"])
            require(cycle == last + 1 and record["vld"] in ("0", "1") and record["rdy"] in ("0", "1"),
                    f"{path.name}: malformed or missing cycle {last + 1}")
            if record["vld"] == "1":
                require(record["rdy"] == "1", f"{path.name}: backpressure at C{cycle}")
                rows.append((cycle, int(record["data"], 16)))
            last = cycle
    require(last >= end, f"{path.name}: trace ends before SIMEND")
    require(all(cycle < end for cycle, _ in rows), f"{path.name}: valid at or after SIMEND")
    return rows


def program_trace(path, image_words, used, dp_words=None, dp_used=None):
    rows = []
    heavy = dp_words is not None
    with path.open(encoding="ascii") as trace:
        for line in trace:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            require(len(fields) == (5 if heavy else 3), f"{path.name}: malformed instruction row")
            cycle, pc, word = int(fields[0]), int(fields[1]), int(fields[2], 16)
            require(cycle == len(rows) and 0 <= pc < used and word == image_words[pc],
                    f"{path.name}: instruction trace mismatch at C{cycle}")
            if heavy:
                dpc, dword = int(fields[3]), int(fields[4], 16)
                require(0 <= dpc < dp_used and dword == dp_words[dpc],
                        f"{path.name}: DP image/PC mismatch at C{cycle}")
                rows.append((pc, word, dpc, dword))
            else:
                rows.append((pc, word))
    require(rows, f"{path.name}: empty instruction trace")
    return rows


def effective_words(program):
    used = max((pc + 1 for pc, word in enumerate(program) if word), default=0)
    require(used > 0, "empty active IRAM")
    return used


def verify_control(inputs, out, active):
    heavy_cp = image(inputs / "upu0_cp_iram_init.hex", 32)
    heavy_dp = image(inputs / "upu0_dp_iram_init.hex", 76)
    cp_used, dp_used = effective_words(heavy_cp), effective_words(heavy_dp)
    heavy_targets = []
    for word in heavy_cp[:cp_used]:
        dp = word & (0xFFF if word >> 31 else 0x3FF)
        require(dp < dp_used, f"Heavy DP address outside image: {dp}")
        if word >> 31 and ((word >> 25) & 7 == 0 or (word >> 22) & 7 == 0):
            heavy_targets.append((word >> 12) & 1023)
    require(all(target < cp_used for target in heavy_targets), "Heavy CP address outside image")
    heavy = program_trace(out / "upu0_inst.log", heavy_cp, cp_used, heavy_dp, dp_used)
    print(f"upu0 CP={cp_used}/1024 DP={dp_used}/1024 absolute={sorted(set(heavy_targets))}")

    traces = {}
    for unit in ("upu4", "upu5", "upu6", "upu7", "dsw", "uctl"):
        suffix = "_cp" if unit.startswith("upu") else ""
        program = image(inputs / f"{unit}{suffix}_iram_init.hex", 64)
        used = effective_words(program)
        absolute, relative = set(), set()
        for pc, word in enumerate(program[:used]):
            if word >> 63:
                value = (word >> 48) & 511
                condition = (word >> 61) & 1
                if (word >> 59) & 3 == 2:
                    (relative if condition else absolute).add(pc + value if condition else value)
                if condition and (word >> 57) & 3 == 2:
                    absolute.add(value)
        require(all(target < used for target in absolute | relative), f"{unit}: jump outside IRAM")
        require(all(target <= 511 for target in absolute), f"{unit}: absolute target above 511")
        trace = program_trace(out / f"{unit}_inst.log", program, used)
        traces[unit] = trace
        print(f"{unit} IRAM={used}/1024 absolute={sorted(absolute)} relative={sorted(relative)}")
        if unit == "dsw":
            exact("DSW route bits", sum((word & WORD_MASK) << (32 * i)
                                        for i, word in enumerate(program[:14])),
                  sum((di + 1) << (6 * do) for do, di in ROUTES.items()))
            exact("DSW programming destinations", [word >> 32 for word in program[:14]], list(range(16, 30)))
            require(used == 15 and all(pc == 14 and word == PARK for pc, word in trace[14:]),
                    "DSW did not hold the static route")
        if unit.startswith("upu"):
            modes = [word & WORD_MASK for _, word in trace if word >> 32 == 15]
            exact(f"{unit} integer mode written once at most", modes, [0] if active else [])

    uctl = traces["uctl"]
    ends = [cycle for cycle, (_, word) in enumerate(uctl) if word == SIMEND]
    require(len(ends) == 1, "expected exactly one UPT0 SIMEND")
    end = ends[0]
    for upt in (1, 2, 3):
        aux = out / f"upt{upt}_uctl_inst.log"
        require(not any(len(row) == 3 and row[2] == f"{SIMEND:016x}"
                        for row in (line.split() for line in aux.read_text(encoding="ascii").splitlines())),
                f"unexpected SIMEND in UPT{upt}")
    require(all(word == PARK for _, word in uctl[end + 1:]), "UCTL did not park after SIMEND")

    starts = [(cycle, word & WORD_MASK) for cycle, (_, word) in enumerate(uctl)
              if word >> 32 == 0x15]
    exact("UCTL frame pulse and clear", starts,
          [(32, START_PULSE if active else 0), (33, 0)])
    require(len(heavy) > end and all(len(trace) > end for trace in traces.values()),
            "incomplete UPU/UCTL control traces")
    for unit in ("upu4", "upu5", "upu6", "upu7"):
        trace = traces[unit]
        if active:
            require(trace[end][1] == PARK and any(pc == 2 for pc, _ in trace),
                    f"{unit}: entry or terminal parking missing")
        else:
            require(all(pc == 1 for pc, _ in trace[1:]), f"{unit}: left ID wait with no frame")
    if active:
        require(heavy[end][0] == cp_used - 1 and heavy[end][2] == 0,
                "Heavy did not close both address ports")
    else:
        require(all(row[0] == 1 and row[2] == 0 for row in heavy[1:]),
                "Heavy left ID wait with no frame")
    traces['upu0'] = heavy
    return traces, end


def run_binding(path):
    text = path.read_text(encoding="utf-8")
    for pattern in (rf"^-case\s*:\s*{CASE}\s*$", r"^-simulator\s*:\s*verilator\b", r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$"):
        require(re.search(pattern, text, re.M), f"formal runner/model binding missing: {pattern}")
    recorded_root = re.search(r"^root[ \t]*:[ \t]*(/[^\n]+)$", text, re.M)
    if recorded_root:
        model = re.escape(str(Path(recorded_root.group(1).strip()) / "upc_noVCD.vrl"))
        require(re.search(rf"^\+ {model}[ \t]*$", text, re.M), "wrong executed Verilator image")
    else:
        require(re.search(r"upc_rls(?:_nw)?\.vrl", text), "missing WSL run root")
    exact("testbench finish count", len(re.findall(r"^>> Simulation End\s*$", text, re.M)), 1)
    require(not re.search(r"^%Error|^.*Simulation Timeout|^Assertion failed", text, re.I | re.M),
            "simulator error or timeout")


def cycles(events):
    return [cycle for cycle, _ in events]


def values(events):
    return [value for _, value in events]


def gf_requests(s, div, mul, code, origin):
    s0, s1, s2, s3 = ((s >> (8 * r)) & 255 for r in range(4))
    if not (s0 and s1):
        return []
    requests = [(origin + 70, DIV_BASE + 16 * s1 + s0, div[16 * s1 + s0])]
    x = requests[-1][2] & 255
    requests.append((origin + 89, MUL_BASE + 16 * s1 + x, mul[16 * s1 + x]))
    if requests[-1][2] != s2:
        return requests
    requests.append((origin + 104, MUL_BASE + 16 * s2 + x, mul[16 * s2 + x]))
    if requests[-1][2] != s3:
        return requests
    requests.append((origin + 123, DIV_BASE + 16 * s0 + x, div[16 * s0 + x]))
    position = requests[-1][2] >> 8
    require(0 <= position < SYMBOLS, "invalid GF log position")
    requests.append((origin + 152, CODE_BASE + position, code[position]))
    return requests


def read_ports(out, end):
    ports = {di: read_lanes(out / f"dsw_di{di}.log", end) for di in range(38)}
    for do in VERIFIED_DO:
        require((out / f"dsw_do{do}.log").is_file(), f"missing DO{do} monitor")
    for path in sorted(out.glob("dsw_do*.log")):
        do = int(path.stem.removeprefix("dsw_do"))
        di = ROUTES.get(do)
        exact(f"DSW DO{do}", read_lanes(path, end), ports[di] if di is not None else [])
    for di, events in ports.items():
        if di not in ROUTES.values() and di not in (8, 11):
            exact(f"unused DSW DI{di}", events, [])
    # The unused copies have no DSW destination. Verify that they carry only the
    # selected ALU value and cannot select, write, or read a UDM bank.
    exact("unrouted M4.TX0", ports[8], ports[9])
    exact("unrouted M5.TX1", ports[11], ports[10])
    return ports


def verify_frame(ports, traces, end, fixture, code, ref, terms, div, mul):
    status, decoded = ref
    exact(f"{fixture.name} C status", status, fixture.status)
    changed = [j for j in range(SYMBOLS) if decoded[j] != code[j]]
    exact("original C changed-symbol count", len(changed), int(status == 1))

    p0, p1, p2 = (ports[di] for di in (0, 9, 12))
    exact("p0 initial code addresses", values(p0), [CODE_BASE + j for j in range(SYMBOLS)])
    start = p0[0][0]
    exact("p0 real code returns", ports[20], [(cycle + 2, word) for (cycle, _), word in zip(p0, code)])
    exact("p1 dynamic term addresses", values(p1),
          [TERM_BASE + 16 * j + (word & 255) for j, word in enumerate(code)])
    exact("p1 issue phase", cycles(p1), [cycle + 8 for cycle, _ in p0])
    contributions = [terms[address - TERM_BASE] for address in values(p1)]
    exact("p1 term returns", ports[21], [(cycle + 2, term) for (cycle, _), term in zip(p1, contributions)])

    packed = 0
    for term in contributions:
        packed ^= term
    xor_cycles = [cycle for cycle, (_, word) in enumerate(traces["upu5"])
                  if word >> 63 and ((word >> 36) & 63) == 0x0B]
    exact("M5 XOR issue slots", xor_cycles, [cycle + 5 for cycle, _ in p1])
    exact("M5 syndrome handoff", ports[10], [(xor_cycles[-1] + 3, packed)])

    queries = gf_requests(packed, div, mul, code, start)
    exact("p2 GF and old-symbol addresses", p2, [(cycle, addr) for cycle, addr, _ in queries])
    exact("p2 GF and old-symbol returns", ports[22], [(cycle + 2, data) for cycle, _, data in queries])

    correction = [(CODE_BASE + j, decoded[j]) for j in changed]
    expected_record = [status & WORD_MASK, *(correction[0] if correction else (0, 0))]
    exact("M6 to M7 ret/address/data", ports[13],
          [(start + slot, word) for slot, word in zip((167, 171, 175), expected_record)])
    write_addrs, write_data = ports[14], ports[15]
    exact("p3 write pairs on the same cycle", cycles(write_addrs), cycles(write_data))
    jobs = correction + [(STATUS_ADDR, status & WORD_MASK)]
    exact("p3 addresses and write data vs original C", list(zip(values(write_addrs), values(write_data))), jobs)
    require(not correction or write_addrs[-1][0] > write_addrs[0][0] + 1,
            "returned before correction commit")

    exact("inactive p4 MRA", ports[1], [])
    exact("inactive p4 MRD", ports[24], [])
    commit = write_addrs[-1][0] + 1
    parks = []
    for core in ("upu0", "upu4", "upu5", "upu6", "upu7"):
        trace = traces[core]
        parks.append(1 + max(t for t, row in enumerate(trace) if row != trace[-1]))
    require(16 <= end - max(commit, *parks) <= 32, "SIMEND drain after final commit and park")

    intervals = [right - left for left, right in zip(cycles(p0), cycles(p0)[1:])]
    ii = max(intervals)
    require(ii > 0 and len(set(intervals)) == 1 and ii <= 2 * II_BOUND,
            f"steady symbol II outside the FIFO/bottleneck schedule: {intervals}")
    delay = commit - start
    print(f"fixture={fixture.name} ret={status} symbols={SYMBOLS} GF/old reads={len(queries)} "
          f"writes={len(jobs)}/{len(jobs)} extra_beats=0 missing_beats=0")
    print(f"p0/term/XOR II={ii} cycles/symbol (bound={II_BOUND}); first=C{start} "
          f"status_pair=C{write_addrs[-1][0]} SRAM=C{commit} (pair+1) "
          f"SIMEND=C{end}")
    repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
    sys.path.insert(0, str(repo / "run/scripts/utilities"))
    from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
    cu = detect_used_compute_units(repo)
    print(f"=== PERFORMANCE ({CASE} {fixture.name}) ===")
    print("dtype          : uint8")
    print("core           : Medm/UPT0")
    print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
    print(f"input num      : {SYMBOLS}")
    print(f"net throughput : {ii} cyc/result")
    print(f"per-alu ii     : {format_per_alu_ii(ii, cu['alu_count'], 'cyc/result')}")
    print(f"e2e start      : cyc={start}")
    print(f"e2e end        : cyc={commit} (inferred SRAM commit)")
    print(f"e2e delay      : {delay} cyc")
    print(f"e2e throughput : {delay / SYMBOLS:.4g} cyc/input")
    print("=== SUMMARY ===")
    print(f"bit_match      : {len(jobs)}")
    print("bit_mismatch   : 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    try:
        root = args.directory.resolve() if args.directory else next(
            parent for parent in here.parents if (parent / "run_all.py").is_file()
        )
        inputs, out = root / "run/in", root / "run/out"
        log = out / "run_sim.log" if args.directory else Path(os.environ.get("PUT_CASE_LOG", out / "run_sim.log"))
        run_binding(log)
        fixture, code, terms, div, mul = fixture_inputs(inputs)
        active = fixture.status is not None
        traces, end = verify_control(inputs, out, active)
        ports = read_ports(out, end)
        if active:
            ref = reference_decode(here / "29_ReedSolomon_decode.c", code)
            verify_frame(ports, traces, end, fixture, code, ref, terms, div, mul)
        else:
            require(not any(ports.values()), "business or internal traffic with no frame")
            print(f"fixture={fixture.name} read/write=0/0 startup closed; SIMEND=C{end}")
        print("RESULT        : PASS")
        return 0
    except (ValueError, OSError, StopIteration, subprocess.CalledProcessError) as exc:
        print(f"{CASE}: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            print(exc.stderr, file=sys.stderr)
        print("RESULT        : FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
