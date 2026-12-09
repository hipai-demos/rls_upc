#!/usr/bin/env python3
"""Validate the formal UDM and program traces against the unmodified int32 C."""
# 修订 2026-11-30，Codex：性能段输出 int32 主精度和 Mixed/UPT0 部署。

import argparse
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import tempfile

CASE_ID = "cw25_rleEncode"
BANK_WORDS = 1024
MASK32 = 0xFFFFFFFF
GUARD = 0x5AA55AA5
X_FIRST = 0x401
Y_FIRST = 0x801
RET_ADDR = 0x1001
LENGTHS = (32, 8, 0, -(1 << 31), 1, 2, 4, 255, 256, 260, 256, 511)
ROUTES = {26: 8, 10: 20, 0: 10, 1: 11, 27: 0, 28: 1, 32: 12, 38: 13}
SIMEND = 0x1EF00000000
INPUT_II = 4
READ_PHASE = 40


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label}[{index}]: {got!r}, expected {want!r} "
                             f"(counts {len(actual)}/{len(expected)})")
    raise ValueError(f"{label}: counts {len(actual)}/{len(expected)}")


def hex_words(path, bits):
    tokens = path.read_text(encoding="ascii").split()
    require(len(tokens) == BANK_WORDS, f"{path.name}: expected {BANK_WORDS} words")
    result = []
    for index, token in enumerate(tokens):
        require(re.fullmatch(r"[0-9a-fA-F]+", token), f"{path.name}[{index}]: bad hex")
        value = int(token, 16)
        require(value < 1 << bits, f"{path.name}[{index}]: exceeds {bits} bits")
        result.append(value)
    return result


def fixture_words(fixture, n):
    pattern = [-5, -5, -5, 0, 7, 7, -5, -5]
    if fixture in (0, 1):
        values = pattern * (n // len(pattern))
    elif fixture in (2, 3):
        values = []
    elif fixture == 4:
        values = [-(1 << 31)]
    elif fixture == 5:
        values = [0, 0]
    elif fixture == 6:
        values = [-(1 << 31), (1 << 31) - 1, 0, GUARD]
    elif fixture == 10:
        values = [42] * 255 + [-7]
    elif fixture == 11:
        values = list(range(-255, 256))
    else:
        values = [42] * n
    return [value & MASK32 for value in values]


def fixture_input(images):
    bank = hex_words(images / "udm_mb0_init.hex", 32)
    n = ctypes.c_int32(bank[-2]).value
    fixture = bank[-1]
    require(0 <= fixture < len(LENGTHS) and LENGTHS[fixture] == n,
            f"unknown fixture {fixture}, n={n}")
    active = max(0, n)
    values = bank[1:1 + active]
    exact("fixture input", values, fixture_words(fixture, n))
    exact("input zero padding", bank[:1] + bank[active + 1:-2], [0] * (1022 - active))
    return fixture, n, values


def c_reference(values, n):
    reference = Path(__file__).with_name(f"{CASE_ID}.c")
    with tempfile.TemporaryDirectory(prefix="codex_cw25_reference_") as temporary:
        library = Path(temporary) / "rle_reference.so"
        subprocess.run(
            ["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-DCASE_NO_MAIN", "-shared", "-fPIC", str(reference), "-o", str(library)],
            check=True,
        )
        function = ctypes.CDLL(str(library)).rleEncode
        pointer = ctypes.POINTER(ctypes.c_int32)
        function.argtypes = (pointer, ctypes.c_int32, pointer)
        function.restype = ctypes.c_int32
        # Include an independent host-side bounds check on the clean-C reference.
        output_type = ctypes.c_int32 * BANK_WORDS
        output = output_type(*([GUARD] * BANK_WORDS))
        output_start = ctypes.cast(ctypes.byref(output, ctypes.sizeof(ctypes.c_int32)), pointer)
        inputs = (ctypes.c_int32 * len(values))(*values) if values else None
        pairs = function(inputs, n, output_start)
        require(0 <= pairs <= max(0, n), f"C returned an invalid pair count {pairs}")
        words = [word & MASK32 for word in output[1:1 + 2*pairs]]
        owned = words[1::2]
        require(all(1 <= count <= 255 for count in owned) and sum(owned) == max(0, n),
                "C reference has invalid run lengths")
        exact("C reference guards", output[:1] + output[1 + 2*pairs:],
              [GUARD] * (BANK_WORDS - 2*pairs))
        return pairs, words


def port_events(path, last_control_cycle):
    events = []
    last = -1
    columns = None
    with path.open(encoding="ascii") as handle:
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            if line.startswith("#"):
                header = line.lstrip("# ").lower().split()
                if header in (["cyc", "data", "vld", "rdy"], ["cyc", "vld", "data", "rdy"]):
                    columns = header
                continue
            require(columns is not None and len(fields) == 4, f"{path.name}: invalid port row")
            row = dict(zip(columns, fields))
            cycle = int(row["cyc"])
            require(cycle == last + 1 and row["vld"] in ("0", "1")
                    and row["rdy"] in ("0", "1"), f"{path.name}: C{cycle} invalid or missing row")
            last = cycle
            if row["vld"] == "1":
                require(row["rdy"] == "1", f"{path.name}: C{cycle} valid without ready")
                value = int(row["data"], 16)
                require(0 <= value <= MASK32, f"{path.name}: C{cycle} non-word data")
                events.append((cycle, value))
    require(last >= last_control_cycle, f"{path.name}: trace truncated at C{last}")
    return events


def instructions(path, dp_image=None):
    trace = []
    dp_trace = []
    dp_used = extent(dp_image) if dp_image is not None else 0
    with path.open(encoding="ascii") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            require(len(fields) == (5 if dp_image is not None else 3),
                    f"{path.name}: invalid instruction row")
            cycle, pc, word = fields[:3]
            require(int(cycle) == len(trace), f"{path.name}: missing instruction sample")
            trace.append((int(pc), int(word, 16)))
            if dp_image is not None:
                dp_pc, dp_word = int(fields[3]), int(fields[4], 16)
                require(0 <= dp_pc < dp_used and dp_image[dp_pc] == dp_word,
                        f"{path.name}: C{cycle} wrong H0 DP instruction")
                dp_trace.append(dp_pc)
    require(trace, f"{path.name}: empty instruction trace")
    return trace, dp_trace


def extent(image):
    return max((pc + 1 for pc, word in enumerate(image) if word), default=0)


def native_targets(image, used):
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not word >> 63:
            continue
        conditional = (word >> 61) & 1
        immediate = (word >> 48) & 511
        if (word >> 59) & 3 == 2:
            targets.add(pc + immediate if conditional else immediate)
        if conditional and (word >> 57) & 3 == 2:
            targets.add(immediate)
    return sorted(targets)


def heavy_targets(image, used, dp_used):
    targets = set()
    for pc, word in enumerate(image[:used]):
        require((word & 1023) < dp_used, f"H0 CP{pc}: DP target outside image")
        if not word >> 31:
            continue
        mode = (word >> 28) & 3
        value = (word >> 12) & 1023
        selectors = [(word >> 22) & 7, (word >> 25) & 7]
        for selector in selectors[mode:mode+1] if mode < 2 else selectors:
            if selector == 0:
                targets.add(value)
            elif selector == 1:
                targets.add(pc + value)
    return sorted(targets)


@dataclass
class Capture:
    traces: dict
    start: int
    end: int
    last: int


def check_programs(images, out, n):
    traces = {}
    dp_image = hex_words(images / "upu0_dp_iram_init.hex", 76)
    dp_used = extent(dp_image)
    require(0 < dp_used <= 48, f"H0 DP extent {dp_used}")
    print(f"IRAM upu0_dp words={dp_used}/1024")
    for engine, unit, width, limit in (
        ("uctl", "uctl", 64, 48), ("dsw", "dsw", 64, 19),
        ("upu0", "upu0_cp", 32, 112), ("upu4", "upu4_cp", 64, 80),
        ("upu5", "upu5_cp", 64, 128), ("upu6", "upu6_cp", 64, 1),
    ):
        image = hex_words(images / f"{unit}_iram_init.hex", width)
        used = extent(image)
        require(0 < used <= limit, f"{unit}: wrong image extent {used}/{limit}")
        targets = (heavy_targets(image, used, dp_used) if engine == "upu0"
                   else native_targets(image, used))
        require(all(0 <= target < used for target in targets), f"{unit}: out-of-image jump")
        if engine != "upu0":
            require(all(target <= 511 for target in targets), f"{unit}: target above 511")
        trace, dp_trace = instructions(out / f"{engine}_inst.log",
                                        dp_image if engine == "upu0" else None)
        require(all(0 <= pc < used and image[pc] == word for pc, word in trace),
                f"{unit}: executed word differs from assembled image")
        traces[engine] = trace
        if dp_trace:
            traces["upu0_dp"] = dp_trace
        print(f"IRAM {unit} words={used}/1024 direct_targets={targets}")
        if engine == "dsw":
            route_words = image[4:18]
            exact("DSW config order", [word >> 32 for word in route_words], list(range(16, 30)))
            route_value = sum((word & MASK32) << (32*i) for i, word in enumerate(route_words))
            wanted = sum((source + 1) << (6*dest) for dest, source in ROUTES.items())
            park_cycles = [cycle for cycle, (pc, _) in enumerate(trace) if pc == 18]
            require(route_value == wanted and park_cycles
                    and all(pc == 18 for pc, _ in trace[park_cycles[0]:]),
                    "DSW static route or final park differs")
    ctl = traces["uctl"]
    starts = [(cycle, word & MASK32) for cycle, (_, word) in enumerate(ctl)
              if word >> 32 == 0x15 and word & MASK32]
    require(len(starts) == 1 and starts[0][1] == (0x0501 if n > 0 else 0x0001),
            "wrong or repeated UCTL start")
    ends = [cycle for cycle, (_, word) in enumerate(ctl) if word == SIMEND]
    require(len(ends) == 1 and all(pc == 29 for pc, _ in ctl[ends[0]+1:]),
            "UCTL must execute one SIMEND then park")
    exact("M6 inactive park", [word for _, word in traces['upu6']],
          [0x8800FFFFFFF7FFFF] * len(traces['upu6']))
    return Capture(traces, starts[0][0], ends[0], len(ctl) - 1)


def times(events):
    return [cycle for cycle, _ in events]


def data(events):
    return [value for _, value in events]


def check_traffic(images, out, n, values, pairs, expected, capture):
    def di(port):
        return port_events(out / f"dsw_di{port}.log", capture.last)

    def do(port):
        return port_events(out / f"dsw_do{port}.log", capture.last)

    input_reads = di(8)
    returned = di(20)
    exact("X MRA route", do(26), input_reads)
    exact("X addresses", data(input_reads), list(range(X_FIRST, X_FIRST + len(values))))
    exact("X MRD data", data(returned), values)
    exact("X MRD cycles", times(returned), [cycle + 2 for cycle in times(input_reads)])

    address, payload = do(27), do(28)
    exact("MWA route", address, di(0))
    exact("MWD route", payload, di(1))
    exact("paired write cycles", times(address), times(payload))
    exact("Y and return write addresses", data(address),
          list(range(Y_FIRST, Y_FIRST + 2*pairs)) + [RET_ADDR])
    exact("Y and return bitmatch", data(payload), expected + [pairs])
    # The executed route disconnects every other write destination. The model
    # logs a subset of DOs, including both routed write channels above.
    for port in range(16):
        if port == 1:
            continue
        for channel in (24 + 3*port, 25 + 3*port):
            path = out / f"dsw_do{channel}.log"
            if path.is_file():
                require(not port_events(path, capture.last),
                        f"unexpected write on UDM port {port}")

    return_commit = address[-1][0] + 1
    for port in (12, 13, 22, 24):
        exact(f"inactive DI{port}", di(port), [])
    for port in (32, 38):
        exact(f"inactive DO{port}", do(port), [])
    for bank in (1, 2):
        exact(f"MB{bank} initial zeros", hex_words(images / f"udm_mb{bank}_init.hex", 32), [0] * BANK_WORDS)
    workers = ["upu0"] + (["upu4", "upu5"] if n > 0 else [])
    parks = []
    for core in workers:
        trace = capture.traces[core]
        park = 0x8D800000 if core == "upu0" else 0x8800FFFFFFF7FFFF
        require(trace[-1][1] == park, f"{core}: terminal park missing")
        parks.append(1 + max(t for t, (_, word) in enumerate(trace) if word != park))
    require(16 <= capture.end - max(return_commit, *parks) <= 32, "SIMEND drain after final commit and park")

    check_schedule(n, expected, input_reads, address, di(10), di(11), capture)
    print(f"FRAME n={n} pairs={pairs} write_words={len(address)}")
    print(f"ENDPOINTS start={capture.start} first_mra={input_reads[0][0] if values else '-'} "
          f"first_y_commit={address[0][0]+1 if pairs else '-'} "
          f"last_y_commit={address[-2][0]+1 if pairs else '-'} ret_commit={return_commit} "
          f"SIMEND={capture.end}")


def check_schedule(n, expected, reads, writes, tags, old_values, capture):
    origin = capture.start + READ_PHASE
    required_reads = [origin + INPUT_II*i for i in range(max(0, n))]
    exact("input issue II", times(reads), required_reads)
    m5 = capture.traces["upu5"]
    body = [cycle for cycle, (pc, _) in enumerate(m5) if pc in (64, 80)]
    exact("M5 body II", body, [cycle + 5 for cycle in required_reads[1:]])
    close_at = {}
    consumed = 0
    for value, count in zip(expected[::2], expected[1::2]):
        consumed += count
        close_at[consumed] = (value, count)
    transport = list(range(origin + 7, origin + 4*n + 10)) if n > 0 else []
    exact("tag transport cadence", times(tags), transport)
    exact("value transport cadence", times(old_values), transport)
    by_cycle = dict(tags)
    values_at = dict(old_values)
    for index in range(1, n + 1):
        cycle = origin + 4*index + 9
        if index in close_at:
            value, count = close_at[index]
            require((values_at[cycle], by_cycle[cycle]) == (value, count + 1),
                    f"M5 C{cycle}: wrong closing value or capped count")
        else:
            require(by_cycle[cycle] == 1, f"M5 C{cycle}: spurious run closing tag")
    y_cycles = [origin + 4*index + offset for index in close_at for offset in (18, 19)]
    ret_cycle = origin + (4*n + 26 if n > 0 else 8)
    exact("Y sparse slots, final flush and return slot", times(writes), y_cycles + [ret_cycle])
    release_slots = [(cycle, pc) for cycle, pc in enumerate(capture.traces["upu0_dp"])
                     if pc in (12, 13, 18)]
    planned_slots = [(cycle - 2, 12 + index % 2) for index, cycle in enumerate(y_cycles)]
    exact("H0 program-side TX release", release_slots, planned_slots + [(ret_cycle - 2, 18)])
    y_delay = y_cycles[-1] + 1 - origin if y_cycles else None
    t_p = ret_cycle + 1 - origin if n > 0 else None
    pair_gaps = [right-left for left, right in zip(y_cycles[1::2], y_cycles[3::2])]
    print(f"PERF T_Y={y_delay if y_delay is not None else '-'} "
          f"T_P={t_p if t_p is not None else '-'} "
          f"input_II={INPUT_II if n > 1 else '-'} "
          f"pair_II={min(pair_gaps) if pair_gaps else '-'}..{max(pair_gaps) if pair_gaps else '-'}")
    return y_delay if y_delay is not None else t_p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file()),
                        help="root containing run/in and run/out from one fixture")
    args = parser.parse_args()
    images = args.run_dir / "run" / "in"
    out = args.run_dir / "run" / "out"
    try:
        console = Path(os.environ.get("PUT_CASE_LOG", out / "run_sim.log")).read_text(encoding="utf-8")
        require(re.search(r"^-case\s*:\s*" + CASE_ID + r"\s*$", console, re.M)
                and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", console, re.M)
                and console.count(">> Simulation Start") == console.count(">> Simulation End") == 1
                and not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time", console, re.I),
                "missing case/model binding or clean simulator completion")
        fixture, n, values = fixture_input(images)
        pairs, expected = c_reference(values, n)
        print(f"FIXTURE {fixture}")
        capture = check_programs(images, out, n)
        check_traffic(images, out, n, values, pairs, expected, capture)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"DETAIL         : {error}")
        print("RESULT         : FAIL")
        return 1
    import sys
    repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
    sys.path.insert(0, str(repo / "run/scripts/utilities"))
    from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
    cu = detect_used_compute_units(args.run_dir)
    e2e = 4 * n + 27 if n > 0 else 9
    net_ii = INPUT_II if n > 1 else None
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print("core           : Mixed/UPT0")
    print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
    print(f"input num      : {n}")
    print(f"net throughput : {f'{net_ii} cyc/input' if net_ii is not None else 'N/A'}")
    print(f"per-alu ii     : {format_per_alu_ii(net_ii, cu['alu_count'], 'cyc/input')}")
    print(f"e2e delay      : {e2e} cyc")
    print(f"e2e throughput : {f'{e2e / n:.4g} cyc/input' if n > 0 else 'N/A'}")
    print("=== SUMMARY ===")
    print(f"bit_match      : {len(expected) + 1}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")
    print(f"DETAIL         : ({fixture=}, {n=}, {pairs=}, complete writes, extra_beats=0 missing_beats=0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
