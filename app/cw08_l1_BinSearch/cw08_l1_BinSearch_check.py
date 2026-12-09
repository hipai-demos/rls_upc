#!/usr/bin/env python3
"""Check every cw08_l1_BinSearch request, paired write, UDM return and completion."""
# r1p2: 性能段输出本实现的 int32 主精度。 Codex, 2026/11/30.
# r1p1: Check runtime clean C, exact mid traces, bit3 READY and separate local
# DONE / SIMEND. ym+gpt-6-astra, 2026/11/27.

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import tempfile

CASE = "cw08_l1_BinSearch"
WORDS = 1024
QUERY_COUNT = 4
N_OFFSET, ARRAY_OFFSET, KEY_OFFSET = 31, 32, 64
MB0_READ, MB1_WRITE = 0x04000400, 0x04000800
ROUTES = {0: 20, 26: 0, 27: 4, 28: 1}
MONITORED_DO = (0, 1, 4, 6, 26, 27, 28, 32, 38, 48, 49, 52, 55, 58)
READY, DONE = 8, 4
HEAVY_PARK, NATIVE_PARK, SIMEND = 0x8D800000, 0x8A00FFFFFFFFFFFF, 0x1EF00000000
NATIVE_WAIT = 0xA800FFFFFFFFFFFF
PROBE_BOUND, PROBE_STEP, PROBE_BUDGET = 18, 25, 6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, got, expected):
    if got == expected:
        return
    for index, (have, want) in enumerate(zip(got, expected)):
        if have != want:
            raise ValueError(f"{label}[{index}]: got {have!r}, expected {want!r}")
    raise ValueError(f"{label}: got {len(got)} entries, expected {len(expected)}")


def image(path, width):
    values = [int(x, 16) for x in path.read_text(encoding="ascii").split()]
    require(len(values) == WORDS and all(0 <= v < 1 << width for v in values),
            f"{path.name}: expected {WORDS} words of width {width}")
    return values


def used_words(values):
    return max((index + 1 for index, word in enumerate(values) if word), default=0)


def records(path, fields):
    """Require an unbroken trace from cycle zero, including the quiet tail."""
    rows = []
    with path.open(encoding="ascii") as handle:
        header = handle.readline().removeprefix("#").split()
        require(header[0:1] == ["cyc"] and set(header[1:1+len(fields)]) == set(fields),
                f"{path.name}: unexpected trace columns {header}")
        columns = header[1:1+len(fields)]
        for cycle, line in enumerate(handle):
            row = line.split()
            require(len(row) == len(fields)+1 and int(row[0]) == cycle,
                    f"{path.name}: invalid or discontinuous trace at C{cycle}")
            rows.append(dict(zip(columns, row[1:])))
    require(rows, f"{path.name}: empty trace")
    return rows


def port(path, last_cycle):
    rows = records(path, ("vld", "data", "rdy"))
    require(len(rows) > last_cycle, f"{path.name}: trace ends before UCTL")
    events = []
    for cycle, row in enumerate(rows):
        require(row["vld"] in ("0", "1") and row["rdy"] in ("0", "1"),
                f"{path.name}: invalid handshake at C{cycle}")
        if row["vld"] == "1":
            require(row["rdy"] == "1" and re.fullmatch(r"[0-9a-fA-F]{8}", row["data"]),
                    f"{path.name}: stalled or invalid data at C{cycle}")
            events.append((cycle, int(row["data"], 16)))
    return events


def native_trace(path, program):
    trace = [(int(r["pc"]), int(r["instr"], 16)) for r in records(path, ("pc", "instr"))]
    used = used_words(program)
    require(all(0 <= pc < used and program[pc] == word for pc, word in trace),
            f"{path.name}: running program must match its assembled image")
    return trace


def heavy_paths(pc, word, saved_pc=None):
    """Resolve the current program's supported Heavy branch selectors."""
    if word >> 31 == 0:
        return [(5, pc+1)]
    mode = (word >> 28) & 3
    val = (word >> 12) & 1023
    mux0, mux1 = (word >> 22) & 7, (word >> 25) & 7
    selectors = ((mux0,), (mux1,), (mux0, mux1), (mux0, mux1))[mode]
    choices = {0: val, 1: pc+val, 3: 2, 4: saved_pc, 5: pc+1, 6: pc, 7: 0}
    require(2 not in selectors, f"CP{pc}: offset-group branches require a target map")
    return [(s, choices[s]) for s in selectors]


def heavy_trace(core, images, out):
    prefix = f"upu{core}"
    cp = image(images/f"{prefix}_cp_iram_init.hex", 32)
    dp = image(images/f"{prefix}_dp_iram_init.hex", 76)
    cp_used, dp_used = used_words(cp), used_words(dp)
    direct = set()
    for pc, word in enumerate(cp[:cp_used]):
        require((word & 1023) < dp_used, f"{prefix} CP{pc}: DP target exceeds image")
        paths = heavy_paths(pc, word)
        require(all(0 <= target < cp_used for _, target in paths if target is not None),
                f"{prefix} CP{pc}: CP target exceeds image")
        direct.update(target for selector, target in paths if selector in (0, 1, 3, 7))
    parsed = records(out/f"{prefix}_inst.log", ("cp_pc", "cp_inst", "dp_pc", "dp_inst"))
    trace = [(int(r["cp_pc"]), int(r["cp_inst"], 16),
              int(r["dp_pc"]), int(r["dp_inst"], 16)) for r in parsed]
    saved_pc = None
    for cycle, (cp_pc, cp_word, dp_pc, dp_word) in enumerate(trace):
        require(0 <= cp_pc < cp_used and cp_word == cp[cp_pc]
                and 0 <= dp_pc < dp_used and dp_word == dp[dp_pc],
                f"{prefix} C{cycle}: executing a word outside the bound images")
        if cycle:
            require(dp_pc == (trace[cycle-1][1] & 1023),
                    f"{prefix} C{cycle}: previous CP did not select current DP")
        if cycle+1 < len(trace):
            paths = heavy_paths(cp_pc, cp_word, saved_pc)
            taken = trace[cycle+1][0]
            require(any(taken == target for _, target in paths),
                    f"{prefix} C{cycle}: unexplained CP transition")
            if (4, taken) in paths:
                saved_pc = None
        if cp_word >> 30 == 3:
            require(saved_pc is None, f"{prefix} C{cycle}: nested call")
            saved_pc = cp_pc+1
    print(f"UPU{core} CP={cp_used}/{WORDS} DP={dp_used}/{WORDS} "
          f"CP_targets={sorted(direct)} max_DP_target={max(w & 1023 for w in cp[:cp_used])}")
    return trace


def cp_writes(trace, address):
    return [(c, (word >> 10) & 0xFFFF) for c, (_, word, _, _) in enumerate(trace)
            if word >> 31 == 0 and word >> 26 == address]


def native_programs(images, out):
    dsw = image(images/"dsw_iram_init.hex", 64)
    dsw_trace = native_trace(out/"dsw_inst.log", dsw)
    route = sum((w & 0xFFFFFFFF) << (32*i) for i, w in enumerate(dsw[:14]))
    expected = sum((src+1) << (6*dest) for dest, src in ROUTES.items())
    require(route == expected and dsw[14] == NATIVE_PARK and used_words(dsw) == 15,
            "DSW: unexpected static routing image")
    exact("DSW route registers", [w >> 32 for w in dsw[:14]], list(range(0x10, 0x1e)))
    exact("DSW configuration execution", [pc for pc, _ in dsw_trace[:15]], list(range(15)))
    require(all(pc == 14 for pc, _ in dsw_trace[15:]), "DSW routes changed after startup")

    ctl = image(images/"uctl_iram_init.hex", 64)
    trace = native_trace(out/"uctl_inst.log", ctl)
    end_cycles = [c for c, (_, word) in enumerate(trace) if word == SIMEND]
    require(len(end_cycles) == 1, "UCTL must execute exactly one SIMEND")
    end = end_cycles[0]
    count_run = [c for c, (_, word) in enumerate(trace) if word == 0x200000161]
    require(len(count_run) == 1, "UCTL must start one independent timing window")
    start = count_run[0]
    waiting = trace[start+1][0]
    window = trace[start-1][1] >> 16
    require(0 < window < 65536 and trace[start-1][1] == window << 16 and end == start+window+4
            and all(pc == waiting and word == NATIVE_WAIT
                    for pc, word in trace[start+1:end]),
            "UCTL did not stay in the counted window before SIMEND")
    park = trace[end][0]+1
    require(used_words(ctl) == park+1
            and all(pc == park and word == NATIVE_PARK for pc, word in trace[end+1:]),
            "UCTL did not park or has extra instructions")
    for address, value in ((0x10, 0), (0x16, 0x00200002)):
        exact(f"UCTL SDO{address-0x10:X} configuration",
              [w & 0xFFFFFFFF for _, w in trace if w >> 32 == address], [value])
    exact("UCTL direct start/clear",
          [w & 0xFFFFFFFF for _, w in trace if w >> 32 == 0x15], [0x11, 0])
    print(f"DSW={used_words(dsw)}/{WORDS} UCTL={used_words(ctl)}/{WORDS} "
          f"timer_start=C{start} SIMEND=C{end}")
    return end, len(trace)-1


def signed(value):
    return ctypes.c_int32(value).value


def c_results(source, array, keys):
    with tempfile.TemporaryDirectory(prefix="codex_cw08_c_") as temp:
        library = Path(temp)/"binsearch.so"
        subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-DCASE_NO_MAIN", "-fPIC", "-shared", str(source), "-o", str(library)],
                       check=True, capture_output=True, text=True)
        function = ctypes.CDLL(str(library)).BinSearch
        function.argtypes = (ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32)
        function.restype = ctypes.c_int32
        buffer = (ctypes.c_int32 * max(1, len(array)))(*array)
        return [function(buffer, len(array), key) & 0xFFFFFFFF for key in keys]


def mid_sequence(array, key):
    lo, hi = 0, len(array)-1
    mids = []
    while lo <= hi:
        mid = lo+(hi-lo)//2
        mids.append(mid)
        if array[mid] == key:
            break
        if array[mid] < key:
            lo = mid+1
        else:
            hi = mid-1
    return mids


def check_console(path, formal):
    log = path.read_text(encoding="utf-8")
    if formal:
        require(re.search(rf"^-case\s*:\s*{CASE}\s*$", log, re.M) and re.search(r"^-simulator\s*:\s*verilator\b", log, re.M),
                f"{path.name}: missing formal case/simulator")
    require(re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", log, re.M)
            and log.count(">> Simulation Start") == log.count(">> Simulation End") == 1,
            f"{path.name}: expected one upc_noVCD.vrl start and finish")
    model = log.split(">> Simulation Start", 1)[1].split("check_result", 1)[0]
    require("Verilog $finish" in model and not re.search(
        r"%Error|%Warning|FATAL|Assertion failed|reached max sim time|conflict|not found",
        model, re.I), "software model did not finish cleanly")


def check_completion(h0, h2, pairs, end):
    last_commit = pairs[-1][0]+1
    parks = []
    for core, trace in ((0, h0), (2, h2)):
        require(len(trace) > end, f"UPU{core}: trace ends before SIMEND")
        state = cp_writes(trace, 6)
        expected = [READY, 0]*QUERY_COUNT + [DONE] if core == 0 else [DONE]
        exact(f"UPU{core} local state writes", [value for _, value in state], expected)
        done = state[-1][0]
        require(last_commit < done and done+1 < end,
                f"UPU{core}: DONE outside its completed local window")
        parks.append(done+1)
        require(all(word == HEAVY_PARK and (dp_word >> 69) & 63 == 0
                    for _, word, _, dp_word in trace[done+1:]),
                f"UPU{core}: no quiet park after autonomous DONE")
        print(f"UPU{core} DONE_write=C{done} local_status_from=C{done+1}")
    require(16 <= end - max(last_commit, *parks) <= 32, "SIMEND drain after both Heavy cores park")
    exact("UPU2 startup and ext3 selection", [v for _, v in cp_writes(h2, 2)], [0x100, 0x800])
    pulses = cp_writes(h0, 6)[:-1]
    for q, (pair, _) in enumerate(pairs):
        ready, clear = pulses[2*q][0], pulses[2*q+1][0]
        require(clear == ready+1 and pair == ready+5,
                f"query {q}: READY pulse or paired TX phase is wrong")
        pc, word, _, _ = h2[ready+1]
        require(word == 0xAB800000 and h2[ready+2][0] == pc+1
                and (h2[ready+3][3] >> 69) & 7 == 7,
                f"query {q}: H2 did not adopt raw bit3 at READY+1")
    print("READY=4/4 delta=1 paired_DI=READY+5; local DONE=2/2; UCTL SIMEND=1")


def check(root, source, console, formal, perf):
    check_console(console, formal)
    images, out = root/"run/in", root/"run/out"
    end, last = native_programs(images, out)
    h0, h2 = (heavy_trace(core, images, out) for core in (0, 2))
    bank0 = image(images/"udm_mb0_init.hex", 32)
    exact("MB1 initial zeros", image(images/"udm_mb1_init.hex", 32), [0]*WORDS)
    n = signed(bank0[N_OFFSET])
    require(0 <= n <= 32, f"n={n} outside the formal n=0..32 domain")
    array = [signed(word) for word in bank0[ARRAY_OFFSET:ARRAY_OFFSET+n]]
    keys = [signed(word) for word in bank0[KEY_OFFSET:KEY_OFFSET+QUERY_COUNT]]
    require(array == sorted(array), "MB0 array must be nondecreasing signed int32")
    golden = c_results(source, array, keys)
    mids = [mid_sequence(array, key) for key in keys]
    sources = {i: port(out/f"dsw_di{i}.log", last) for i in range(38)}
    for source_id in set(sources)-set(ROUTES.values()):
        exact(f"unused DI{source_id}", sources[source_id], [])
    for dest in MONITORED_DO:
        expected = sources[ROUTES[dest]] if dest in ROUTES else []
        exact(f"DO{dest} routing", port(out/f"dsw_do{dest}.log", last), expected)
    req, wa, wd, ret = (sources[i] for i in (0, 4, 1, 20))

    offsets = [N_OFFSET]
    for q, seq in enumerate(mids):
        offsets += [KEY_OFFSET+q] + [ARRAY_OFFSET+mid for mid in seq]
    exact("all MRA addresses, including each query's complete C mid sequence",
          [address for _, address in req],
          [MB0_READ+offset for offset in offsets])
    exact("all MWA", [address for _, address in wa], [MB1_WRITE+q for q in range(QUERY_COUNT)])
    exact("all MWD cycles", [cycle for cycle, _ in wd], [cycle for cycle, _ in wa])
    exact("all MWD bits against clean C", [value for _, value in wd], golden)
    inputs = req
    exact("all raw UDM input returns", ret,
          [(cycle+2, bank0[offset]) for (cycle, _), offset in zip(inputs, offsets)])
    last_commit = wa[-1][0]+1

    query_cnt = cp_writes(h0, 16)
    exact("CNT1 start/stop by query", [value for _, value in query_cnt], [0x0169, 0x016A]*QUERY_COUNT)
    exact("CNT1 probe budget", [v for _, v in cp_writes(h0, 15)], [PROBE_BUDGET*PROBE_STEP+1])

    gaps = []
    offset = 1
    for q, seq in enumerate(mids):
        key_cycle = req[offset][0]
        candidates = [cycle for cycle, _ in req[offset+1:offset+1+len(seq)]]
        start, stop = query_cnt[q*2][0], query_cnt[q*2+1][0]
        require(len(seq) <= PROBE_BUDGET and key_cycle+2 < start < wa[q][0]
                and stop == wa[q][0]-1 and all(start < c < stop for c in candidates)
                and (q == 0 or wa[q-1][0]+1 < key_cycle),
                f"query {q}: probe or commit escaped its own hardware window")
        for index, cycle in enumerate(candidates):
            guard = cycle-7
            pc, word, _, _ = h0[guard]
            require(guard == start+4+index*PROBE_STEP
                    and (h0[guard-1][1] >> 10) == ((1 << 16) | 2)
                    and (word >> 28) == 10 and h0[guard+1][0] == pc+1,
                    f"query {q}: probe {index} did not pass its CNT1 slot")
        gaps.extend(b-a for a, b in zip(candidates, candidates[1:]))
        print(f"q={q} key={keys[q]} key_MRA=C{key_cycle} mids={seq} "
              f"probe_MRA={candidates} pair=C{wa[q][0]} commit=C{wa[q][0]+1} "
              f"result={signed(golden[q])}")
        offset += 1+len(seq)
    require(all(gap == PROBE_STEP and gap <= 2*PROBE_BOUND for gap in gaps),
            f"search feedback II={sorted(set(gaps))}, planned {PROBE_STEP}, bound {PROBE_BOUND}")

    check_completion(h0, h2, wa, end)
    print(f"n={n} input_reads={len(inputs)} probes={len(inputs)-1-QUERY_COUNT} "
          f"MWA=MWD={QUERY_COUNT} "
          "extra_beats=0 missing_beats=0")
    if perf:
        e2e = last_commit - inputs[0][0]
        probe_ii = max(gaps) if gaps else None
        import sys
        repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
        sys.path.insert(0, str(repo / "run/scripts/utilities"))
        from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
        cu = detect_used_compute_units(root)
        print(f"first_MRA=C{inputs[0][0]} last_commit=C{last_commit} "
              f"e2e={e2e} probe_II={probe_ii if probe_ii is not None else 'N/A'} "
              f"II_bound={PROBE_BOUND} intervals={len(gaps)}")
        print("=== PERFORMANCE (UPT0) ===")
        print("dtype          : int32")
        print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
        print(f"input num      : {QUERY_COUNT}")
        print(f"net throughput : {f'{probe_ii} cyc/result' if probe_ii is not None else 'N/A'}")
        print(f"per-alu ii     : {format_per_alu_ii(probe_ii, cu['alu_count'], 'cyc/result')}")
        print(f"e2e delay      : {e2e} cyc")
        print(f"e2e throughput : {e2e / QUERY_COUNT:.4g} cyc/input")
    print("=== SUMMARY ===")
    print(f"bit_match       : {QUERY_COUNT}")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="run root or archive with run/in and run/out")
    parser.add_argument("--model-log", type=Path, help="transcript for a replay of the assembled images")
    parser.add_argument("--no-perf", action="store_true", help="suppress the performance line")
    args = parser.parse_args()
    source = Path(__file__).with_name(f"{CASE}.c").resolve()
    if args.directory:
        root = args.directory.resolve()
        if (root/source.name).is_file():
            source = root/source.name
    else:
        root = next(parent for parent in source.parents if (parent/"run_all.py").is_file())
    console = args.model_log or (Path(os.environ["PUT_CASE_LOG"])
                                if not args.directory and "PUT_CASE_LOG" in os.environ
                                else root/"run/out/run_sim.log")
    try:
        check(root, source, console, args.model_log is None, not args.no_perf)
    except subprocess.CalledProcessError as exc:
        print(f"RESULT          : FAIL ({exc.stderr or exc})")
        return 1
    except (OSError, ValueError) as exc:
        print(f"RESULT          : FAIL ({exc})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
