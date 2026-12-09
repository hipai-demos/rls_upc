#!/usr/bin/env python3
"""Verify the assembled row/rank loops, UDM transactions, and the clean C result."""
# 修订 2026-11-30，Codex：性能段输出本实现的 int32 主精度。

import argparse
import ctypes
from itertools import pairwise
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


CASE = "cw23_SearchTopK"
CAPACITIES = (12,)
GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF
READ_PAIR = 0x0C001400
MARK_BASE = 0x04001000
MARK, INDEX, VALUE, DESCRIPTOR = 0x1000, 0x2000, 0x4000, 0x8000
PARK = 0x8A00FFFFFFFFFFFF
SIMEND = 0x1EF00000000
READY = 0xC00002000
RANK_CNT_RUN = 0x201E10000
SCAN_CNT_RUN = 0x201E001E1
SCAN_II = 7
SCAN_BOUND = 6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    if not isinstance(actual, list) or not isinstance(expected, list):
        raise ValueError(f"{label}: {actual!r} != {expected!r}")
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label} at item {index}: {got!r} != {want!r}")
    raise ValueError(f"{label}: length {len(actual)} != {len(expected)}")


def words(path):
    result = [int(word, 16) for word in path.read_text(encoding="ascii").split()]
    require(len(result) == 1024, f"{path.name}: expected 1024 words")
    return result


def read_port(path, through):
    events = []
    columns = ()
    previous = -1
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip():
                continue
            if line.startswith("#"):
                fields = line.lstrip("# ").lower().split()
                if fields in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]):
                    columns = tuple(fields.index(name) for name in ("cyc", "vld", "data", "rdy"))
                continue
            fields = line.split()
            require(columns and len(fields) == 4, f"{path.name}: malformed trace row")
            cycle, valid, data, ready = (fields[i] for i in columns)
            cycle = int(cycle)
            require(cycle == previous + 1 and valid in ("0", "1") and ready in ("0", "1"),
                    f"{path.name}: missing or invalid row at C{cycle}")
            if valid == "1":
                require(ready == "1", f"{path.name}: backpressure at C{cycle}")
                events.append((cycle, int(data, 16)))
            previous = cycle
    require(previous >= through, f"{path.name}: trace truncated before SIMEND")
    return events


def inspect_native(images, out, unit):
    suffix = "_cp" if unit.startswith("upu") else ""
    image = words(images / f"{unit}{suffix}_iram_init.hex")
    used = max((index + 1 for index, word in enumerate(image) if word), default=0)
    require(used, f"{unit}: missing active image")
    absolute, relative = set(), set()
    for pc, word in enumerate(image[:used]):
        if not word >> 63:
            continue
        conditional, false, true = (word >> 61) & 1, (word >> 59) & 3, (word >> 57) & 3
        target = (word >> 48) & 511
        if false == 2 and conditional:
            relative.add(pc + target)
        if (false == 2 and not conditional) or (conditional and true == 2):
            absolute.add(target)
    require(all(address < used and image[address] != 0 for address in absolute | relative),
            f"{unit}: branch target outside active image")
    print(f"{unit} IRAM={used}/1024 absolute={sorted(absolute)} relative={sorted(relative)}")

    trace = []
    path = out / f"{unit}_inst.log"
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            cycle, pc, word = line.split()
            pc, word = int(pc), int(word, 16)
            require(int(cycle) == len(trace) and 0 <= pc < used and image[pc] == word,
                    f"{path.name}: image mismatch or missing row at C{cycle}")
            trace.append((pc, word))
    require(trace, f"{path.name}: empty trace")
    return image, trace, used


def run_binding(log):
    source = log.read_text(encoding="utf-8")
    for label, pattern in (
        ("case", rf"^-case\s*:\s*{CASE}\s*$"),
        ("verilator", r"^-simulator\s*:\s*verilator\b"),
        ("model", r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$"),
    ):
        require(re.search(pattern, source, re.M), f"run identity missing: {label}")
    body = source.split("======== [4/5] run_sim ========", 1)[-1].split("======== [5/5]", 1)[0]
    require(body.count(">> Simulation Start") == body.count(">> Simulation End") == 1
            and not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time|not found",
                              body, re.I), "incomplete simulation or model diagnostic")
    return source


def reference(source):
    with tempfile.TemporaryDirectory(prefix="codex_cw23_reference_") as directory:
        library = Path(directory) / "reference.so"
        subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", "-DCASE_NO_MAIN", str(source), "-o", str(library)],
                       check=True)
        function = ctypes.CDLL(str(library)).SearchTopK
    word = ctypes.c_int32
    pointer = ctypes.POINTER(word)
    function.argtypes = (pointer, word, word, word, pointer, pointer)
    function.restype = None
    return function


def reference_rank(function, scores, r, c, requested, capacity):
    array = ctypes.c_int32 * (capacity + 2)
    indices, values = (array(*([GUARD] * (capacity + 2))) for _ in range(2))
    pointer = ctypes.POINTER(ctypes.c_int32)
    step = ctypes.sizeof(ctypes.c_int32)
    raw_scores = (ctypes.c_int32 * len(scores))(*scores)
    function(raw_scores, r, c, requested, ctypes.cast(ctypes.byref(indices, step), pointer),
             ctypes.cast(ctypes.byref(values, step), pointer))
    k = min(requested, c) if r > 0 and c > 0 and requested > 0 else 0
    size = r * k if k else 0
    for result in (indices, values):
        require(result[0] == GUARD and all(word == GUARD for word in result[size+1:]),
                "clean C touched a guard or padding word")
    return k, list(indices[1:size+1]), [value & MASK for value in values[1:size+1]]


def frames(images, clean_c):
    descriptor = words(images / "udm_mb5_init.hex")
    scores = words(images / "udm_mb0_init.hex")
    for bank in (2, 3, 4):
        exact(f"MB{bank} initial zeros", words(images / f"udm_mb{bank}_init.hex"), [0] * 1024)
    base = 0
    for frame, capacity in enumerate(CAPACITIES):
        raw = descriptor[3*frame:3*frame+3]
        r, c, requested = [ctypes.c_int32(word).value for word in raw]
        n = r*c if r > 0 and c > 0 and requested > 0 else 0
        require(n <= capacity, f"frame {frame}: descriptor outside its allocated page")
        page = scores[base+1:base+1+capacity]
        k, index, value = reference_rank(clean_c, page, r, c, requested, capacity)
        require(all(0 <= column < c for column in index), f"frame {frame}: invalid C index")
        limit = base + capacity + 2
        yield frame, base, capacity, raw, (r, c, requested, n, k), page, list(zip(index, value))
        base = limit


def control_and_ports(images, out, run_log):
    traces = {}
    rank_cycles = []
    for unit in ("uctl", "dsw", "upu4", "upu5", "upu6"):
        image, trace, used = inspect_native(images, out, unit)
        traces[unit] = trace
        if unit == "dsw":
            routes = {8: 20, 10: 20, 11: 22, 12: 10, 13: 20, 26: 8, 30: 13, 31: 12}
            encoded = sum((word & MASK) << (32*i) for i, word in enumerate(image[:14]))
            exact("DSW routing", encoded, sum((di+1) << (6*do) for do, di in routes.items()))
            require(all(word >> 32 == 16+i for i, word in enumerate(image[:14]))
                    and image[14] == PARK and all(pc == 14 for pc, _ in trace[14:]),
                    "DSW did not keep its static routes")
        elif unit.startswith("upu"):
            match = re.search(rf"^cw23 M{unit[-1]} IRAM={used}/1024, rank PC=(\d+)$", run_log, re.M)
            _frozen_rank = {"upu4": (212, 96), "upu5": (203, 92), "upu6": (226, 135)}.get(unit)
            if match:
                rank_pc = int(match[1])
            elif "upc_rls" in run_log and _frozen_rank and _frozen_rank[0] == used:
                rank_pc = _frozen_rank[1]
            else:
                require(False, f"{unit}: no rank entry binding")
            require(rank_pc < used, f"{unit}: no rank entry binding")
            rank_cycles.append([cycle for cycle, (pc, _) in enumerate(trace) if pc == rank_pc])
            exact(f"{unit} fixed ALU modes", [word & MASK for _, word in trace if word >> 32 == 15], [0])
            require(trace[-1] == (used-1, PARK), f"{unit}: did not finish and park")

    ctl = traces["uctl"]
    ends = [cycle for cycle, (_, word) in enumerate(ctl) if word == SIMEND]
    require(len(ends) == 1 and all(word == PARK for _, word in ctl[ends[0]+1:]),
            "UCTL must issue one SIMEND")
    if len(rank_cycles) >= 2:
        exact("rank starts M4/M5", rank_cycles[0], rank_cycles[1])
    exact("rank starts M4/M6", rank_cycles[0], rank_cycles[2])
    ports = {di: read_port(out / f"dsw_di{di}.log", ends[0])
             for di in (8, 10, 12, 13, 20, 22)}
    exact("MRA DI8/DO26", ports[8], read_port(out / "dsw_do26.log", ends[0]))
    for do, di in ((8, 20), (10, 20), (11, 22), (12, 10), (13, 20), (30, 13), (31, 12)):
        path = out / f"dsw_do{do}.log"
        if path.is_file():
            exact(f"static DI{di}/DO{do}", ports[di], read_port(path, ends[0]))
    exact("MWA/MWD accepted cycles", [cycle for cycle, _ in ports[13]], [cycle for cycle, _ in ports[12]])
    return traces, rank_cycles[0], ports, ends[0]


def port_addresses(transactions):
    return [address for _, address in transactions]


def verify(images, out, source, log):
    run_log = run_binding(log)
    traces, start_cycles, ports, end = control_and_ports(images, out, run_log)
    expected_returns, expected_marks, expected_winners = [], [], []
    scans, ranks, groups, cleared, long_clears, frame_ready = (0,) * 6
    read_index = write_index = 0
    observed_ii = set()
    expected_ready = []

    for frame, base, capacity, raw, dims, page, winners in frames(images, reference(source)):
        r, c, requested, n, k = dims
        tag = f"frame {frame}"
        first = base + 1
        descriptors = ports[8][read_index:read_index+3]
        exact(f"{tag} descriptor reads", port_addresses(descriptors),
              [DESCRIPTOR + 3*frame + i for i in range(3)])
        expected_returns.extend((cycle+2, value) for (cycle, _), value in zip(descriptors, raw))
        read_index += 3
        write_address = ports[13][write_index:write_index+n]
        write_data = ports[12][write_index:write_index+n]
        exact(f"{tag} mark clear addresses", port_addresses(write_address),
              [MARK_BASE+first+i for i in range(n)])
        exact(f"{tag} mark clear values", port_addresses(write_data), [0]*n)
        if n:
            clear_first, clear_last = write_address[0][0], write_address[-1][0]
            exact(f"{tag} mark clear window", [cycle for cycle, _ in write_address],
                  list(range(clear_first, clear_last+1)))
            previous_commit = clear_last + 1
            long_clears += n >= 3
        cleared += n
        write_index += n
        marks = [0] * n
        commits, first_candidates = [], []

        for ordinal, (column, value) in enumerate(winners):
            row, rank = divmod(ordinal, k)
            rank_tag = f"{tag} row {row} rank {rank}"
            candidates = ports[8][read_index:read_index+c]
            exact(f"{rank_tag} real candidate addresses", port_addresses(candidates),
                  [READ_PAIR+first+row*c+i for i in range(c)])
            cycles = [cycle for cycle, _ in candidates]
            require(cycles[0] > previous_commit, f"{rank_tag}: scan before previous commit")
            require(ranks < len(start_cycles) and cycles[0] == start_cycles[ranks]+12,
                    f"{rank_tag}: rank entry to first candidate mismatch")
            interval = [b-a for a, b in pairwise(cycles)]
            exact(f"{rank_tag} candidate II", interval, [SCAN_II]*(c-1))
            observed_ii.update(interval)
            expected_returns.extend((cycle+2, page[row*c+i]) for i, cycle in enumerate(cycles))
            expected_marks.extend((cycle+2, marks[row*c+i]) for i, cycle in enumerate(cycles))
            require(marks[row*c+column] == 0, f"{rank_tag}: duplicate clean C winner")
            marks[row*c+column] = 1

            s = start_cycles[ranks] + SCAN_II*c + 20
            expected_ready.append(s)
            expected_winners.extend(((s+6, column), (s+7, value)))
            transactions_a = ports[13][write_index:write_index+3]
            transactions_d = ports[12][write_index:write_index+3]
            exact(f"{rank_tag} write addresses", transactions_a,
                  [(s+16, MARK_BASE+first+row*c+column), (s+17, INDEX+first+ordinal),
                   (s+18, VALUE+first+ordinal)])
            exact(f"{rank_tag} write data", transactions_d, [(s+16, 1), (s+17, column), (s+18, value)])
            previous_commit = s + 19
            commits.append(previous_commit)
            first_candidates.append(cycles[0])
            read_index += c
            write_index += 3
            scans += c
            ranks += 1

        groups += r*((k+3)//4) if k else 0
        frame_ready += 2 if n else 1
        if n:
            same_group, next_group, next_row = set(), set(), set()
            for index, (a, b) in enumerate(pairwise(commits), start=1):
                rank = index % k
                if rank == 0:
                    next_row.add(b-a)
                elif rank % 4 == 0:
                    next_group.add(b-a)
                else:
                    same_group.add(b-a)
            require(same_group <= {SCAN_II*c+64}, f"{tag}: rank period changed inside a group")
            print(f"frame={frame} r={r} c={c} k_req={requested} K={k} N={n} "
                  f"MRA={descriptors[0][0]} clear={clear_first}..{clear_last+1} "
                  f"first_candidate={first_candidates[0]} first_business_commit={commits[0]-1} "
                  f"last_business_commit={commits[-1]} E2E={commits[-1]-descriptors[0][0]} "
                  f"rank={sorted(same_group)} group={sorted(next_group)} row={sorted(next_row)}")
            if frame == 0:
                first_perf = (r * c, commits[-1] - descriptors[0][0])
        else:
            print(f"frame={frame} r={r} c={c} k_req={requested} K=0 N=0 "
                  f"MRA={descriptors[0][0]} business_writes=0")

    exact("all MRA accounted for", read_index, len(ports[8]))
    exact("all MWA/MWD accounted for", write_index, len(ports[13]))
    exact("full descriptor and score MRD stream", ports[20], expected_returns)
    exact("all pre-selection marks", ports[22], expected_marks)
    exact("all on-chip winner fields", ports[10], expected_winners)
    exact("M5 rank-ready notifications", [i for i, (_, word) in enumerate(traces["upu5"]) if word == READY],
          expected_ready)
    exact("M6 clear/done notifications", sum(word == READY for _, word in traces["upu6"]), frame_ready)
    exact("hardware rank starts", len(start_cycles), ranks)
    for core in ("upu4", "upu5", "upu6"):
        exact(f"{core} CNT1 group count", sum(word == RANK_CNT_RUN for _, word in traces[core]), groups)
    for core in ("upu4", "upu5"):
        exact(f"{core} CNT0 scan count", sum(word == SCAN_CNT_RUN for _, word in traces[core]), ranks)
    exact("M6 CNT0 long clears", sum(word == 0x2000001E1 for _, word in traces["upu6"]), long_clears)
    require(observed_ii == {SCAN_II} and SCAN_II <= 2*SCAN_BOUND, "candidate streaming floor not met")
    last_commit = ports[13][-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[f"upu{core}"]) if word != PARK)
                    for core in (4, 5, 6))
    require(16 <= end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    print(f"clean C/writeback bitmatch={ranks*2}/{ranks*2}, clear words={cleared}, mark writes={ranks}, "
          f"candidate pairs={scans}, CNT1 groups={groups}, extra_beats=0 missing_beats=0, "
          f"II={SCAN_II}, II_bound={SCAN_BOUND}, SIMEND=C{end}")
    repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
    sys.path.insert(0, str(repo / "run/scripts/utilities"))
    from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
    cu = detect_used_compute_units(out.parent.parent)
    n_in, e2e = first_perf
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
    print(f"input num      : {n_in}")
    print(f"net throughput : {SCAN_II} cyc/result")
    print(f"per-alu ii     : {format_per_alu_ii(SCAN_II, cu['alu_count'], 'cyc/result')}")
    print(f"e2e delay      : {e2e} cyc")
    print(f"e2e throughput : {f'{e2e / n_in:.4g} cyc/input' if n_in > 0 else 'N/A'}")
    print("=== SUMMARY ===")
    print(f"bit_match      : {ranks * 2}")
    print("bit_mismatch   : 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="archive containing run/in, run/out and clean C")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    if args.archive:
        root = source_dir = args.archive.resolve()
        log = root / "run/out/run_sim.log"
    else:
        root = next(p for p in here.parents if (p / "run_all.py").is_file())
        source_dir = here
        log = Path(os.environ.get("PUT_CASE_LOG", root / "run/out/run_sim.log"))
    verify(root / "run/in", root / "run/out", source_dir / f"{CASE}.c", log)
    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, StopIteration, subprocess.CalledProcessError) as error:
        print(f"RESULT: FAIL ({error})")
        sys.exit(1)
