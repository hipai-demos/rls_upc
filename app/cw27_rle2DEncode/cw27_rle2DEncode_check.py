#!/usr/bin/env python3
"""Check cw27 against the original C and full business transfer logs."""
# 修订 2026-11-30，Codex：性能段输出本实现的 int32 主精度。

from __future__ import annotations

import argparse
import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


X_BASE, Y_BASE, RET_BASE = 0x400, 0x800, 0x1000
MCAST = 0x0C000000
DEPTH = 1024
SENTINEL = 0x5AA55AA5
UINT32_MASK = 0xFFFFFFFF
ROUTES = {8: 23, 10: 20, 12: 10, 13: 21, 14: 13, 29: 12, 30: 14, 31: 15, 35: 8}
UNITS = ("uctl", "dsw", "upu4_cp", "upu5_cp", "upu6_cp", "upu7_cp")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal_sequence(actual, expected, label):
    require(len(actual) == len(expected), f"{label}: {len(actual)} items, expected {len(expected)}")
    for index, (got, wanted) in enumerate(zip(actual, expected)):
        require(got == wanted, f"{label}[{index}]: {got!r}, expected {wanted!r}")


def read_words(path):
    words = [int(word, 16) for word in path.read_text(encoding="ascii").split()]
    require(len(words) == DEPTH, f"{path.name}: expected {DEPTH} words")
    return words


def read_parameters(path):
    header, *images = path.read_text(encoding="ascii").splitlines()
    dimensions = tuple(ct.c_int32(int(word, 16)).value for word in header.split())
    require(len(dimensions) == 3, "expected h,w,out_cap")
    sizes = {unit: int(words) for unit, words in (line.split() for line in images)}
    require(set(sizes) == set(UNITS) and len(images) == len(UNITS), "missing or duplicate image sizes")
    return *dimensions, sizes


def read_monitor(path):
    with path.open(encoding="ascii") as src:
        header = src.readline().strip()
        require(header in ("# cyc vld data rdy", "# cyc data vld rdy"), f"unknown format: {path.name}")
        data_first = header == "# cyc data vld rdy"
        beats = []
        ncycles = 0
        for line in src:
            cycle, field1, field2, ready = line.split()
            valid, data = (field2, field1) if data_first else (field1, field2)
            require(int(cycle) == ncycles, f"{path.name}: nonconsecutive cycle {cycle}")
            require(valid in ("0", "1") and ready in ("0", "1"), f"{path.name}: invalid handshake")
            if valid == "1":
                require(ready == "1", f"{path.name}: backpressure at {cycle}")
                beats.append((ncycles, int(data, 16)))
            ncycles += 1
    require(ncycles > 0, f"{path.name}: empty trace")
    return beats, ncycles


def read_native(path, words, used):
    trace = []
    with path.open(encoding="ascii") as src:
        require(src.readline().startswith("# cyc pc instr"), f"unknown format: {path.name}")
        for line in src:
            cycle, pc, raw = line.split()
            pc, instr = int(pc), int(raw, 16)
            require(int(cycle) == len(trace), f"{path.name}: nonconsecutive cycle {cycle}")
            require(0 <= pc < used and instr == words[pc], f"{path.name}: invalid PC/word at cycle {cycle}")
            trace.append((pc, instr))
    require(bool(trace), f"{path.name}: empty native trace")
    return trace


def check_images(in_dir, out_dir, sizes):
    native = {}
    for unit in UNITS:
        words = read_words(in_dir / f"{unit}_iram_init.hex")
        used = sizes[unit]
        require(0 < used <= DEPTH and words[used - 1] != 0 and not any(words[used:]),
                f"{unit}: incorrect effective IRAM length or padding")
        targets = set()
        for pc, word in enumerate(words[:used]):
            require(0 <= word < 1 << 64, f"{unit}: invalid word at PC {pc}")
            if (word >> 63) == 0:
                continue
            conditional = (word >> 61) & 1
            false_mode, true_mode = (word >> 59) & 3, (word >> 57) & 3
            require(not (conditional and false_mode == 2), f"{unit}: unexpected relative jump at {pc}")
            if (conditional and true_mode == 2) or (not conditional and false_mode == 2):
                target = (word >> 48) & 511
                require(target < used, f"{unit}: jump {pc}→{target} beyond live image")
                targets.add(target)
        trace_name = unit.removesuffix("_cp") + "_inst.log"
        native[unit] = read_native(out_dir / trace_name, words, used)
        print(f"{unit} IRAM={used}/{DEPTH} max_absolute={max(targets, default='-')}")
        if unit == "dsw":
            require(used == 15, "DSW must have 14 route words and one park")
            packed = 0
            for index, word in enumerate(words[:14]):
                require((word >> 32) == 16 + index, f"DSW route config word {index}")
                packed |= (word & UINT32_MASK) << (32 * index)
            for dest in range(74):
                wanted = ROUTES[dest] + 1 if dest in ROUTES else 0
                require(((packed >> (6 * dest)) & 63) == wanted, f"DSW route DO{dest} mismatch")
            require(all(pc == 14 for pc, _ in native[unit][14:]), "DSW did not stay in static route")
    return native


def check_console(log):
    body = log.read_text(encoding="utf-8", errors="replace")
    require(re.search(r"^-case\s*:\s*cw27_rle2DEncode\s*$", body, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", body, re.M)
            and body.count(">> Simulation Start") == body.count(">> Simulation End") == 1,
            f"{log}: simulation did not start and finish once")
    require(not re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
                          body, re.IGNORECASE), f"{log}: simulator error or timeout")


def c_reference(source, raw, height, width, cap):
    with tempfile.TemporaryDirectory(prefix="codex_cw27_ref_") as tmp:
        library = Path(tmp) / "ref.so"
        subprocess.run(["/usr/bin/gcc", "-O2", "-shared", "-fPIC", "-DCASE_NO_MAIN",
                        str(source), "-o", str(library)], check=True, capture_output=True, text=True)
        fn = ct.CDLL(str(library)).rle2DEncode
        ptr = ct.POINTER(ct.c_int32)
        fn.argtypes = [ptr, ct.c_int32, ct.c_int32, ptr, ct.c_int32]
        fn.restype = ct.c_int32
        inputs = (ct.c_int32 * max(1, len(raw)))(*raw)
        outputs = []
        returns = []
        for initial in (SENTINEL, 0x63C391CE):
            buf = (ct.c_int32 * DEPTH)(*([initial] * DEPTH))
            returns.append(fn(inputs, height, width, buf, cap))
            outputs.append([word & UINT32_MASK for word in buf])
    ret = returns[0]
    require(ret == returns[1], "C return changes with initial output")
    written = [i for i, (a, b) in enumerate(zip(*outputs)) if a == b]
    require(written == list(range(len(written))) and len(written) <= max(cap, 0),
            "C writes do not form an in-capacity prefix")
    require(ret < 0 or ret == len(written), "C success return does not match written words")
    return ret, outputs[0][:len(written)]


@dataclass
class Row:
    scan: list[int]
    gathers: list[int]
    output_index: int


def expected_rows(height, width, cap, ret, output):
    if height <= 0 or not 1 <= width <= 32 or cap < 0:
        return []
    position = 0
    rows = []
    while position < len(output):
        row_base = len(rows) * width + 1
        pairs = output[position]
        require(1 <= pairs <= width and position + 1 + 2 * pairs <= len(output), "invalid C row")
        gathers = []
        column = 0
        for i in range(pairs):
            gathers.append(row_base + column)
            column += output[position + 2 + 2 * i]
        require(column == width, "C run lengths do not fill the row")
        rows.append(Row(list(range(row_base, row_base + width)), gathers, position))
        position += 1 + 2 * pairs
    if ret < 0:
        row_base = len(rows) * width + 1
        require(len(rows) < height, "C overflow did not leave a failed row")
        rows.append(Row(list(range(row_base, row_base + width)), [], position))
    else:
        require(len(rows) == height, "C success omitted a row")
    return rows


def increments(cycles):
    return [b - a for a, b in zip(cycles, cycles[1:])]


def verify_business(ports, rows, input_words, writes, width, ret):
    requests = [((MCAST if scan else 0) | X_BASE | offset)
                for row in rows
                for scan, offsets in ((True, row.scan), (False, row.gathers))
                for offset in offsets]
    equal_sequence([addr for _, addr in ports[12]], requests, "image read addresses")
    all_scans = [(cyc, addr & 1023) for cyc, addr in ports[12] if addr & MCAST]
    all_gathers = [(cyc, addr & 1023) for cyc, addr in ports[12] if not addr & MCAST]
    equal_sequence(ports[20], [(cyc + 2, input_words[offset]) for cyc, offset in all_scans],
                   "p0 scan return")
    equal_sequence(ports[21], [(cyc + 2, input_words[offset]) for cyc, offset in all_gathers],
                   "p1 gather return")
    scan_ii, gather_ii, row_starts, masks = [], [], [], []
    next_read = 0
    for row_index, row in enumerate(rows):
        scan = [t for t, _ in ports[12][next_read:next_read + width]]
        next_read += width
        gather = [t for t, _ in ports[12][next_read:next_read + len(row.gathers)]]
        next_read += len(gather)
        scan_ii.extend(increments(scan))
        gather_ii.extend(increments(gather))
        row_starts.append(scan[0])
        marker = 1 << (width - 1)
        for offset in row.scan[1:]:
            if input_words[offset] != input_words[offset - 1]:
                marker |= 1 << (width - 1 - (offset - row.scan[0]))
        masks.append((scan[-1] + 10, marker))
        next_expected = None
        if gather:
            i = row.output_index
            require(writes[i][0] == scan[0] + 3 * width + 25, f"row {row_index}: header phase")
            require(gather[0] == scan[0] + 3 * width + 42, f"row {row_index}: first gather phase")
            for run_idx, t in enumerate(gather):
                value, length = writes[i + 1 + 2 * run_idx:i + 3 + 2 * run_idx]
                require((value[0], length[0]) == (t + 13, t + 15),
                        f"row {row_index} run {run_idx}: write phase")
            next_expected = scan[0] + 3 * width + 53 + 14 * len(gather)
        elif ret < 0:
            require(writes[-1][0] == scan[0] + 3 * width + 34,
                    f"row {row_index}: failure return phase")
        if row_index + 1 < len(rows):
            require(ports[12][next_read][0] == next_expected, f"row {row_index}: next row too early or late")
        if row_index < 3 or row_index == len(rows) - 1:
            first_write = writes[row.output_index][0] + 1 if gather else "-"
            last_write = writes[row.output_index + 2 * len(gather)][0] + 1 if gather else "-"
            print(f"row={row_index} P={len(gather) if gather else '-'} "
                  f"scan={scan[0]}..{scan[-1]} gather={gather} Y_commit={first_write}..{last_write}")
    equal_sequence(ports[10], masks, "row start bitmap")
    require(not scan_ii or set(scan_ii) == {3}, "scan II differs from 3 cycles per pixel")
    require(not gather_ii or set(gather_ii) == {14}, "gather II differs from 14 cycles per run")
    if rows and ret >= 0:
        require(writes[-1][0] - writes[-2][0] == 24, "return did not follow final row drain")
    return {
        "scan_intervals": len(scan_ii), "gather_intervals": len(gather_ii),
        "scan_words": len(all_scans), "gather_words": len(all_gathers), "row_starts": row_starts,
    }


def check(work, log, source):
    check_console(log)
    in_dir, out_dir = work / "run/in", work / "run/out"
    height, width, cap, sizes = read_parameters(in_dir / "cw27_parameters.txt")
    valid = height > 0 and 0 <= width <= 32 and cap >= 0
    pixels = height * width if valid else 0
    require(0 <= pixels <= DEPTH - 2 and (not valid or cap <= DEPTH - 2), "bad frame shape")
    bank_x, bank_y, bank_ret = [read_words(in_dir / f"udm_mb{bank}_init.hex") for bank in range(3)]
    require(bank_x[0] == 0 and bank_x[1 + pixels:] == [0] * (DEPTH - 1 - pixels),
            "unused input words must be zero")
    require(not any(bank_y + bank_ret), "output and return banks must start with zeros")
    ret, output = c_reference(source, bank_x[1:1 + pixels], height, width, cap)
    rows = expected_rows(height, width, cap, ret, output)
    native = check_images(in_dir, out_dir, sizes)
    uctl = native["uctl"]
    stop = [t for t, (_, inst) in enumerate(uctl) if inst >> 63 == 0 and (inst >> 37) & 31 == 15]
    require(len(stop) == 1, f"expected single WS_SIMEND, got {stop}")
    launches = [(t, inst & UINT32_MASK) for t, (_, inst) in enumerate(uctl)
                if inst >> 32 == 21 and (inst & UINT32_MASK) != 0]
    require([mask for _, mask in launches] == [0x5400], "incorrect business start")
    require(all(word == 0x8800FFFFFFFFFFFF for _, word in uctl[stop[0]+1:]),
            "UCTL did not silently park after SIMEND")

    monitor = {port: read_monitor(out_dir / f"dsw_di{port}.log")
               for port in (8, 10, 12, 13, 14, 15, 20, 21, 23)}
    require(all(cycles == len(uctl) for _, cycles in monitor.values()), "port trace ended early or late")
    ports = {port: beats for port, (beats, _) in monitor.items()}
    wa, wd = ports[14], ports[15]
    equal_sequence([t for t, _ in wa], [t for t, _ in wd], "paired MWA/MWD cycles")
    equal_sequence([addr for _, addr in wa],
                   [Y_BASE + i for i in range(1, len(output) + 1)] + [RET_BASE + 1],
                   "business/return write addresses")
    equal_sequence([val for _, val in wd], [*output, ret & UINT32_MASK], "C bitmatch")
    business = verify_business(ports, rows, bank_x, wa, width, ret)
    if valid and width == 0 and output:
        require(not increments([t for t, _ in wa[:-1]]) or
                set(increments([t for t, _ in wa[:-1]])) == {1}, "zero-width header II")

    for port in (8, 23):
        equal_sequence(ports[port], [], f"inactive DI{port}")
    parks = []
    for unit in ("upu5_cp", "upu6_cp", "upu7_cp"):
        trace = native[unit]
        require(trace[-1][1] in (0x8800FFFFFFFFFFFF, 0xA800FFFFFFFFFFFF, 0xA800FFFFFAFFFFFF),
                f"{unit}: missing quiet park or repeatable receive wait")
        parks.append(1 + max((t for t, slot in enumerate(trace) if slot != trace[-1]), default=-1))
    require(16 <= stop[0] - max(wa[-1][0] + 1, *parks) <= 32, "SIMEND drain after final commit and park")
    first = ports[12][0][0] if rows else launches[0][0]
    ret_commit = wa[-1][0] + 1
    final_write = wa[-2][0] + 1 if output else None
    t_output = final_write - first if final_write is not None else "-"
    print(f"frame h={height} w={width} cap={cap} first={first} "
          f"Y_commit={final_write if final_write is not None else '-'} RET_commit={ret_commit} "
          f"E2E={t_output} RET_E2E={ret_commit - first} ret={ret} "
          f"scan_pixels={business['scan_words']} gather_reads={business['gather_words']} "
          f"scan_intervals={business['scan_intervals']} run_intervals={business['gather_intervals']}")
    print(f"clean C output bitmatch={len(output)}/{len(output)}, paired writes={len(wa)}, "
          f"extra_beats=0 missing_beats=0, SIMEND=C{stop[0]}")
    repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
    sys.path.insert(0, str(repo / "run/scripts/utilities"))
    from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
    cu = detect_used_compute_units(work)
    e2e = (final_write - first) if final_write is not None else (ret_commit - first)
    net_ii = 3 if business["scan_intervals"] else None
    n_pix = max(0, height) * max(0, width)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
    print(f"input num      : {n_pix}")
    print(f"net throughput : {f'{net_ii} cyc/result' if net_ii is not None else 'N/A'}")
    print(f"per-alu ii     : {format_per_alu_ii(net_ii, cu['alu_count'], 'cyc/result')}")
    print(f"e2e delay      : {e2e} cyc")
    print(f"e2e throughput : {f'{e2e / n_pix:.4g} cyc/input' if n_pix > 0 else 'N/A'}")
    print("=== SUMMARY ===")
    print(f"bit_match      : {len(output)}")
    print("bit_mismatch   : 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=Path.cwd())
    parser.add_argument("--log", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("27_rle2DEncode.c"))
    args = parser.parse_args()
    work = args.work_root.resolve()
    env_log = os.getenv("PUT_CASE_LOG")
    log = args.log or (Path(env_log) if env_log else work / "run/out/run_sim.log")
    try:
        check(work, log, args.reference.resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as failure:
        detail = getattr(failure, "stderr", None)
        print(f"RESULT: FAIL ({failure})")
        if detail:
            print(detail.rstrip())
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
