#!/usr/bin/env python3
"""Check the original C results, complete business UDM transactions."""
# 修订 2026-11-30，Codex：性能段输出 int32 主精度和 Mixed/UPT0 部署。

import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import tempfile


CASE = "cw26_rleDecode"
DEPTH = 1024
WORD_MASK = 0xFFFFFFFF
VALUE, COUNT, SEED, OUTPUT, RETURN = [1 << (10 + bank) for bank in range(5)]
ROUTES = {
    26: 8, 10: 20, 0: 10, 1: 11, 9: 11, 13: 11, 15: 11,
    27: 0, 28: 1, 32: 9, 12: 22, 35: 13, 14: 23, 36: 14, 37: 15,
}
PARK = 0x8A00FFFFFFFFFFFF
HEAVY_PARK = 0x81800000
SIMEND = 0x000001EF00000000
START = 0x0000001500005501
DEFAULT_INPUT = (-5, 3, 99, 0, 42, -2, 0, 1, 7, 4, -2147483648, 2, 11, 5, 27, 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label} entry {index}: got {got!r}, expected {want!r}")
    raise ValueError(f"{label}: got {len(actual)} entries, expected {len(expected)}")


def read_words(path):
    return [int(word, 16) for word in path.read_text(encoding="ascii").split()]


def signed(word):
    require(0 <= word <= WORD_MASK, f"not a 32-bit word: {word}")
    return ctypes.c_int32(word).value


def load_frame(images, output_dir):
    parameters = read_words(output_dir / f"{CASE}_parameters.txt")
    require(len(parameters) == 2, "frame must record pairs and out_cap")
    pairs, cap = map(signed, parameters)
    scan = pairs if pairs > 0 and cap > 0 else 0
    require(scan == 0 or (scan <= DEPTH - 2 and cap <= DEPTH - 2), "invalid frame capacity")

    banks = [read_words(images / f"udm_mb{bank}_init.hex") for bank in range(5)]
    require(all(len(bank) == DEPTH for bank in banks), "incomplete UDM bank images")
    interleaved = [word for pair in zip(banks[0][1:scan+1], banks[1][1:scan+1]) for word in pair]
    fixture_path = images / f"{CASE}_frame.txt"
    if fixture_path.exists():
        exact("selected raw fixture", parameters + interleaved, read_words(fixture_path))
    else:
        exact("default frame", parameters + interleaved,
              [8, 12] + [word & WORD_MASK for word in DEFAULT_INPUT])

    for bank in range(2):
        require(banks[bank][0] == 0 and banks[bank][scan+1:] == [0]*(DEPTH-scan-1),
                f"input bank {bank} zero padding")
    exact("initial seed bank", banks[2], [0]*DEPTH)
    exact("initial output bank", banks[3], [0]*DEPTH)
    exact("initial return bank", banks[4], [0]*DEPTH)
    return pairs, cap, scan, interleaved, banks


def reference(pairs, cap, scan, words):
    source = Path(__file__).with_name("26_rleDecode.c")
    with tempfile.TemporaryDirectory(prefix="codex_cw26_reference_") as folder:
        library = Path(folder) / "reference.so"
        subprocess.run([
            "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-DCASE_NO_MAIN", str(source), "-o", str(library),
        ], check=True, capture_output=True, text=True)
        decode = ctypes.CDLL(str(library)).rleDecode
        pointer = ctypes.POINTER(ctypes.c_int32)
        decode.argtypes = (pointer, ctypes.c_int32, pointer, ctypes.c_int32)
        decode.restype = ctypes.c_int32
        raw = (ctypes.c_int32 * len(words))(*(signed(word) for word in words))
        temp = (ctypes.c_int32 * DEPTH)()
        count = decode(raw, pairs, temp, cap)
        require(0 <= count <= max(cap if scan else 0, 0), "C wrote outside its capacity")
        decoded = [temp[j] & WORD_MASK for j in range(count)]

        # Prefix counts from the same independent C distinguish adjacent equal-valued runs.
        boundaries = []
        indices = []
        previous = 0
        for p in range(scan):
            end = decode(raw, p+1, temp, cap)
            require(previous <= end <= count, f"invalid C prefix at pair {p}")
            if end > previous:
                boundaries.append((p, previous+1))
                indices.extend([p] * (end-previous))
            previous = end
        require(previous == count, "C prefix counts do not cover frame")
        return decoded, boundaries, indices


def port_events(out, name, through):
    trace = out / f"dsw_{name}.log"
    result = []
    with trace.open(encoding="ascii") as handle:
        header = handle.readline().lstrip("# ").lower().split()
        require(header in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]),
                f"{name}: unknown monitor layout")
        time_idx, valid_idx, data_idx, ready_idx = (header.index(x) for x in ("cyc", "vld", "data", "rdy"))
        length = 0
        for cycle, line in enumerate(handle):
            fields = line.split()
            require(len(fields) == 4 and int(fields[time_idx]) == cycle, f"{name}: missing cycle {cycle}")
            valid, ready = fields[valid_idx], fields[ready_idx]
            require(valid in ("0", "1") and ready in ("0", "1"), f"{name}: invalid handshake at C{cycle}")
            if valid == "1":
                require(ready == "1", f"{name}: stalled at C{cycle}")
                result.append((cycle, int(fields[data_idx], 16)))
            length = cycle+1
    require(length > through, f"{name}: trace ends before UCTL")
    return result


def program_image(images, name, limit):
    image = read_words(images / f"{name}_iram_init.hex")
    used = max((i+1 for i, word in enumerate(image) if word), default=0)
    require(len(image) == DEPTH and 0 < used <= limit, f"{name}: image depth/size {len(image)}/{used}")
    return image[:used]


def native_targets(name, image):
    targets = set()
    for pc, word in enumerate(image):
        if not (word >> 63):
            continue
        status = (word >> 61) & 1
        address = (word >> 48) & 511
        if (word >> 59) & 3 == 2:
            targets.add(pc+address if status else address)
        if status and (word >> 57) & 3 == 2:
            targets.add(address)
    require(all(0 <= dest < len(image) and dest <= 511 for dest in targets),
            f"{name}: branch outside loaded low region")
    return targets


def instruction_trace(out, name, image, dp_image=None):
    trace = []
    with (out / f"{name}_inst.log").open(encoding="ascii") as handle:
        require(handle.readline().startswith("# cyc"), f"{name}: missing instruction header")
        for cycle, line in enumerate(handle):
            fields = line.split()
            require(len(fields) == (5 if dp_image is not None else 3) and int(fields[0]) == cycle,
                    f"{name}: broken instruction trace at C{cycle}")
            pc, word = int(fields[1]), int(fields[2], 16)
            require(0 <= pc < len(image) and word == image[pc], f"{name}: image mismatch at C{cycle}")
            if dp_image is not None:
                dp_pc, dp_word = int(fields[3]), int(fields[4], 16)
                require(0 <= dp_pc < len(dp_image) and dp_word == dp_image[dp_pc],
                        f"{name}: DP image mismatch at C{cycle}")
            trace.append(word)
    require(trace, f"{name}: empty instruction trace")
    return trace


def check_programs(images, out, scan, count):
    for upt in range(4):
        prefix = "" if upt == 0 else f"upt{upt}_"
        for core in range(8):
            if upt != 0 or 0 < core < 4:
                name = f"{prefix}upu{core}_cp"
                exact(name, program_image(images, name, 1), [HEAVY_PARK if core < 4 else PARK])
            if upt != 0 or core != 0:
                dp = read_words(images / f"{prefix}upu{core}_dp_iram_init.hex")
                require(len(dp) == DEPTH and not any(dp), f"{prefix}upu{core} unexpected DP")
        if upt != 0:
            for name in ("uctl", "dsw"):
                exact(prefix+name, program_image(images, prefix+name, 1), [PARK])
        tpu = read_words(images / f"{prefix}tpu_iram_init.hex")
        require(len(tpu) == DEPTH and not any(tpu), f"{prefix}tpu is active")

    used = {}
    high = {}
    ctl = None
    parks = []
    for name, limit in (("uctl", 56), ("dsw", 15), ("upu4", 304),
                        ("upu5", 192), ("upu6", 160), ("upu7", 176)):
        key = f"{name}_cp" if name.startswith("upu") else name
        image = program_image(images, key, limit)
        jumps = native_targets(name, image)
        used[name] = len(image)
        high[name] = max(jumps, default=0)
        trace = instruction_trace(out, name, image)
        if name == "uctl":
            ctl = trace
        elif name == "dsw":
            expected = sum((di+1) << (6*do) for do, di in ROUTES.items())
            words = [((16+i) << 32) | ((expected >> (32*i)) & WORD_MASK) for i in range(14)]
            exact("static DSW image", image, words + [PARK])
            exact("static DSW execution", trace, words + [PARK]*(len(trace)-14))
        else:
            require(trace[-1] == PARK, f"{name}: missing terminal park")
            parks.append(1 + max(t for t, word in enumerate(trace) if word != PARK))
            modes = [word & WORD_MASK for word in trace if word >> 32 == 15]
            exact(f"{name} lane mode", modes, [0x200 if name == "upu6" else 0])

    cp = program_image(images, "upu0_cp", 128)
    dp = program_image(images, "upu0_dp", 48)
    for word in cp:
        require((word & 1023) < len(dp), "H0 CP refers to unloaded DP")
        if word >> 31:
            mode = (word >> 28) & 3
            select0, select1 = (word >> 22) & 7, (word >> 25) & 7
            selected = (select0,) if mode == 0 else (select1,) if mode == 1 else (select0, select1)
            if 0 in selected:
                require(((word >> 12) & 1023) < len(cp), "H0 CP jump outside image")
    heavy = instruction_trace(out, "upu0", cp, dp)
    parks.append(1 + max(t for t, word in enumerate(heavy) if word != heavy[-1]))
    used.update(heav_cp=len(cp), heav_dp=len(dp))

    require(ctl is not None and ctl.count(START) == 1, "UCTL must launch once")
    start = ctl.index(START)
    ends = [cycle for cycle, word in enumerate(ctl) if word == SIMEND]
    exact("UCTL single SIMEND", ends, [start+132+10*scan+count])
    require(all(word == PARK for word in ctl[ends[0]+1:]), "UCTL must park after SIMEND")
    last_commit = start + 108 + 10*scan + count
    require(16 <= ends[0] - max(last_commit, *parks) <= 32, "SIMEND drain after final commit and park")
    print("IRAM " + " ".join(f"{name}={n}/1024" for name,n in used.items()))
    print(f"Native max direct target={max(high.values())}, START=C{start}, SIMEND=C{ends[0]}")
    return start, len(ctl)-1, ends[0]


def indexed(start, values, step=1):
    return [(start+step*i, value) for i, value in enumerate(values)]


def check_traffic(out, scan, decoded, bounds, owner, banks, launch, last_cycle):
    origin = launch + 64
    z = origin + 5 + 10*scan
    count = len(decoded)
    expansion = z + 23
    first_write = expansion + 14
    return_write = z + 38 + count

    for p, slot in bounds:
        banks[2][slot] = VALUE + p + 1

    ports = {}
    for name in ("di0", "di1", "di8", "di9", "di10", "di11", "di13", "di14", "di15",
                 "di20", "di22", "di23", "do0", "do1", "do26", "do27", "do28", "do32"):
        ports[name] = port_events(out, name, last_cycle)

    # The fixed model records destination samples for these routes. p4 is checked
    # at both source handshakes and the static route configuration.
    for snk, src in {"do0":"di10", "do1":"di11", "do26":"di8", "do27":"di0",
                     "do28":"di1", "do32":"di9"}.items():
        exact(f"route {src}/{snk}", ports[snk], ports[src])

    count_reads = indexed(origin, (COUNT+i for i in range(1, scan+1)), 10)
    count_returns = indexed(origin+2, banks[1][1:scan+1], 10)
    exact("count read requests", ports["di8"], count_reads)
    exact("count read returns", ports["di20"], count_returns)

    scratch_addr = [(origin+20+10*p, SEED+slot) for p, slot in bounds]
    scratch_data = [(origin+20+10*p, VALUE+p+1) for p, _ in bounds]
    exact("seed MWA", ports["di0"], scratch_addr)
    exact("seed MWD", ports["di1"], scratch_data)
    exact("seed reads", ports["di9"], indexed(expansion, (SEED+i for i in range(1, count+1))))
    exact("seed MRD", ports["di22"], indexed(expansion+2, banks[2][1:count+1]))
    exact("indirect value reads", ports["di13"], indexed(expansion+7, (VALUE+p+1 for p in owner)))
    exact("value MRD", ports["di23"], indexed(expansion+9, decoded))

    write_addresses = indexed(first_write, (OUTPUT+i for i in range(1, count+1)))
    write_data = indexed(first_write, decoded)
    exact("output and return MWA", ports["di14"], write_addresses + [(return_write, RETURN+1)])
    exact("output and return MWD / clean C", ports["di15"], write_data + [(return_write, count)])
    exact("length broadcast tail", [(cycle, word) for cycle, word in ports["di11"] if cycle > z],
          [(z+9, count)])

    output_commits = [cycle+1 for cycle, _ in write_addresses]
    seed_commit = scratch_addr[-1][0]+1 if scratch_addr else None
    return_commit = return_write+1
    total = output_commits[-1]-origin if output_commits else None
    if scan > 1:
        exact("scan steady interval",
              [b[0]-a[0] for a,b in zip(count_reads,count_reads[1:])], [10]*(scan-1))
    if count > 1:
        exact("output steady interval",
              [b-a for a,b in zip(output_commits,output_commits[1:])], [1]*(count-1))
    print(f"P={scan} O={count}: C bitmatch={count}/{count}, seed writes={len(bounds)}, "
          f"paired writes={len(bounds)+count+1}, extra_beats=0 missing_beats=0")
    print(f"timing first_count={origin if scan else '-'} last_seed_commit={seed_commit} "
          f"first_output_commit={output_commits[0] if count else '-'} "
          f"last_output_commit={output_commits[-1] if count else '-'} return_commit={return_commit}")
    print(f"end_to_end={total if count else '-'} cycles "
          f"to_return={return_commit-(origin if scan else launch)} cycles "
          f"scan_II={10 if scan > 1 else '-'} (bound 6) output_II={1 if count > 1 else '-'} (bound 1)")
    import sys
    repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
    sys.path.insert(0, str(repo / "run/scripts/utilities"))
    from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
    cu = detect_used_compute_units(out.parent.parent)
    e2e = total if count else (return_commit - (origin if scan else launch))
    net_ii = 1 if count > 1 else None
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print("core           : Mixed/UPT0")
    print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
    print(f"input num      : {count}")
    print(f"net throughput : {f'{net_ii} cyc/result' if net_ii is not None else 'N/A'}")
    print(f"per-alu ii     : {format_per_alu_ii(net_ii, cu['alu_count'], 'cyc/result')}")
    print(f"e2e delay      : {e2e} cyc")
    print(f"e2e throughput : {f'{e2e / count:.4g} cyc/input' if count > 0 else 'N/A'}")
    print("=== SUMMARY ===")
    print(f"bit_match      : {count}")
    print("bit_mismatch   : 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path.cwd(),
                        help="root containing run/in and run/out, including an archived run")
    base = parser.parse_args().run_dir
    images, out = base / "run/in", base / "run/out"
    try:
        console = Path(os.environ.get("PUT_CASE_LOG", out / "run_sim.log")).read_text(encoding="utf-8")
        require(re.search(r"^-case\s*:\s*" + CASE + r"\s*$", console, re.M)
                and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", console, re.M)
                and console.count(">> Simulation Start") == console.count(">> Simulation End") == 1
                and not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time", console, re.I),
                "missing case/model binding or clean simulator completion")
        pairs, cap, scan, words, banks = load_frame(images, out)
        decoded, bounds, owner = reference(pairs, cap, scan, words)
        launch, last_cycle, _ = check_programs(images, out, scan, len(decoded))
        check_traffic(out, scan, decoded, bounds, owner, banks, launch, last_cycle)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(error)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr)
        print("RESULT        : FAIL")
        return 1
    print("RESULT        : PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
