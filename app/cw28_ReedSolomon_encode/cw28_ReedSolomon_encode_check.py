#!/usr/bin/env python3
"""Verify CW28's full RS(15,11) UDM transaction stream and replay archived runs."""
# 修订 2026-11-30，Codex：性能段输出本实现的 uint8 主精度。

import argparse
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CASE = "cw28_ReedSolomon_encode"
JOBS = ((1, 1, 1), (0, 14, 18), (66, 17, 21))
BANK_WORDS = 1024
BANK_BASES = (0x400, 0x800, 0x1000)
CORES = (4, 5, 6, 7)
ROUTES = {10: 20, 11: 15, 12: 22, 26: 8, 27: 9, 28: 11, 32: 10, 48: 14, 49: 13}
UDM_DESTINATIONS = (26, 27, 28, 32, 48, 49)
PARK = 0x8800ffffffffffff
SIMEND = 0x1ef00000000
UADD, AND, XOR, LSHR, NOP = 0, 8, 11, 17, 63


@dataclass(frozen=True)
class Frame:
    job: int
    index: int
    cycle: int
    x: int
    y: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label}[{index}]: got {got!r}, expected {want!r} "
                             f"({len(actual)} entries, expected {len(expected)})")
    raise ValueError(f"{label}: got {len(actual)} entries, expected {len(expected)}")


def image(path):
    words = [int(word, 16) for word in path.read_text(encoding="ascii").split()]
    require(len(words) == BANK_WORDS, f"{path.name}: expected {BANK_WORDS} words")
    return words


def port(path, until):
    """Check the full trace, including pending transactions and both quiet tails."""
    valid = []
    last = -1
    header = None
    with path.open(encoding="ascii") as stream:
        for row in stream:
            if not row.strip():
                continue
            if row.startswith("#"):
                cols = row.lstrip("# ").lower().split()
                if cols in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]):
                    header = cols
                continue
            fields = row.split()
            require(header and len(fields) == 4, f"{path.name}: malformed port row")
            entry = dict(zip(header, fields))
            cycle = int(entry["cyc"])
            require(cycle == last + 1 and entry["vld"] in ("0", "1")
                    and entry["rdy"] in ("0", "1"),
                    f"{path.name}: broken samples at C{cycle}")
            last = cycle
            if entry["vld"] == "1":
                require(entry["rdy"] == "1", f"{path.name}: stalled valid at C{cycle}")
                valid.append((cycle, int(entry["data"], 16)))
    require(last >= until, f"{path.name}: incomplete through SIMEND")
    return valid


def native(path):
    trace = []
    for row in path.read_text(encoding="ascii").splitlines():
        if not row.strip() or row.startswith("#"):
            continue
        cycle, pc, word = row.split()
        require(int(cycle) == len(trace), f"{path.name}: discontinuous at C{cycle}")
        trace.append((int(pc), int(word, 16)))
    require(trace, f"{path.name}: empty Native trace")
    return trace


def check_branches(name, words, trace):
    used = max((i + 1 for i, word in enumerate(words) if word), default=0)
    require(0 < used <= 1024, f"{name}: invalid image extent {used}")
    direct = set()
    relative = set()
    for pc, word in enumerate(words[:used]):
        if not word >> 63:
            continue
        test = (word >> 61) & 1
        destination = (word >> 48) & 511
        if ((word >> 59) & 3) == 2:
            if test:
                relative.add(pc + destination)
            else:
                direct.add(destination)
        if test and ((word >> 57) & 3) == 2:
            direct.add(destination)
    require(all(0 <= pc < used and pc <= 511 for pc in direct)
            and all(0 <= pc < used for pc in relative),
            f"{name}: branch target outside image")
    require(all(0 <= pc < used and words[pc] == word for pc, word in trace),
            f"{name}: executed instruction differs from assembled image")
    print(f"{name} IRAM={used}/1024 direct_targets={sorted(direct)} "
          f"relative_targets={sorted(relative)}")
    return used


def programs(images, out):
    """Bind all active UPT0 Native traces and check the other controllers are parked."""
    traces = {}
    extents = {"uctl": 35, "dsw": 21, "upu4": 153,
               "upu5": 153, "upu6": 153, "upu7": 153}
    for upt in range(4):
        prefix = "" if upt == 0 else f"upt{upt}_"
        for unit in ("uctl", "dsw", "tpu", *(f"upu{c}_cp" for c in range(8)),
                     *(f"upu{c}_dp" for c in range(8))):
            key = unit.removesuffix("_cp")
            name = prefix + unit
            words = image(images / f"{name}_iram_init.hex")
            if unit == "tpu" or unit.endswith("_dp"):
                require(not any(words), f"{name}: unused image is active")
            elif upt == 0 and key in extents:
                trace = native(out / f"{key}_inst.log")
                used = check_branches(name, words, trace)
                require(used == extents[key], f"{name}: unexpected image extent {used}")
                traces[key] = trace
                if key == "dsw":
                    route = sum((word & 0xffffffff) << (32 * i)
                                for i, word in enumerate(words[6:20]))
                    wanted = sum((di + 1) << (6 * do) for do, di in ROUTES.items())
                    require(route == wanted
                            and all(w >> 32 == 0x10 + i for i, w in enumerate(words[6:20]))
                            and all(pc == 20 for pc, _ in trace[20:]),
                            "DSW route words differ or routes change in the business window")
            else:
                parked = 0x81c00000 if unit in {f"upu{c}_cp" for c in range(4)} else PARK
                require(words[0] == parked and not any(words[1:]), f"{name}: not parked")
    ctl = traces["uctl"]
    starts = [cycle for cycle, (_, word) in enumerate(ctl) if word == 0x1500005500]
    ends = [cycle for cycle, (_, word) in enumerate(ctl) if word == SIMEND]
    require(len(starts) == 1 and len(ends) == 1, "UCTL needs one startup and one SIMEND")
    start, end = starts[0], ends[0]
    require(end - start == 1651 and ctl[start + 1][1] == 0x1500000000
            and all(word == PARK for _, word in ctl[end + 1:]),
            "UCTL startup pulse, observation window or stop is invalid")
    return traces, start, end


def frame_schedule(start):
    frames, windows = [], []
    entry = start + 2
    for job, (count, x, y) in enumerate(JOBS):
        if count == 0:
            windows.append((entry, entry + 8))
            entry += 8
            continue
        q = entry + 28
        for i in range(count):
            frames.append(Frame(job, i, q + 2 + 23 * i, x + 11 * i, y + 15 * i))
        entry = q + 23 * count + 10
        windows.append((q, entry))
    return frames, windows, entry


def observe_native(traces, start, end, frames, windows, park):
    """Prove the counter exits and the lane gates match the observed business phases."""
    starts = {
        (4, 0): (UADD, -2, 11), (4, 1): (UADD, 5, 11),
        (5, 0): (UADD, 6, 11), (5, 1): (AND, 5, 11),
        (6, 1): (AND, 24, 4), (7, 0): (UADD, 24, 4), (7, 1): (UADD, 0, 11),
    }
    per_lane = {(core, lane): {} for core in CORES for lane in (0, 1)}
    for f in frames:
        for key, (op, offset, count) in starts.items():
            per_lane[key].update((f.cycle + offset + i, op) for i in range(count))
        per_lane[6, 0].update((f.cycle + 13 + i, XOR) for i in range(11))
        per_lane[6, 0].update((f.cycle + 24 + i, LSHR) for i in range(4))
    for core in CORES:
        trace = traces[f"upu{core}"]
        require(len(trace) > end and trace[start + 2][0] == 2,
                f"M{core}: startup did not reach PC2 at the shared entry")
        modes = [word & 0xffffffff for _, word in trace if word >> 32 == 15]
        exact(f"M{core} fixed ALUC", modes, [0, 0])
        limits = [word & 0xffffffff for _, word in trace if word >> 32 == 0]
        exact(f"M{core} CNT0 limits", limits,
              [19 << 16, 1514 << 16])
        for lo, hi in windows:
            for cycle in range(lo, hi):
                _, word = trace[cycle]
                got = ((word >> 36) & 63, (word >> 42) & 63)
                expected = tuple(per_lane[core, lane].get(cycle, NOP) for lane in (0, 1))
                require(word >> 63 == 1 and got == expected,
                        f"M{core} C{cycle}: wrong lane gates, got {got}, expected {expected}")
        for job, pc, exit_pc in ((0, 58, 60), (2, 135, 137)):
            actual = [(cycle, trace[cycle + 1][0])
                      for cycle, (current, _) in enumerate(trace[:-1]) if current == pc]
            candidates = [f for f in frames if f.job == job]
            expected = [(f.cycle + 19, exit_pc if f == candidates[-1] else pc + 1)
                        for f in candidates]
            exact(f"M{core} frame CNT0 exit", actual, expected)
    for core in CORES:
        trace = traces[f"upu{core}"]
        require(all(pc == 148 and word == PARK for pc, word in trace[park:]),
                f"M{core}: did not silently park after the final job")
    require(16 <= end - max(park, frames[-1].cycle + 30) <= 32, "SIMEND drain after final commit and park")
    print("Verified CNT0 branches, frame overlap and N=0 gates")


def raw_fixture():
    raw = [0] * BANK_WORDS
    raw[1:12] = range(1, 12)
    state = 0x28c0ffee
    for f in range(JOBS[-1][0]):
        for i in range(11):
            if f < 4:
                symbol = (0, 15, int(i == 0), int(i == 10))[f]
            elif f < 20:
                symbol = (i + f - 4) & 15
            else:
                state = (1664525 * state + 1013904223) & 0xffffffff
                symbol = state >> 28
            raw[JOBS[-1][1] + 11 * f + i] = ((0xa5c000 + 16 * f + i) << 8) | symbol
    return raw


def gf_mul(a, b):
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a & 16:
            a ^= 0x13
    return result


def syndromes(data):
    root = 1
    values = []
    for _ in range(4):
        root = gf_mul(root, 2)
        power, syndrome = 1, 0
        for symbol in data:
            syndrome ^= gf_mul(symbol, power)
            power = gf_mul(power, root)
        values.append(syndrome)
    return values


def reference(source, raw, frames):
    """Use the unchanged C for every codeword and for all 176 table entries."""
    byte_ptr = ctypes.POINTER(ctypes.c_uint8)
    with tempfile.TemporaryDirectory(prefix="codex_cw28_c_") as tmp:
        library = Path(tmp) / "reference.so"
        subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-DCASE_NO_MAIN", "-fPIC", "-shared", str(source), "-o", str(library)],
                       check=True)
        lib = ctypes.CDLL(str(library))
        encode = lib.ReedSolomon_encode
        encode.argtypes, encode.restype = (byte_ptr, byte_ptr), None

        def clean(message):
            require(len(message) == 11 and all(0 <= m < 16 for m in message),
                    "clean C input outside GF(16)")
            inp = (ctypes.c_uint8 * 11)(*message)
            out = (ctypes.c_uint8 * 17)(*([0xa5] * 17))
            encode(inp, ctypes.cast(ctypes.byref(out, 1), byte_ptr))
            require(out[0] == out[16] == 0xa5, "clean C wrote outside code[0..14]")
            result = list(out[1:16])
            require(result[:11] == message and syndromes(result) == [0] * 4,
                    "clean C reference is not a valid systematic codeword")
            return result

        codes = [clean([word & 0xff for word in raw[f.x:f.x + 11]]) for f in frames]
        table = [0] * BANK_WORDS
        for i in range(11):
            for m in range(16):
                message = [0] * 11
                message[i] = m
                parity = clean(message)[11:]
                table[1 + 16 * i + m] = int.from_bytes(bytes(parity), "little")
    return codes, table


def check_traffic(out, end, raw, table, codes, frames):
    actual = {di: port(out / f"dsw_di{di}.log", end) for di in set(ROUTES.values())}
    expected = {di: [] for di in actual}
    for frame, code in zip(frames, codes):
        a = frame.cycle
        for i in range(11):
            x, y = frame.x + i, frame.y + i
            m = raw[x] & 255
            off = 1 + 16 * i + m
            expected[8].append((a + i, BANK_BASES[0] + x))
            expected[20].append((a + i + 2, raw[x]))
            expected[15].append((a + i + 2, BANK_BASES[2] + 1 + 16 * i))
            expected[10].append((a + i + 8, BANK_BASES[2] + off))
            expected[22].append((a + i + 10, table[off]))
            expected[9].append((a + i + 7, BANK_BASES[1] + y))
            expected[11].append((a + i + 7, code[i]))
        for j in range(4):
            expected[14].append((a + 26 + j, BANK_BASES[1] + frame.y + 11 + j))
            expected[13].append((a + 26 + j, code[11 + j]))
    for di, sequence in expected.items():
        exact(f"DI{di} full stream", actual[di], sequence)
    for dest in UDM_DESTINATIONS:
        src = ROUTES[dest]
        exact(f"DSW DI{src}/DO{dest} routed handshake",
              port(out / f"dsw_do{dest}.log", end), actual[src])

    writes = sorted(actual[9] + actual[14])
    require(all(a[0] < b[0] for a, b in zip(writes, writes[1:])),
            "MB1 write contention")
    received = {addr & 1023: word for (_, addr), (_, word) in
                zip(actual[9] + actual[14], actual[11] + actual[13])}
    for frame in frames:
        require(syndromes([received[frame.y + i] for i in range(15)]) == [0] * 4,
                f"MWD syndromes at output offset {frame.y}")

    match = len(writes)
    for job, (n, _, _) in enumerate(JOBS):
        current = [f for f in frames if f.job == job]
        if not current:
            print(f"job={job} n=0 business reads=0 table reads=0 writes=0")
            continue
        for f in current:
            a = f.cycle
            print(f"frame job={job} index={f.index} first_MRA=C{a} last_MRA=C{a+10} "
                  f"sys_pair=C{a+7}..C{a+17} parity_pair=C{a+26}..C{a+29} "
                  f"last_commit=C{a+30} e2e=30")
        first, last = current[0].cycle, current[-1].cycle + 30
        print(f"job={job} n={n} first_MRA=C{first} last_commit=C{last} T={last-first} "
              f"T/(11*n)={(last-first)/(11*n):.6f}")
    repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
    sys.path.insert(0, str(repo / "run/scripts/utilities"))
    from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
    cu = detect_used_compute_units(out.parent.parent)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : uint8")
    print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
    print("input num      : 11")
    print("net throughput : 1 cyc/result (consecutive frame II=23 cyc/frame)")
    print(f"per-alu ii     : {format_per_alu_ii(1, cu['alu_count'], 'cyc/result')}")
    print("e2e delay      : 30 cyc (first original MRA to last SRAM commit, default 1 frame)")
    print(f"e2e throughput : {30 / 11:.4g} cyc/input")
    print(f"written_code_words={match}, 4 syndromes/frame=0")
    print(f"extra_beats=0 missing_beats=0 stalled_business_beats=0 SIMEND=1 at C{end}")
    print("=== SUMMARY ===")
    print(f"bit_match      : {match}")
    print("bit_mismatch   : 0")


def run_check(root, source, console):
    images = root / "run" / "in"
    out = root / "run" / "out"
    text = console.read_text(encoding="utf-8", errors="replace")
    require(not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time",
                          text, re.I),
            "software model reported an error")
    require(re.search(r"^-case\s*:\s*" + CASE + r"\s*$", text, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", text, re.M)
            and text.count(">> Simulation Start") == text.count(">> Simulation End") == 1
            and re.search(r"Verilog \$finish", text), "missing case/model binding or model completion")
    traces, start, end = programs(images, out)
    frames, windows, park = frame_schedule(start)
    observe_native(traces, start, end, frames, windows, park)
    raw = image(images / "udm_mb0_init.hex")
    exact("MB0 original fixture words", raw, raw_fixture())
    exact("MB1 initial zeros", image(images / "udm_mb1_init.hex"), [0] * BANK_WORDS)
    codes, table = reference(source, raw, frames)
    exact("MB2 static GF products and zero padding", image(images / "udm_mb2_init.hex"), table)
    check_traffic(out, end, raw, table, codes, frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="isolated run root or archive with run/in and run/out")
    args = parser.parse_args()
    source = Path(__file__).resolve().with_name(f"{CASE}.c")
    if args.run_dir is None:
        root = next(p for p in source.parents if (p / "run_all.py").is_file())
        console = Path(os.environ.get("PUT_CASE_LOG", root / "run/out/run_sim.log"))
    else:
        root = args.run_dir.resolve()
        console = root / "run/out/run_sim.log"
        if (root / source.name).is_file():
            source = root / source.name
    try:
        run_check(root, source, console)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"RESULT         : FAIL ({exc})")
        return 1
    print("RESULT         : PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
