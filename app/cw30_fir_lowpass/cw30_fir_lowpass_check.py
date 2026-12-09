#!/usr/bin/env python3
"""Check II=1 FIR wraparound, high-tap stream, business reads and paired writes."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PARK = 0x8A00FFFFFFFFFFFF
PARK_HEAVY = 0x81C00000
PARK_HEAVY_ACTIVE = 0x81800000
SIMEND = 0x1EF00000000
GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF
ACTIVE_HEAVY = (0,)
ACTIVE_MEDM = (5, 6)

CASE = "cw30_fir_lowpass"
PITCH = 96
DESC = 8
FINAL_SLOT_TICKS = 164
START_PULSE = 0x1500001401
BASE0, BASE1, BASE2 = 0x400, 0x800, 0x1000
# DO -> DI static routes: H0.TX0(0)->MRA(26), H0.TX1(1)->MWA(27), MRD(20)->H0/M5/M6.RX0(0,10,12),
#                         M5.TX1(11)->M6.RX1(13), M6.TX1(13)->MWD(28)
ROUTES = {0: 20, 10: 20, 12: 20, 13: 11, 26: 0, 27: 1, 28: 13}
FRAMES = (
    (16, 4, (1, 2, -3, 4)),
    (64, 4, (2147483647, -17, 1073741825, -29)),
    (9, 1, (-3, 121, -31, 5)),
    (6, 0, (5, 7, 11, 13)),
    (1, 4, (3, -2, 5, 9)),
    (0, 4, (1, 2, 3, 4)),
    (7, 2, (-7, 11, 97, -51)),
    (7, 3, (5, 7, -11, 211)),
    (5, -2, (7, 11, 19, 23)),
    (-2, 4, (5, -2, 3, 11)),
)
DEFAULT = (2, -3, 4, 1, -5, 6, 0, -2, 7, 3, -1, 8, -4, 5, 2, -6)
EXTREME = (-(1 << 31), (1 << 31) - 1, -1, 0, 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label} at {index}: {got!r} != {want!r} (length {len(actual)}/{len(expected)})")
    raise ValueError(f"{label}: length {len(actual)}/{len(expected)}")


def words(path):
    return [int(word, 16) for word in path.read_text(encoding="ascii").split()]


def handshakes(path, through):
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
            require(cycle == last + 1 and row["vld"] in ("0", "1") and row["rdy"] in ("0", "1"),
                    f"{path.name}: invalid or missing row at C{cycle}")
            last = cycle
            if row["vld"] == "1":
                require(row["rdy"] == "1", f"{path.name}: blocked at C{cycle}")
                events.append((cycle, int(row["data"], 16)))
    require(last >= through, f"{path.name}: trace ends before SIMEND")
    return events


def native_trace(path, image, used):
    trace = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            cycle, address, word = line.split()
            pc, instruction = int(address), int(word, 16)
            require(int(cycle) == len(trace) and 0 <= pc < used and instruction == image[pc],
                    f"{path.name}: incomplete trace or image mismatch at C{cycle}")
            trace.append((pc, instruction))
    require(trace, f"{path.name}: empty trace")
    return trace


def heavy_trace(path, cp_image, cp_used, dp_image, dp_used):
    trace = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            require(len(parts) == 5, f"{path.name}: malformed heavy row")
            cyc, cp_pc, cp_w, dp_pc, dp_w = (
                int(parts[0]), int(parts[1]), int(parts[2], 16), int(parts[3]), int(parts[4], 16)
            )
            require(cyc == len(trace) and 0 <= cp_pc < cp_used and cp_w == cp_image[cp_pc]
                    and 0 <= dp_pc < dp_used and dp_w == dp_image[dp_pc],
                    f"{path.name}: trace/image mismatch at C{cyc}")
            trace.append((cp_pc, cp_w, dp_pc, dp_w))
    require(trace, f"{path.name}: empty heavy trace")
    return trace


def inspect_medm_image(image):
    require(len(image) == 1024, "wrong number of words in medm image")
    used = max((index + 1 for index, word in enumerate(image) if word), default=0)
    require(0 < used <= 1024, "invalid active medm image size")
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not (word >> 63):
            continue
        cond, on_false, on_true = (word >> 61) & 1, (word >> 59) & 3, (word >> 57) & 3
        value = (word >> 48) & 511
        if on_false == 2:
            targets.add(pc + value if cond else value)
        if cond and on_true == 2:
            targets.add(value)
    require(all(0 <= target < used for target in targets), "medm jump outside effective image")
    return used, sorted(targets)


def inspect_heavy_images(cp_image, dp_image):
    require(len(cp_image) == 1024 and len(dp_image) == 1024, "wrong heavy image size")
    cp_used = max((i + 1 for i, w in enumerate(cp_image) if w), default=0)
    dp_used = max((i + 1 for i, w in enumerate(dp_image) if w), default=0)
    require(0 < cp_used <= 1024 and 0 < dp_used <= 1024, "invalid active heavy image size")
    for pc, word in enumerate(cp_image[:cp_used]):
        dppc = word & 0x3FF
        require(dppc < dp_used, f"H0 CP[{pc}] references DP[{dppc}] >= {dp_used}")
        if word >> 31:
            val = (word >> 12) & 0x3FF
            m01 = (word >> 25) & 7
            m00 = (word >> 22) & 7
            if m00 == 0:
                require(val < cp_used, f"H0 CP[{pc}] M00_ADDR {val} >= {cp_used}")
            if m01 == 0 and ((word >> 28) & 3) != 0:
                require(val < cp_used, f"H0 CP[{pc}] M01_ADDR {val} >= {cp_used}")
    return cp_used, dp_used


def control_and_routes(images, out, routes, medm_modes):
    traces = {}
    # Verify Heavy H0 CP + DP
    h0_cp = words(images / "upu0_cp_iram_init.hex")
    h0_dp = words(images / "upu0_dp_iram_init.hex")
    cp_used, dp_used = inspect_heavy_images(h0_cp, h0_dp)
    traces["upu0"] = heavy_trace(out / "upu0_inst.log", h0_cp, cp_used, h0_dp, dp_used)
    print(f"upu0 CP_IRAM={cp_used}/1024 DP_IRAM={dp_used}/1024")
    # Verify UCTL, DSW, Medm M5 & M6
    for unit in ("uctl", "dsw", *(f"upu{x}" for x in medm_modes)):
        suffix = "_cp" if unit.startswith("upu") else ""
        image = words(images / f"{unit}{suffix}_iram_init.hex")
        used, targets = inspect_medm_image(image)
        trace = native_trace(out / f"{unit}_inst.log", image, used)
        traces[unit] = trace
        print(f"{unit} IRAM={used}/1024 targets={targets}")
        if unit == "dsw":
            encoded = sum((word & MASK) << (32 * i) for i, word in enumerate(image[:14]))
            exact("DSW route", encoded, sum((di + 1) << (6 * do) for do, di in routes.items()))
            require(all(word >> 32 == 16 + i for i, word in enumerate(image[:14]))
                    and image[14] == PARK
                    and [pc for pc, _ in trace[:14]] == list(range(14))
                    and all(pc == 14 for pc, _ in trace[14:]),
                    "DSW must adopt a static route")
        elif unit.startswith("upu"):
            mode_writes = [word & MASK for _, word in trace if word >> 32 == 15]
            exact(f"{unit} integer lane modes", mode_writes, [medm_modes[int(unit[3:])]])
    # Verify all 76 IRAM images across UPT0..3 (unused cores parked, unused DP/TPU zeroed)
    iram_count = 0
    for upt in range(4):
        pfx = "" if upt == 0 else f"upt{upt}_"
        for unit in (
            "uctl", "dsw", "tpu",
            *(f"upu{c}_cp" for c in range(8)),
            *(f"upu{c}_dp" for c in range(8)),
        ):
            name = pfx + unit
            img = words(images / f"{name}_iram_init.hex")
            require(len(img) == 1024, f"{name}: IRAM image must contain 1024 words")
            iram_count += 1
            if unit == "tpu":
                require(not any(img), f"{name}: unused TPU IRAM has active instructions")
            elif unit.endswith("_dp"):
                core = int(unit[3])
                if not (upt == 0 and core in ACTIVE_HEAVY):
                    require(not any(img), f"{name}: unused DP IRAM has active instructions")
            elif unit in ("uctl", "dsw"):
                if upt != 0:
                    require(img[0] == PARK and not any(img[1:]), f"{name}: not parked")
            else:
                core = int(unit[3])
                if core < 4:
                    if not (upt == 0 and core in ACTIVE_HEAVY):
                        require(img[0] == PARK_HEAVY and not any(img[1:]), f"{name}: Heavy not parked")
                elif not (upt == 0 and core in ACTIVE_MEDM):
                    require(img[0] == PARK and not any(img[1:]), f"{name}: Medm not parked")
    require(iram_count == 76, f"expected 76 IRAM images, checked {iram_count}")
    ctl = traces["uctl"]
    ends = [i for i, (_, word) in enumerate(ctl) if word == SIMEND]
    require(len(ends) == 1 and all(word == PARK for _, word in ctl[ends[0] + 1:]),
            "UCTL must reach one SIMEND and park")
    end = ends[0]
    for unit, trace in traces.items():
        require(len(trace) > end, f"{unit}: trace ends before SIMEND C{end}")
    ports = {di: handshakes(out / f"dsw_di{di}.log", end) for di in set(routes.values())}
    monitored = {0, 1, 4, 6, 26, 27, 28, 32, 38, 48, 49, 52, 55, 58}
    for do in routes.keys() & monitored:
        di = routes[do]
        exact(f"DSW DI{di}/DO{do}", handshakes(out / f"dsw_do{do}.log", end), ports[di])
    return traces, end, ports


def run_binding(log, case):
    source = log.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*" + case + r"\s*$", source, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", source, re.M),
            "case or upc_noVCD.vrl run identity mismatch")
    body = source.split("======== [4/5] run_sim ========", 1)[-1].split("======== [5/5]", 1)[0]
    require(">> Simulation Start" in body and ">> Simulation End" in body
            and not re.search(r"%Er" r"ror|%Warning|FATAL|Assertion failed|Reached max sim time|not found",
                              body, re.I), "incomplete simulation or model diagnostic")


def locations():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    args = parser.parse_args()
    current = Path(__file__).resolve().parent
    if args.directory:
        root = args.directory.resolve()
        source = root if (root / (CASE + ".c")).is_file() else current
        log = root / "run/out/run_sim.log"
    else:
        root = next(p for p in current.parents if (p / "run_all.py").is_file())
        source = current
        log = Path(os.environ.get("PUT_CASE_LOG", root / "run/out/run_sim.log"))
    return root, source, log


def shared_reference(source, tmp, *inputs, extra=()):
    library = Path(tmp) / "reference.so"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DCASE_NO_MAIN", "-shared", "-fPIC",
                    *(str(source / name) for name in inputs), *extra, "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))


def fixture():
    params, x = [0] * 1024, [0xBAADF00D] * 1024
    for g, (n, taps, weights) in enumerate(FRAMES):
        params[g * DESC:g * DESC + 6] = [v & MASK for v in (n, taps, *weights)]
        values = list(DEFAULT) if g == 0 else [(37 * i + 101 * g) % 301 - 150 for i in range(n)]
        if g == 1:
            values[:5] = EXTREME
        for i, value in enumerate(values):
            x[g * PITCH + 1 + i] = value & MASK
    return params, x


def references(source, x):
    with tempfile.TemporaryDirectory(prefix="codex_cw30_ref_") as tmp:
        c = shared_reference(source, tmp, CASE + ".c").fir_lowpass
        ptr = ctypes.POINTER(ctypes.c_int32)
        c.argtypes = (ptr, ctypes.c_int32, ptr, ctypes.c_int32, ptr)
        c.restype = None
        raw = (ctypes.c_uint32 * 1024)(*x)
        result = []
        for g, (n, taps, b) in enumerate(FRAMES):
            data = ctypes.cast(ctypes.byref(raw, 4 * (g * PITCH + 1)), ptr)
            out = (ctypes.c_uint32 * (max(n, 0) + 2))(*([GUARD] * (max(n, 0) + 2)))
            target = ctypes.cast(ctypes.byref(out, 4), ptr)
            coefs = (ctypes.c_int32 * 4)(*b)
            c(data if n > 0 and taps > 0 else None, n, coefs if taps > 0 else None, taps, target)
            exact(f"C frame {g} guard words", [out[0], out[-1]], [GUARD, GUARD])
            result.append(list(out[1:-1]))
    return result


def check_frame(g, desc_start, x_reads, source_data, expected, b_stream, pairs):
    n, taps, b = FRAMES[g]
    base = g * PITCH + 1
    f = desc_start - 4  # desc_MRA starts at F+4; first x MRA at F+48
    active = len(x_reads)
    if active:
        exact(f"frame {g} II=1 read cadence", [c for c, _ in x_reads], [f + 48 + i for i in range(n)])
    coeff = [v if j < taps else 0 for j, v in enumerate(b)]

    def sample(i):
        return source_data[base + i] if i >= 0 else 0

    for i, (t, _) in enumerate(x_reads):
        b_hi = (coeff[3] * sample(i - 3) + coeff[2] * sample(i - 2)) & MASK
        y_ref = (b_hi + coeff[1] * sample(i - 1) + coeff[0] * sample(i)) & MASK
        exact(f"frame {g} index {i} split-stage reference vs clean C", y_ref, expected[i])
        b_stream.append((t + 5, b_hi))

    for i, y in enumerate(expected):
        pairs.append((f + 60 + i, BASE2 + base + i, y))

    if n <= 0:
        print(f"frame={g} n={n} taps={taps} desc_MRA={desc_start} x_reads=0 writes=0")
        return None
    first = x_reads[0][0] if active else desc_start
    commit = f + 61 + (n - 1)
    ii = 1 if n > 1 else "NA"
    print(f"frame={g} n={n} taps={taps} desc_MRA={desc_start} first_timed_MRA={first} "
          f"x_reads={active} first_pair={f + 60} last_pair={commit - 1} last_commit={commit} "
          f"e2e={commit - first} II={ii}")
    return commit - first


def verify(root, source):
    image, out = root / "run/in", root / "run/out"
    traces, end, ports = control_and_routes(image, out, ROUTES, {5: 0, 6: 0})
    params, x = fixture()
    exact("descriptor and true coefficients", words(image / "udm_mb0_init.hex"), params)
    exact("x input bank", words(image / "udm_mb1_init.hex"), x)
    exact("output bank initial zeros", words(image / "udm_mb2_init.hex"), [0] * 1024)
    expected = references(source, x)
    all_reads, return_words = [], []
    for g, (n, taps, _) in enumerate(FRAMES):
        active = max(n, 0) if taps > 0 else 0
        all_reads += list(range(BASE0 + g * DESC, BASE0 + g * DESC + 6))
        all_reads += list(range(BASE1 + g * PITCH + 1, BASE1 + g * PITCH + 1 + active))
        return_words += params[g * DESC:g * DESC + 6] + x[g * PITCH + 1:g * PITCH + 1 + active]
    reads, wa, wd, b_di11 = ports[0], ports[1], ports[13], ports[11]
    exact("all MRA (descriptors and one x read per active sample)",
          [addr for _, addr in reads], all_reads)
    exact("MWA/MWD pairing", [c for c, _ in wa], [c for c, _ in wd])
    pos = 0
    b_stream = []
    pair = []
    delays = []
    for g, ((n, taps, _), answer) in enumerate(zip(FRAMES, expected)):
        begin = reads[pos][0]
        active = max(n, 0) if taps > 0 else 0
        exact(f"frame {g} six descriptor ticks", [t for t, _ in reads[pos:pos + 6]], list(range(begin, begin + 6)))
        frame_data = reads[pos + 6:pos + 6 + active]
        delays.append(check_frame(g, begin, frame_data, x, answer, b_stream, pair))
        pos += 6 + active
    exact("M5->M6 high-tap partial stream (DI11)", b_di11, b_stream)
    exact("all actual MWA/MWD and C words",
          [(tick, addr, data) for (tick, addr), (_, data) in zip(wa, wd)], pair)
    exact("all business MRD", ports[20], [(c + 2, v) for (c, _), v in zip(reads, return_words)])

    pulses = [t for t, (_, word) in enumerate(traces["uctl"]) if word == START_PULSE]
    exact("cold start and one pulse per frame", len(pulses), len(FRAMES) + 1)
    exact("final runtime frame slot", end - pulses[-1], FINAL_SLOT_TICKS)
    parks = []
    for core in (*ACTIVE_HEAVY, *ACTIVE_MEDM):
        park = PARK_HEAVY_ACTIVE if core in ACTIVE_HEAVY else PARK
        trace = traces[f"upu{core}"]
        last_active = max((t for t, (_, word, *_) in enumerate(trace) if word != park), default=-1)
        require(last_active + 1 < end, f"UPU{core}: missing final park before SIMEND")
        parks.append(last_active + 1)
    last_commit = wa[-1][0] + 1 if wa else 0
    last_park = max(parks)
    quiet_cycles = end - max(last_commit, last_park)
    require(quiet_cycles >= 16, f"SIMEND tail {quiet_cycles} cycles from final commit/park")
    items = len(pair)
    print(f"x_reads={pos - 6 * len(FRAMES)} write_bitmatch={items}/{items} "
          f"last_commit=C{last_commit} last_park=C{last_park} quiet_cycles={quiet_cycles} "
          f"extra_beats=0 missing_beats=0 SIMEND=1 (C{end})")
    return items, delays[0]


def main():
    root, source, log = locations()
    run_binding(log, CASE)
    count, delay = verify(root, source)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype           : int32")
    print("core            : Mixed/UPT0")
    print("alu count       : 5 (1 Heavy + 2 Medm; 3 UPU cores: H0 dual-AGU, M5 tap3+tap2, M6 tap1+tap0)")
    print("input num       : 16")
    print("net throughput  : 1 cyc/result")
    print("per-alu ii      : 5 alu*cyc/result")
    print("ii bound        : 1 cyc/sample")
    print(f"e2e delay       : {delay} cyc (first x MRA to last SRAM commit)")
    print(f"e2e throughput  : {delay / 16:.4g} cyc/input")
    print("=== SUMMARY ===")
    print(f"bit_match       : {count}")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT          : FAIL")
        sys.exit(1)
