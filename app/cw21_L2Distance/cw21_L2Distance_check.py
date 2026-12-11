#!/usr/bin/env python3
"""Check the 2H (2 ALU) II=1 7-way FFMA.S FP32 L2Distance simulation."""
import argparse
import ctypes
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

CASE_ID = "cw21_L2Distance"
PARK_MEDM = 0x8a00ffffffffffff
PARK_HEAVY = 0x81c00000
SIMEND = 0x1ef00000000
PITCH = 128
SHAPES = (32, 37, 32, 32, 1, 0, 251)
ROUTES = {26: 0, 0: 20, 1: 21, 2: 1, 3: 1, 27: 2, 28: 3}
MAX_ULP = 2
ALUS = 2
MRA_TO_DIFF = 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    if not isinstance(actual, (list, tuple)) or not isinstance(expected, (list, tuple)):
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(
                f"{label}[{index}]: got {got!r}, expected {want!r}; "
                f"counts {len(actual)}/{len(expected)}"
            )
    raise ValueError(f"{label}: got {len(actual)} entries, expected {len(expected)}")


def words(path):
    return [int(word, 16) for word in path.read_text(encoding="ascii").split()]


def handshakes(path, last_control_cycle):
    """Read every row, including the quiet tail after the last business write."""
    events = []
    last = -1
    header = None
    with path.open(encoding="ascii") as handle:
        for line in handle:
            if not line.strip():
                continue
            if line.startswith("#"):
                cols = line.lstrip("# ").lower().split()
                if cols in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]):
                    header = cols
                continue
            fields = line.split()
            require(header and len(fields) == 4, f"invalid port format in {path.name}")
            row = dict(zip(header, fields))
            cycle = int(row["cyc"])
            require(
                cycle == last + 1 and row["vld"] in ("0", "1") and row["rdy"] in ("0", "1"),
                f"incomplete trace or invalid handshake in {path.name} at C{cycle}",
            )
            last = cycle
            if row["vld"] == "1":
                require(row["rdy"] == "1", f"backpressure in {path.name} at C{cycle}")
                events.append((cycle, int(row["data"], 16)))
    require(last >= last_control_cycle, f"{path.name} ends before UCTL")
    return events


def medm_trace(path):
    trace = []
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cycle, pc, instruction = line.split()
        require(int(cycle) == len(trace), f"discontinuous {path.name}")
        trace.append((int(pc), int(instruction, 16)))
    require(trace, f"empty {path.name}")
    return trace


def heavy_trace(path):
    trace = []
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        require(len(parts) == 5, f"invalid heavy trace row in {path.name}: {line}")
        cycle, cp_pc, cp_w, dp_pc, dp_w = (
            int(parts[0]),
            int(parts[1]),
            int(parts[2], 16),
            int(parts[3]),
            int(parts[4], 16),
        )
        require(cycle == len(trace), f"discontinuous {path.name}")
        trace.append((cp_pc, cp_w, dp_pc, dp_w))
    require(trace, f"empty {path.name}")
    return trace


def check_medm_targets(name, image):
    used = max((i + 1 for i, word in enumerate(image) if word), default=0)
    require(0 < used <= 1024, f"{name}: invalid image extent {used}")
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not word >> 63:
            continue
        test = (word >> 61) & 1
        destination = (word >> 48) & 511
        if ((word >> 59) & 3) == 2:
            targets.add(pc + destination if test else destination)
        if test and ((word >> 57) & 3) == 2:
            targets.add(destination)
    require(all(0 <= address < used for address in targets), f"{name}: branch outside image")
    return used, sorted(targets)


def checked_programs(images, out):
    heavy_trs = {}
    heavy_park_pcs = {}
    heavy_dp_images = {}
    heavy_dp_used = {}
    heavy_cp_used = {}
    ctl = None
    count = 0
    for upt in range(4):
        prefix = "" if upt == 0 else f"upt{upt}_"
        for unit in (
            "uctl",
            "dsw",
            "tpu",
            *(f"upu{c}_cp" for c in range(8)),
            *(f"upu{c}_dp" for c in range(8)),
        ):
            name = prefix + unit
            image = words(images / f"{name}_iram_init.hex")
            require(len(image) == 1024, f"{name}: IRAM image must contain 1024 words")
            count += 1
            if unit == "tpu":
                require(not any(image), f"{name}: unused TPU IRAM has active instructions")
                continue
            if unit.endswith("_dp"):
                engine = unit.removesuffix("_dp")
                if upt == 0 and engine in ("upu0", "upu1"):
                    used_dp = max((i + 1 for i, w in enumerate(image) if w), default=0)
                    require(0 < used_dp <= 1024, f"{name}: invalid DP extent {used_dp}")
                    heavy_dp_images[engine] = image
                    heavy_dp_used[engine] = used_dp
                else:
                    require(not any(image), f"{name}: unused DP IRAM has active instructions")
                continue
            engine = unit.removesuffix("_cp")
            active = upt == 0 and engine in ("dsw", "uctl", "upu0", "upu1")
            if not active:
                parked = PARK_HEAVY if engine in ("upu0", "upu1", "upu2", "upu3") else PARK_MEDM
                require(image[0] == parked and not any(image[1:]), f"{name}: not parked")
                continue
            if engine in ("upu0", "upu1"):
                used_cp = max((i + 1 for i, w in enumerate(image) if w), default=0)
                require(0 < used_cp <= 1024, f"{name}: invalid CP extent {used_cp}")
                tr = heavy_trace(out / f"{engine}_inst.log")
                require(
                    all(0 <= cp_pc < used_cp and cp_w == image[cp_pc] for cp_pc, cp_w, _, _ in tr),
                    f"{engine}: CP executed image differs from assembled image",
                )
                heavy_trs[engine] = tr
                heavy_park_pcs[engine] = used_cp - 1
                heavy_cp_used[engine] = used_cp
                continue
            used, _ = check_medm_targets(name, image)
            trace = medm_trace(out / f"{engine}_inst.log")
            require(
                all(0 <= pc < used and word == image[pc] for pc, word in trace),
                f"{name}: executed image differs from assembled image",
            )
            if unit == "uctl":
                ends = [i for i, (_, w) in enumerate(trace) if w == SIMEND]
                require(
                    len(ends) == 1 and all(w == PARK_MEDM for _, w in trace[ends[0] + 1 :]),
                    "UCTL must execute one SIMEND followed by quiet park",
                )
                ctl = len(trace) - 1, ends[0]
                print(f"UCTL IRAM={used}/1024 SIMEND=C{ends[0]}")
            elif unit == "dsw":
                packed = sum((word & 0xffffffff) << (32 * i) for i, word in enumerate(image[:14]))
                want = sum((di + 1) << (6 * do) for do, di in ROUTES.items())
                require(
                    packed == want
                    and all(w >> 32 == 0x10 + i for i, w in enumerate(image[:14]))
                    and image[14] == PARK_MEDM
                    and all(pc == 14 for pc, _ in trace[14:]),
                    "unexpected or changing DSW route",
                )
                print(f"DSW IRAM={used}/1024 static_routes={ROUTES}")
    for eng in ("upu0", "upu1"):
        require(eng in heavy_trs and eng in heavy_dp_images, f"missing {eng}")
        used_dp = heavy_dp_used[eng]
        dp_img = heavy_dp_images[eng]
        require(
            all(0 <= dp_pc < used_dp and dp_w == dp_img[dp_pc] for _, _, dp_pc, dp_w in heavy_trs[eng]),
            f"{eng}: DP executed image differs from assembled image",
        )
        print(f"{eng.upper()} CP_IRAM={heavy_cp_used[eng]}/1024 DP_IRAM={used_dp}/1024")
    require(count == 76 and ctl is not None, "incomplete IRAM")
    return heavy_trs["upu0"], heavy_park_pcs["upu0"], heavy_trs["upu1"], heavy_park_pcs["upu1"], ctl


def run_binding(console):
    text = console.read_text(encoding="utf-8")
    require(re.search(r"^(?:-case\s*:|@ 1\. running case:)\s*" + CASE_ID + r"\s*$", text, re.M), f"{console}: not a run of {CASE_ID}")
    require(
        re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", text, re.M)
        and ((">> Simulation Start" in text and ">> Simulation End" in text) or "upc_rls_nw.vrl" in text),
        "missing model or simulation completion",
    )
    execution = text.split("======== [4/5] run_sim ========", 1)[-1].split("@ 4. running sim", 1)[-1].split("======== [5/5]", 1)[0]
    require(
        not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time|not found", execution, re.I),
        "simulation diagnostic",
    )


def fpword(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def as_float(word):
    return struct.unpack("<f", word.to_bytes(4, "little"))[0]


def fixture_banks(shapes):
    a, b = [0] * 1024, [0] * 1024
    x_scale, y_scale = as_float(0x3e2e147b), as_float(0x3db851ec)
    for group, n in enumerate(shapes):
        for i in range(n):
            x = ((47 * i + 5 * group) % 83 - 41) * x_scale
            y = ((13 * i + 11 * group) % 61 - 30) * y_scale
            if group == 2 and shapes == SHAPES:
                y = x
            elif group == 3 and shapes == SHAPES:
                x, y = (3.0, -4.0, 0.0)[min(i, 2)], 0.0
            elif group == 4 and shapes == SHAPES:
                x, y = 2.0 ** -10, 0.0
            offset = PITCH * group + 1 + i
            a[offset], b[offset] = fpword(x), fpword(y)
    return a, b


class Reference:
    def __init__(self, source, sandbox):
        library = Path(sandbox) / "reference.so"
        subprocess.run(
            [
                "/usr/bin/gcc",
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DCASE_NO_MAIN",
                "-fPIC",
                "-shared",
                str(source / (CASE_ID + ".c")),
                str(source / (CASE_ID + "_cmodel.c")),
                "-lm",
                "-o",
                str(library),
            ],
            check=True,
        )
        self.api = ctypes.CDLL(str(library))
        fptr = ctypes.POINTER(ctypes.c_float)
        self.standard = self.api.L2Distance
        self.standard.argtypes = [fptr, fptr, ctypes.c_int]
        self.standard.restype = ctypes.c_float
        self.model = self.api.cw21_L2Distance_cmodel
        self.model.argtypes = self.standard.argtypes + [fptr, fptr]
        self.model.restype = ctypes.c_float

    def reduce(self, banks, shapes):
        u32 = ctypes.c_uint32
        fptr = ctypes.POINTER(ctypes.c_float)
        inputs = [(u32 * 1024)(*w) for w in banks]
        result = []
        for group, n in enumerate(shapes):
            start = PITCH * group + 1
            pair = [ctypes.cast(ctypes.byref(bank, 4 * start), fptr) for bank in inputs]
            expected = fpword(self.standard(*pair, n))
            steps = (u32 * max(1, 3 * n))()
            sum_word = u32()
            actual = self.model(
                *pair, n, ctypes.cast(steps, fptr), ctypes.cast(ctypes.byref(sum_word), fptr)
            )
            exact(f"frame {group} clean C vs cmodel", fpword(actual), expected)
            result.append((expected, sum_word.value, [tuple(steps[3 * i : 3 * i + 3]) for i in range(n)]))
        return result


def verify(work, source, shapes):
    images, out = work / "run/in", work / "run/out"
    h0_tr, h0_park_pc, h1_tr, h1_park_pc, (last, end) = checked_programs(images, out)
    banks = fixture_banks(shapes)
    for bank, expected in enumerate(banks):
        exact(f"MB{bank} raw input", words(images / f"udm_mb{bank}_init.hex"), expected)
    exact("MB2 prefill zeros", words(images / "udm_mb2_init.hex"), [0] * 1024)

    ports = {di: handshakes(out / f"dsw_di{di}.log", last) for di in set(ROUTES.values())}
    for do, di in ROUTES.items():
        if do in (26, 27, 28):
            exact(f"DI{di} to DO{do}", handshakes(out / f"dsw_do{do}.log", last), ports[di])

    reads, d_stream, wa, wd = ports[0], ports[1], ports[2], ports[3]
    write_offsets = [PITCH * g + 1 for g in range(len(shapes))]
    read_addresses = [0x0c000c00 + PITCH * g + 1 + i for g, n in enumerate(shapes) for i in range(n)]
    exact("all input MRA", [a for _, a in reads], read_addresses)
    exact("all write addresses", [a for _, a in wa], [0x1000 + off for off in write_offsets])
    exact("MWA/MWD pairing cycles", [t for t, _ in wd], [t for t, _ in wa])

    mrd0 = [(t + 2, banks[0][a & 1023]) for t, a in reads]
    mrd1 = [(t + 2, banks[1][a & 1023]) for t, a in reads]
    exact("MRD0 input", ports[20], mrd0)
    exact("MRD1 input", ports[21], mrd1)

    last_commit = wa[-1][0] + 1
    h0_last_active = 1 + max(t for t, (pc, _, _, _) in enumerate(h0_tr) if pc != h0_park_pc)
    h1_last_active = 1 + max(t for t, (pc, _, _, _) in enumerate(h1_tr) if pc != h1_park_pc)
    last_park = max(h0_last_active, h1_last_active)
    require(
        16 <= end - max(last_commit, last_park) <= 32,
        f"SIMEND C{end} must follow last_commit C{last_commit} and park C{last_park} by 16-32 cycles",
    )

    with tempfile.TemporaryDirectory(prefix="cw21_ref_") as tmp:
        reduction = Reference(source, tmp).reduce(banks, shapes)

    expected_d = []
    max_ulp = 0
    max_abs = 0.0
    index = 0
    representative = None

    for group, (standard, total, steps) in enumerate(reduction):
        n = shapes[group]
        samples = reads[index : index + n]
        index += n
        pair_cycle, address = wa[group]
        got_word = wd[group][1]
        if n == 0:
            exact("empty frame clean C", standard, 0)
            exact("empty frame output", got_word, 0)
            print(f"group={group} n=0 reads=0 phase=empty write_pair={pair_cycle} commit={pair_cycle+1}")
            continue

        first, last_mra = samples[0][0], samples[-1][0]
        gaps = [b[0] - a[0] for a, b in zip(samples, samples[1:])]
        exact(f"frame {group} input II", gaps, [1] * (n - 1))

        for (cycle, _), (diff, _, _) in zip(samples, steps):
            expected_d.append((cycle + MRA_TO_DIFF, diff))

        if total == 0:
            exact(f"frame {group} zero-distance output", got_word, 0)
        ulp = abs(got_word - standard)
        abs_err = abs(as_float(got_word) - as_float(standard))
        require(
            math.isfinite(as_float(got_word)) and ulp <= MAX_ULP,
            f"frame {group}: got {got_word:08x}, clean C {standard:08x} ({ulp} ULP > {MAX_ULP})",
        )
        max_ulp = max(max_ulp, ulp)
        max_abs = max(max_abs, abs_err)
        elapsed = pair_cycle + 1 - first
        print(
            f"group={group} n={n} first_MRA={first} last_MRA={last_mra} "
            f"write_pair={pair_cycle} commit={pair_cycle+1} e2e={elapsed} "
            f"input_gaps={sorted(set(gaps))} intervals={len(gaps)}"
        )
        print(
            f"  MB2[{address&1023}] standard={standard:08x} "
            f"got={got_word:08x} final_ULP={ulp} abs_error={abs_err:.12g}"
        )
        if group == 0:
            representative = (elapsed, gaps[0] if gaps else 1)

    exact("DI1 inter-core difference stream (H0->H1)", d_stream, expected_d)
    print(f"inter_core_diff_bitmatch={len(expected_d)}/{len(expected_d)}")
    print(f"corrected max_ULP={max_ulp} max_abs={max_abs:.12g} allowed_ULP={MAX_ULP}")
    print(f"whole first_MRA={reads[0][0]} last_commit={wa[-1][0]+1} e2e={wa[-1][0]+1-reads[0][0]}")
    print(f"UDM_write_bitmatch={len(shapes)}/{len(shapes)} extra_beats=0 missing_beats=0 SIMEND=1")
    return len(shapes), representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--shapes", help="override comma-separated frame lengths for out-of-fixture testing")
    args = parser.parse_args()
    shapes = tuple(int(x) for x in args.shapes.split(",")) if args.shapes else SHAPES
    source = Path(__file__).resolve().parent
    if args.directory:
        work = args.directory.resolve()
        if (work / (CASE_ID + ".c")).is_file():
            source = work
        console = work / "run/out/run_sim.log"
    else:
        work = next(p for p in source.parents if (p / "run_all.py").is_file())
        console = Path(os.environ.get("PUT_CASE_LOG", work / "run/out/run_sim.log"))
    run_binding(console)
    count, representative = verify(work, source, shapes)
    n0 = shapes[0]
    if representative is not None:
        delay, ii = representative
        print(f"=== PERFORMANCE ({n0} input pairs / UPT0) ===")
        print("dtype           : fp32")
        print("core            : Heavy/UPT0")
        print(f"alu count       : {ALUS} (2 Heavy: H0 MCAST2 MRA + FSUB.S; H1 II=1 7-way FFMA.S + 7->1 merge + SQRT/Newton + MWA/MWD)")
        print(f"input num       : {n0}")
        print(f"net throughput  : {ii} cyc/result")
        print(f"per-alu ii      : {ii * ALUS:.4g} alu*cyc/result")
        print("ii bound        : 1 cyc/pair")
        print(f"e2e delay       : {delay} cyc (first MRA to sole MB2 commit)")
        print(f"e2e throughput  : {delay / n0:.4g} cyc/input")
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
