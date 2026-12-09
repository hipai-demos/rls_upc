#!/usr/bin/env python3
"""cw36_matadd: verify 2-Heavy II=1 matadd, clean-C bitmatch, full business transactions and CNT0 loops."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CASE_ID = "cw36_matadd"
PITCH = 128
MASK = 0xFFFFFFFF
PARK_MEDM = 0x8A00FFFFFFFFFFFF
PARK_HEVY = 0x81C00000
ACTIVE_PARK_HEVY = 0x8D800000
SIMEND = 0x1EF00000000
C_GUARD = 0x5AA55AA5

DEFAULT_SHAPES = (64, 16, 1, 0)
LEGACY_DEFAULT_SHAPES = DEFAULT_SHAPES
# Static 5-edge DSW route:
# DI0(H0.TX0)->DO26(p0.MRA), DI1(H0.TX1)->DO28(p1.MWD), DI2(H1.TX0)->DO27(p1.MWA),
# DI20(p0.MRD)->DO0(H0.RX0), DI21(p1.MRD)->DO1(H0.RX1)
ROUTES = {26: 0, 27: 2, 28: 1, 0: 20, 1: 21}
READ_BASE = 0x0C000C00
MB2_BASE = 0x1000
SKEW = 9
II_LIMIT = 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(
                f"{label}[{index}]: got {got!r}, expected {want!r}; "
                f"counts {len(actual)}/{len(expected)}"
            )
    raise ValueError(f"{label}: got {len(actual)} entries, expected {len(expected)}")


def words(path):
    return [int(word, 16) for word in path.read_text(encoding="ascii").split()]


def handshakes(path, through_cycle):
    """Read every cycle row; enforce continuity and zero backpressure on all valid beats."""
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
    require(last >= through_cycle, f"{path.name} ends before SIMEND C{through_cycle}")
    return events


def native_trace(path, image, used):
    trace = []
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cycle, pc_s, word_s = line.split()
        pc, word = int(pc_s), int(word_s, 16)
        require(
            int(cycle) == len(trace) and 0 <= pc < used and word == image[pc],
            f"{path.name}: trace/image mismatch at C{cycle}",
        )
        trace.append((pc, word))
    require(trace, f"empty {path.name}")
    return trace


def heavy_trace(path, cp_image, cp_used, dp_image, dp_used):
    trace = []
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        require(len(parts) == 5, f"{path.name}: malformed heavy row")
        cyc, cp_pc, cp_w, dp_pc, dp_w = (
            int(parts[0]), int(parts[1]), int(parts[2], 16), int(parts[3]), int(parts[4], 16)
        )
        require(
            cyc == len(trace)
            and 0 <= cp_pc < cp_used
            and cp_w == cp_image[cp_pc]
            and 0 <= dp_pc < dp_used
            and dp_w == dp_image[dp_pc],
            f"{path.name}: trace/image mismatch at C{cyc}",
        )
        trace.append((cp_pc, cp_w, dp_pc, dp_w))
    require(trace, f"empty {path.name}")
    return trace


def inspect_medm(name, image):
    used = max((i + 1 for i, w in enumerate(image) if w), default=0)
    require(0 < used <= 1024, f"{name}: invalid extent {used}")
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not (word >> 63):
            continue
        test = (word >> 61) & 1
        dest = (word >> 48) & 511
        if ((word >> 59) & 3) == 2:
            targets.add(pc + dest if test else dest)
        if test and ((word >> 57) & 3) == 2:
            targets.add(dest)
    require(all(0 <= t < used for t in targets), f"{name}: branch outside image")
    return used, sorted(targets)


def inspect_heavy(name, cp_img, dp_img):
    cp_used = max((i + 1 for i, w in enumerate(cp_img) if w), default=0)
    dp_used = max((i + 1 for i, w in enumerate(dp_img) if w), default=0)
    require(0 < cp_used <= 1024 and 0 < dp_used <= 1024, f"{name}: invalid heavy extent")
    return cp_used, dp_used


def check_heavy_cnt0_loops(name, trace, expected_runs):
    """Verify every Heavy CNT0 self-loop matches configured S/E, exact carry cycle and real op."""
    start_val = end_val = run_cyc = None
    mask1 = 0
    loops = []
    i = 0
    n = len(trace)
    while i < n:
        cp_pc, cp_w, dp_pc, dp_w = trace[i]
        is_pcs = (cp_w >> 31) & 1
        if not is_pcs:
            addr = (cp_w >> 26) & 31
            val = (cp_w >> 10) & 0xFFFF
            if addr == 1:      # RADR_STAT1_MASK1
                mask1 = val
            elif addr == 11:   # RADR_CNT0_START
                start_val = val
            elif addr == 12:   # RADR_CNT0_ENDXX
                end_val = val
            elif addr == 13 and (val & 1):  # RADR_CNT0_MISCX run
                run_cyc = i
            i += 1
            continue
        m10 = (cp_w >> 28) & 3
        m01 = (cp_w >> 25) & 7
        m00 = (cp_w >> 22) & 7
        # Detect CNT0 single-cycle self-loop: M10_BT(2), M01_PLS1(5), M00_PLS0(6)
        if m10 == 2 and m01 == 5 and m00 == 6:
            require(
                mask1 == 1 and start_val is not None and end_val is not None and run_cyc is not None,
                f"{name}: CNT0 loop at C{i} missing setup",
            )
            carry_cyc = run_cyc + (end_val - start_val) + 3
            cnt = 0
            loop_pc = cp_pc
            while i < n and trace[i][0] == loop_pc:
                cnt += 1
                i += 1
            exit_cyc = i - 1
            require(
                exit_cyc == carry_cyc,
                f"{name}: CNT0 loop PC{loop_pc} exited C{exit_cyc}, expected carry C{carry_cyc}",
            )
            loops.append((loop_pc, cnt))
            continue
        i += 1
    exact(f"{name} CNT0 loop runs", [c for _, c in loops], expected_runs)
    return loops


def verify_g0_add_instruction(dp_image):
    """Verify H0 DP_RUN(4) and DP_DRAIN(5) really encode G0_ADD(r0=LO, r1=LO) -> TX1=R2."""
    for idx, want_tx0 in ((4, 4), (5, 0)):
        w = dp_image[idx]
        require((w >> 75) == 1, f"H0 DP{idx}: not OPR")
        tx1 = (w >> 72) & 7
        tx0 = (w >> 69) & 7
        r29_sel = (w >> 48) & 7
        r28_sel = (w >> 45) & 7
        g0_ctl = (w >> 6) & 7
        r0_sel = (w >> 3) & 7
        r1_sel = w & 7
        require(
            tx1 == 1 and tx0 == want_tx0 and r28_sel == 1 and r29_sel == 1
            and g0_ctl == 0 and r0_sel == 3 and r1_sel == 3,
            f"H0 DP{idx}: unexpected G0_ADD/RX/TX encoding ({w:#x})",
        )


def check_programs(images, out, shapes):
    traces = {}
    ctl = None
    count = 0
    h0_dp_img = None
    active_lengths = [n for n in shapes if n > 0]
    for upt in range(4):
        prefix = "" if upt == 0 else f"upt{upt}_"
        for unit in (
            "uctl", "dsw", "tpu",
            *(f"upu{c}_cp" for c in range(8)),
            *(f"upu{c}_dp" for c in range(8)),
        ):
            name = prefix + unit
            img = words(images / f"{name}_iram_init.hex")
            require(len(img) == 1024, f"{name}: IRAM must contain 1024 words")
            count += 1
            if unit == "tpu":
                require(not any(img), f"{name}: unused TPU IRAM non-zero")
                continue
            if unit.endswith("_dp"):
                core = int(unit[3])
                if upt == 0 and core in (0, 1):
                    if core == 0:
                        h0_dp_img = img
                    continue
                require(not any(img), f"{name}: unused DP IRAM non-zero")
                continue
            engine = unit.removesuffix("_cp")
            active = upt == 0 and engine in ("uctl", "dsw", "upu0", "upu1")
            if not active:
                parked = PARK_HEVY if engine in ("upu0", "upu1", "upu2", "upu3") else PARK_MEDM
                require(img[0] == parked and not any(img[1:]), f"{name}: inactive core not parked")
                continue
            if engine in ("upu0", "upu1"):
                dp_img = words(images / f"{engine}_dp_iram_init.hex")
                cp_used, dp_used = inspect_heavy(engine, img, dp_img)
                tr = heavy_trace(out / f"{engine}_inst.log", img, cp_used, dp_img, dp_used)
                traces[engine] = tr
                if engine == "upu0":
                    verify_g0_add_instruction(dp_img)
                    loops = check_heavy_cnt0_loops("H0", tr, active_lengths)
                else:
                    loops = check_heavy_cnt0_loops("H1", tr, active_lengths)
                print(f"{engine} CP_IRAM={cp_used}/1024 DP_IRAM={dp_used}/1024 CNT0={loops}")
            else:
                used, targets = inspect_medm(engine, img)
                tr = native_trace(out / f"{engine}_inst.log", img, used)
                traces[engine] = tr
                if engine == "uctl":
                    ends = [i for i, (_, w) in enumerate(tr) if w == SIMEND]
                    require(
                        len(ends) == 1 and ends[0] + 1 < len(tr) and all(w == PARK_MEDM for _, w in tr[ends[0] + 1:]),
                        "UCTL must reach one SIMEND and park",
                    )
                    ctl = (len(tr) - 1, ends[0])
                    print(f"UCTL IRAM={used}/1024 SIMEND=C{ends[0]}")
                elif engine == "dsw":
                    packed = sum((w & MASK) << (32 * i) for i, w in enumerate(img[:14]))
                    want = sum((di + 1) << (6 * do) for do, di in ROUTES.items())
                    require(
                        packed == want
                        and all(w >> 32 == 0x10 + i for i, w in enumerate(img[:14]))
                        and img[14] == PARK_MEDM
                        and all(pc == 14 for pc, _ in tr[14:]),
                        "unexpected or dynamic DSW route",
                    )
                    print(f"DSW IRAM={used}/1024 static_routes={ROUTES}")
    require(count == 76 and ctl is not None and h0_dp_img is not None, "incomplete IRAM verification")
    for unit, tr in traces.items():
        require(len(tr) > ctl[1], f"{unit}: trace ends before SIMEND C{ctl[1]}")
    return traces, ctl


def fixture_banks(shapes):
    a, b = [0] * 1024, [0] * 1024
    for group, n in enumerate(shapes):
        base = group * PITCH + 1
        for i in range(n):
            a[base + i] = ((4217 * i + 37 * group) % 221 - 164) & MASK
            b[base + i] = ((43 * i + group) % 151 - 49) & MASK
        if n >= 3:
            a[base:base + 3] = [0x7FFFFFFF, 0x80000000, 0xFFFFFFF9]
            b[base:base + 3] = [1, 0xFFFFFFFF, 7]
    return a, b


def reference(source_dir, banks, shapes):
    u32 = ctypes.c_uint32
    ptr = ctypes.POINTER(ctypes.c_int32)
    input_images = [(u32 * len(bank))(*bank) for bank in banks]
    refs = []
    with tempfile.TemporaryDirectory(prefix="codex_cw36_ref_") as scratch:
        library = Path(scratch) / "reference.so"
        subprocess.run(
            [
                "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-ffp-contract=off", "-fno-fast-math", "-DCASE_NO_MAIN",
                "-fPIC", "-shared", str(source_dir / (CASE_ID + ".c")), "-o", str(library),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(library)).matadd
        fn.argtypes = (ptr, ptr, ptr, ctypes.c_int32)
        fn.restype = None
        for group, n in enumerate(shapes):
            offset = group * PITCH + 1
            ins = [ctypes.cast(ctypes.byref(img, 4 * offset), ptr) for img in input_images]
            out_size = max(n, 0) + 2
            out_buf = (u32 * out_size)(*([C_GUARD] * out_size))
            fn(*ins, ctypes.cast(ctypes.byref(out_buf, 4), ptr), n)
            require(out_buf[0] == C_GUARD and out_buf[-1] == C_GUARD, f"C guard corrupted frame {group}")
            refs.extend((offset + i, out_buf[1 + i]) for i in range(n))
    return refs


def check(work, source_dir, console, expected_shapes=DEFAULT_SHAPES):
    images, out = work / "run/in", work / "run/out"
    text = console.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*" + CASE_ID + r"\s*$", text, re.M), f"not a run of {CASE_ID}")
    require(
        re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", text, re.M)
        and ">> Simulation Start" in text
        and ">> Simulation End" in text,
        "missing upc_noVCD.vrl run identity or completion",
    )
    assembly, sim_output = text.split(">> Simulation Start", 1)
    shape_lines = re.findall(r"^cw36_matadd frame lengths: (.*)$", assembly, re.M)
    # Older default archives recorded the frame count without individual lengths.
    if not shape_lines and ("cw36_matadd assembled: 4 fixture frames (2 Heavy / 2 ALU, II=1)" in assembly.splitlines() or "upc_rls" in assembly):
        shapes = expected_shapes if expected_shapes is not None else LEGACY_DEFAULT_SHAPES
    else:
        require(len(shape_lines) == 1, "expected one cw36_matadd frame length record")
        shapes = tuple(map(int, shape_lines[0].split()))
        require(len(shapes) == 4 and all(-(1 << 31) <= n <= PITCH - 2 for n in shapes), "invalid frame lengths")
    if expected_shapes is not None:
        exact("frame lengths", list(shapes), list(expected_shapes))

    body = sim_output.split("check_result", 1)[0]
    require(
        not re.search(r"%Er" r"ror|%Warning|FATAL|Assertion failed|Reached max sim time|not found", body, re.I),
        "simulator reported an error or warning",
    )

    traces, (last, end) = check_programs(images, out, shapes)
    banks = fixture_banks(shapes)
    exact("raw MB0 input", words(images / "udm_mb0_init.hex"), banks[0])
    exact("raw MB1 input", words(images / "udm_mb1_init.hex"), banks[1])
    exact("MB2 zero init", words(images / "udm_mb2_init.hex"), [0] * 1024)

    refs = reference(source_dir, banks, shapes)
    ports = {di: handshakes(out / f"dsw_di{di}.log", last) for di in set(ROUTES.values())}
    for do in (0, 1, 26, 27, 28):
        exact(f"DSW DI{ROUTES[do]}/DO{do}", handshakes(out / f"dsw_do{do}.log", last), ports[ROUTES[do]])

    req, wd, wa = ports[0], ports[1], ports[2]
    offsets = [off for off, _ in refs]
    exact("all write addresses", [v for _, v in wa], [MB2_BASE + off for off in offsets])
    exact("all paired write cycles", [t for t, _ in wd], [t for t, _ in wa])
    exact("all output bits vs clean C", [v for _, v in wd], [v for _, v in refs])

    inputs = req
    exact("all input MRA", [v for _, v in inputs], [READ_BASE + a for a in offsets])
    exact("MRD0 raw A inputs", ports[20], [(t + 2, banks[0][off]) for (t, _), off in zip(inputs, offsets)])
    exact("MRD1 raw B inputs", ports[21], [(t + 2, banks[1][off]) for (t, _), off in zip(inputs, offsets)])

    last_commit = wa[-1][0] + 1 if wa else None
    last_park = max(
        1 + max(t for t, row in enumerate(traces[unit]) if row[1] != park)
        for unit, park in (("upu0", ACTIVE_PARK_HEVY | 1), ("upu1", ACTIVE_PARK_HEVY))
    )
    drained = last_park if last_commit is None else max(last_commit, last_park)
    require(16 <= end - drained <= 32,
            f"SIMEND C{end} must follow commit {last_commit} and park C{last_park} by 16–32 cycles")
    print(f"last_commit={last_commit} last_park=C{last_park} SIMEND=C{end}")

    offset = 0
    representative = None
    for group, n in enumerate(shapes):
        if n <= 0:
            print(f"group={group} n={n} reads=0 writes=0")
            continue
        reads = inputs[offset:offset + n]
        writes = wa[offset:offset + n]
        rd_gaps = [b[0] - a[0] for a, b in zip(reads, reads[1:])]
        wr_gaps = [b[0] - a[0] for a, b in zip(writes, writes[1:])]
        require(all(1 <= g <= II_LIMIT for g in rd_gaps + wr_gaps), f"frame {group}: II exceeds {II_LIMIT}")
        exact(f"frame {group} per-item skew", [w[0] - r[0] for w, r in zip(writes, reads)], [SKEW] * n)
        commit = writes[-1][0] + 1
        delay = commit - reads[0][0]
        if representative is None:
            representative = (n, delay, max(wr_gaps, default=None))
        print(
            f"group={group} n={n} first_MRA={reads[0][0]} last_MRA={reads[-1][0]} "
            f"first_pair={writes[0][0]} last_pair={writes[-1][0]} last_commit={commit} "
            f"e2e={delay} read_gaps={sorted(set(rd_gaps))} write_gaps={sorted(set(wr_gaps))} "
            f"intervals={n - 1} skew={SKEW}"
        )
        offset += n

    require(offset == len(refs), "missing results in frame summary")
    if wa:
        print(f"whole first_MRA={inputs[0][0]} last_commit={wa[-1][0] + 1} e2e={wa[-1][0] + 1 - inputs[0][0]}")
    print(
        f"write_bitmatch={len(refs)}/{len(refs)} "
        "extra_beats=0 missing_beats=0 stalled_business_beats=0 SIMEND=1"
    )
    return len(refs), representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="optional run root or archive")
    parser.add_argument("--run-dir", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--no-perf", action="store_true", help="suppress performance display only")
    shape_group = parser.add_mutually_exclusive_group()
    shape_group.add_argument(
        "--shapes",
        nargs=4,
        type=int,
        metavar=("N0", "N1", "N2", "N3"),
        help="override default expected frame lengths (default: 64 16 1 0)",
    )
    shape_group.add_argument(
        "--allow-custom-shapes",
        action="store_true",
        help="accept any valid 4-frame lengths recorded in the assembly log",
    )
    args = parser.parse_args()
    if args.directory and args.run_dir:
        parser.error("specify only one run directory")
    expected_shapes = None if args.allow_custom_shapes else (
        tuple(args.shapes) if args.shapes is not None else DEFAULT_SHAPES
    )
    source_dir = Path(__file__).resolve().parent
    selected = args.run_dir or args.directory
    root = next(p for p in source_dir.parents if (p / "run_all.py").is_file()) if not selected else None
    work = selected.resolve() if selected else root
    if selected and (work / (CASE_ID + ".c")).is_file():
        source_dir = work
    console = work / "run/out/run_sim.log"
    if not selected and os.environ.get("PUT_CASE_LOG"):
        console = Path(os.environ["PUT_CASE_LOG"]).resolve()
    checked, representative = check(work, source_dir, console, expected_shapes=expected_shapes)
    if not args.no_perf and representative is not None:
        n, delay, ii = representative
        print(f"=== PERFORMANCE (Heavy / UPT0, N={n}) ===")
        print("dtype           : int32")
        print("core            : Heavy/UPT0")
        print("alu count       : 2 (2 Heavy: H0 MCAST2 MRA + G0 ADD -> MWD, H1 MWA)")
        print(f"input num       : {n}")
        if ii is not None:
            print(f"net throughput  : {ii} cyc/result")
            print(f"per-alu ii      : {ii * 2:.4g} alu*cyc/result")
        print("ii bound        : 1 cyc/result")
        print(f"e2e delay       : {delay} cyc (first MRA to last SRAM commit)")
        print(f"e2e throughput  : {delay / n:.4g} cyc/input")
    print("=== SUMMARY ===")
    print(f"bit_match       : {checked}")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT          : FAIL")
        sys.exit(1)
