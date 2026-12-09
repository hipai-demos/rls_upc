#!/usr/bin/env python3
"""Check dual-Heavy signed ReLU against its C reference and full business transactions."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CASE_ID = "cw03_l1_relu"
PITCH = 128
C_GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF
PARK_MEDM = 0x8A00FFFFFFFFFFFF
PARK_HEVY = 0x81C00000
SIMEND = 0x1EF00000000

SHAPES = (64, 63, 1, 0, 4, -3)
# Static 4-edge DSW route:
# DI0(H0.TX0)->DO26(p0.MRA), DI1(H0.TX1)->DO28(p1.MWD), DI2(H1.TX0)->DO27(p1.MWA),
# DI20(p0.MRD)->DO0(H0.RX0)
ROUTES = {26: 0, 28: 1, 27: 2, 0: 20}
MB0_BASE = 0x0400
MB2_BASE = 0x1000
SKEW = 17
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
    """Verify every Heavy CNT0 self-loop matches configured S/E and exact carry cycle."""
    start_val = end_val = run_cyc = None
    mask1 = 0
    loops = []
    i = 0
    n = len(trace)
    while i < n:
        cp_pc, cp_w, _, _ = trace[i]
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


def expected_h0_cnt0_runs(shapes):
    runs = []
    for n in shapes:
        if n > SKEW:
            runs.extend([n - SKEW, SKEW - 4])
        elif n > 0:
            if n >= 5:
                runs.append(n - 4)
            if SKEW - n >= 5:
                runs.append((SKEW - n) - 4)
            if n >= 5:
                runs.append(n - 4)
    return runs


def verify_h0_relu_dp(dp_image):
    """Verify H0 DP constants and branchless G0 SLT.U + G1 OR + G4 MULLO datapath encodings."""
    # DP2: LD_R1 = 0x8000_0000, DP3: LD_R4 = 0, DP4: LD_R9 = 1
    for idx, want_mask, want_val in ((2, 0x2, 0x80000000), (3, 0x10, 0), (4, 0x200, 1)):
        w = dp_image[idx]
        require(
            (w >> 75) == 0 and ((w >> 32) & MASK) == want_mask and (w & MASK) == want_val,
            f"H0 DP{idx}: unexpected constant load ({w:#x})",
        )
    # DP6(FILL), DP7(PIPE), DP8(RUN), DP9(DRAIN)
    for idx, want_tx1, want_tx0, want_g3 in (
        (6, 0, 4, 3),
        (7, 0, 0, 0),
        (8, 6, 4, 3),
        (9, 6, 0, 0),
    ):
        w = dp_image[idx]
        require((w >> 75) == 1, f"H0 DP{idx}: not OPR")
        tx1 = (w >> 72) & 7
        tx0 = (w >> 69) & 7
        r31, r30, r29, r28 = (w >> 54) & 7, (w >> 51) & 7, (w >> 48) & 7, (w >> 45) & 7
        g4, r12, r13 = (w >> 42) & 7, (w >> 39) & 7, (w >> 36) & 7
        g3 = (w >> 33) & 7
        g1, r3, r4 = (w >> 15) & 7, (w >> 12) & 7, (w >> 9) & 7
        g0, r0, r1 = (w >> 6) & 7, (w >> 3) & 7, w & 7
        require(
            (tx1, tx0, r31, r30, r29, r28) == (want_tx1, want_tx0, 4, 5, 7, 1)
            and (g4, r12, r13) == (0, 4, 4)
            and g3 == want_g3
            and (g1, r3, r4) == (1, 3, 5)
            and (g0, r0, r1) == (5, 3, 5),
            f"H0 DP{idx}: unexpected ReLU datapath encoding ({w:#x})",
        )


def verify_h1_mwa_dp(dp_image):
    """Verify H1 DP1(LD_R9=1) and DP3(G3_R11ADD -> TX0=R11)."""
    w1, w3 = dp_image[1], dp_image[3]
    require((w1 >> 75) == 0 and ((w1 >> 32) & MASK) == 0x200 and (w1 & MASK) == 1, "H1 DP1 bad LD_R9")
    require(
        (w3 >> 75) == 1 and ((w3 >> 72) & 7) == 0 and ((w3 >> 69) & 7) == 4 and ((w3 >> 33) & 7) == 3,
        f"H1 DP3: unexpected MWA encoding ({w3:#x})",
    )


def check_programs(images, out, shapes):
    traces = {}
    last_park = None
    ctl = None
    count = 0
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
                park_pc = cp_used - 1
                # Terminal PLS0 holds this PC. Its selected DP word must disable both TX ports.
                park_word = img[park_pc]
                require(park_word & ~0x3FF == 0x81800000, f"{engine}: final CP word is not park")
                park_start = next((t for t, row in enumerate(tr) if row[0] == park_pc), len(tr))
                require(
                    park_start + 1 < len(tr)
                    and all(cp == park_pc and ((dp_word >> 69) & 0x3F) == 0
                            for cp, _, _, dp_word in tr[park_start + 1:]),
                    f"{engine}: core did not stay in quiet park",
                )
                last_park = park_start if last_park is None else max(last_park, park_start)
                if engine == "upu0":
                    verify_h0_relu_dp(dp_img)
                    loops = check_heavy_cnt0_loops("H0", tr, expected_h0_cnt0_runs(shapes))
                else:
                    verify_h1_mwa_dp(dp_img)
                    loops = check_heavy_cnt0_loops("H1", tr, [n for n in shapes if n > 0])
                print(f"{engine} CP_IRAM={cp_used}/1024 DP_IRAM={dp_used}/1024 CNT0={loops}")
            else:
                used, _ = inspect_medm(engine, img)
                tr = native_trace(out / f"{engine}_inst.log", img, used)
                traces[engine] = tr
                if engine == "uctl":
                    ends = [i for i, (_, w) in enumerate(tr) if w == SIMEND]
                    require(
                        len(ends) == 1 and ends[0] + 1 < len(tr)
                        and all(w == PARK_MEDM for _, w in tr[ends[0] + 1:]),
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
    require(count == 76 and ctl is not None and last_park is not None, "incomplete IRAM verification")
    for unit, tr in traces.items():
        require(len(tr) > ctl[0], f"{unit}: trace ends before UCTL C{ctl[0]}")
    return last_park, ctl


def fixture(shapes):
    raw = [0] * 1024
    edge = (-2**31, -1, 0, 1, 2**31 - 1)
    for g, n in enumerate(shapes):
        for i in range(n):
            if g == 2:
                x = 123456789
            elif i < 5:
                x = edge[i]
            elif g == 0:
                x = -13 * i if i % 2 else 17 * i
            else:
                x = (37 * i + 11 * g) % 127 - 63
            raw[g * PITCH + 1 + i] = x & MASK
    return raw


def clean_c(source_dir, raw, shapes):
    u32 = ctypes.c_uint32
    ptr = ctypes.POINTER(ctypes.c_int32)
    data = (u32 * 1024)(*raw)
    refs = []
    with tempfile.TemporaryDirectory(prefix="cw03_ref_") as tmp:
        lib = Path(tmp) / "reference.so"
        subprocess.run(
            [
                "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-DCASE_NO_MAIN", "-shared", "-fPIC",
                str(source_dir / (CASE_ID + ".c")), "-o", str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).relu
        fn.argtypes = [ptr, ptr, ctypes.c_int]
        fn.restype = None
        for g, n in enumerate(shapes):
            length = max(n, 0)
            offset = g * PITCH + 1
            out_buf = (u32 * (length + 2))(*([C_GUARD] * (length + 2)))
            src = ctypes.cast(ctypes.byref(data, offset * 4), ptr)
            dst = ctypes.cast(ctypes.byref(out_buf, 4), ptr)
            fn(src, dst, n)
            require(out_buf[0] == out_buf[-1] == C_GUARD, f"C guard corrupted frame {g}")
            refs.extend((offset + i, out_buf[1 + i]) for i in range(length))
    return refs


def check(work, source_dir, console, shapes=SHAPES):
    images, out = work / "run/in", work / "run/out"
    text = console.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*" + CASE_ID + r"\s*$", text, re.M), f"not a run of {CASE_ID}")
    require(
        re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", text, re.M)
        and ">> Simulation Start" in text
        and ">> Simulation End" in text,
        "missing upc_noVCD.vrl run identity or completion",
    )
    body = text.split(">> Simulation Start", 1)[1].split("check_result", 1)[0]
    require(
        not re.search(r"%Er" r"ror|%Warning|FATAL|Assertion failed|Reached max sim time|not found", body, re.I),
        "simulator reported an error or warning",
    )

    require(len(shapes) == len(SHAPES) and all(-(1 << 31) <= n <= PITCH - 2 for n in shapes),
            f"invalid six-frame fixture: {shapes}")
    last_park, (last, end) = check_programs(images, out, shapes)
    raw = fixture(shapes)
    exact("raw MB0 input", words(images / "udm_mb0_init.hex"), raw)
    exact("MB2 zero init", words(images / "udm_mb2_init.hex"), [0] * 1024)

    refs = clean_c(source_dir, raw, shapes)
    ports = {di: handshakes(out / f"dsw_di{di}.log", last) for di in ROUTES.values()}
    for do, di in ROUTES.items():
        exact(f"DSW DI{di}/DO{do}", handshakes(out / f"dsw_do{do}.log", last), ports[di])

    inputs, write_data, write_addr = ports[0], ports[1], ports[2]
    offsets = [off for off, _ in refs]
    exact("all source read addresses", [v for _, v in inputs], [MB0_BASE + off for off in offsets])
    exact("all source read returns", ports[20], [(t + 2, raw[off]) for (t, _), off in zip(inputs, offsets)])
    exact("all destination write addresses", [v for _, v in write_addr], [MB2_BASE + off for off in offsets])
    exact("all paired write cycles", [t for t, _ in write_data], [t for t, _ in write_addr])
    exact("all output bits vs clean C", [v for _, v in write_data], [v for _, v in refs])

    last_commit = write_addr[-1][0] + 1 if write_addr else None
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
        writes = write_addr[offset:offset + n]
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
    if last_commit is not None:
        print(f"whole first_MRA={inputs[0][0]} last_commit={last_commit} e2e={last_commit - inputs[0][0]}")
    print(f"write_bitmatch={len(refs)}/{len(refs)} "
          "extra_beats=0 missing_beats=0 stalled_business_beats=0 SIMEND=1")
    return len(refs), representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="optional run root or archive")
    parser.add_argument("--run-dir", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--no-perf", action="store_true", help="suppress performance display only")
    parser.add_argument("--shapes", nargs=len(SHAPES), type=int, metavar="N",
                        help="override the six expected fixture lengths for a custom run")
    args = parser.parse_args()
    if args.directory and args.run_dir:
        parser.error("specify only one run directory")
    source_dir = Path(__file__).resolve().parent
    selected = args.run_dir or args.directory
    root = next(p for p in source_dir.parents if (p / "run_all.py").is_file()) if not selected else None
    work = selected.resolve() if selected else root
    if selected and (work / (CASE_ID + ".c")).is_file():
        source_dir = work
    console = work / "run/out/run_sim.log"
    if not selected and os.environ.get("PUT_CASE_LOG"):
        console = Path(os.environ["PUT_CASE_LOG"]).resolve()
    checked, representative = check(work, source_dir, console, args.shapes or SHAPES)
    if not args.no_perf and representative is not None:
        n, delay, ii = representative
        print(f"=== PERFORMANCE (Heavy / UPT0, N={n}) ===")
        print("dtype           : int32")
        print("core            : Heavy/UPT0")
        print("alu count       : 2 (2 Heavy: H0 read and ReLU, H1 write address)")
        print(f"input num       : {n}")
        if ii is not None:
            print(f"net throughput  : {ii} cyc/result")
            print(f"per-alu ii      : {ii * 2:.4g} alu*cyc/result")
        print("ii bound        : 1 cyc/result")
        print(f"e2e delay       : {delay} cyc (first MRA to last MB2 commit)")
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
