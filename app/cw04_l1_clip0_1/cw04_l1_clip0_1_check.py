#!/usr/bin/env python3
"""Check three-Heavy FP32 Clip, both intermediate stages, and all business transactions."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

CASE_ID = "cw04_l1_clip0_1"
PITCH = 128
C_GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF
PARK_MEDM = 0x8A00FFFFFFFFFFFF
PARK_HEVY = 0x81C00000
SIMEND = 0x1EF00000000

SHAPES = (64, 63, 1, 0, 17)
# Static 6-edge DSW route:
# DI0(H0.TX0)->DO26(p0.MRA), DI20(p0.MRD)->DO0(H0.RX0),
# DI1(H0.TX1)->DO2(H1.RX0)[z], DI3(H1.TX1)->DO4(H2.RX0)[p],
# DI4(H2.TX0)->DO27(p1.MWA), DI5(H2.TX1)->DO28(p1.MWD)
ROUTES = {26: 0, 0: 20, 2: 1, 4: 3, 27: 4, 28: 5}
MB0_BASE = 0x0400
MB2_BASE = 0x1000
SKEW_Z = 17
SKEW_P = 33
SKEW_TOTAL = 41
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
            if addr == 1:
                mask1 = val
            elif addr == 11:
                start_val = val
            elif addr == 12:
                end_val = val
            elif addr == 13 and (val & 1):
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


def expected_h0_cnt0_runs():
    runs = []
    for n in SHAPES:
        if n > SKEW_Z:
            runs.extend([n - SKEW_Z, SKEW_Z - 4])
        elif n > 0:
            if n >= 5:
                runs.append(n - 4)
            if SKEW_Z - n >= 5:
                runs.append((SKEW_Z - n) - 4)
            if n >= 5:
                runs.append(n - 4)
    return runs


def verify_h0_dp(dp_image):
    for idx, want_mask, want_val in ((2, 0x2, 0x80000001), (3, 0x10, 0), (4, 0x200, 1)):
        w = dp_image[idx]
        require(
            (w >> 75) == 0 and ((w >> 32) & MASK) == want_mask and (w & MASK) == want_val,
            f"H0 DP{idx}: unexpected constant load ({w:#x})",
        )
    for idx, want_tx1, want_tx0, want_g3 in (
        (6, 0, 4, 3), (7, 0, 0, 0), (8, 6, 4, 3), (9, 6, 0, 0),
    ):
        w = dp_image[idx]
        require((w >> 75) == 1, f"H0 DP{idx}: not OPR")
        tx1, tx0 = (w >> 72) & 7, (w >> 69) & 7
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
            f"H0 DP{idx}: unexpected BB_LOW encoding ({w:#x})",
        )


def verify_h1_dp(dp_image):
    for idx, want_mask, want_val in ((1, 0x2, 0x3F800001), (2, 0x400, 0x3F800000)):
        w = dp_image[idx]
        require(
            (w >> 75) == 0 and ((w >> 32) & MASK) == want_mask and (w & MASK) == want_val,
            f"H1 DP{idx}: unexpected constant load ({w:#x})",
        )
    for idx, want_tx1 in ((3, 0), (4, 6)):
        w = dp_image[idx]
        require((w >> 75) == 1, f"H1 DP{idx}: not OPR")
        tx1, tx0 = (w >> 72) & 7, (w >> 69) & 7
        r31, r30, r29, r28 = (w >> 54) & 7, (w >> 51) & 7, (w >> 48) & 7, (w >> 45) & 7
        g4, r12, r13 = (w >> 42) & 7, (w >> 39) & 7, (w >> 36) & 7
        g3, r9, r10 = (w >> 33) & 7, (w >> 30) & 7, (w >> 27) & 7
        g0, r0, r1 = (w >> 6) & 7, (w >> 3) & 7, w & 7
        require(
            (tx1, tx0, r31, r30, r29, r28) == (want_tx1, 0, 4, 7, 7, 1)
            and (g4, r12, r13) == (0, 4, 4)
            and (g3, r9, r10) == (1, 3, 5)
            and (g0, r0, r1) == (4, 3, 5),
            f"H1 DP{idx}: unexpected BB_HIGH stage-1 encoding ({w:#x})",
        )


def verify_h2_dp(dp_image):
    for idx, want_mask, want_val in ((1, 0x2, 0x3F800000), (2, 0x200, 1)):
        w = dp_image[idx]
        require(
            (w >> 75) == 0 and ((w >> 32) & MASK) == want_mask and (w & MASK) == want_val,
            f"H2 DP{idx}: unexpected constant load ({w:#x})",
        )
    for idx, want_tx0, want_g3 in ((3, 0, 0), (4, 0, 3), (5, 4, 3)):
        w = dp_image[idx]
        require((w >> 75) == 1, f"H2 DP{idx}: not OPR")
        tx1, tx0 = (w >> 72) & 7, (w >> 69) & 7
        r28 = (w >> 45) & 7
        g3, r9, r10 = (w >> 33) & 7, (w >> 30) & 7, (w >> 27) & 7
        g0, r0, r1 = (w >> 6) & 7, (w >> 3) & 7, w & 7
        require(
            (tx1, tx0, r28) == (1, want_tx0, 1)
            and (g3, r9, r10) == (want_g3, 5, 0)
            and (g0, r0, r1) == (0, 3, 5),
            f"H2 DP{idx}: unexpected BB_HIGH stage-2/MWA encoding ({w:#x})",
        )


def check_programs(images, out):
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
                if upt == 0 and core in (0, 1, 2):
                    continue
                require(not any(img), f"{name}: unused DP IRAM non-zero")
                continue
            engine = unit.removesuffix("_cp")
            active = upt == 0 and engine in ("uctl", "dsw", "upu0", "upu1", "upu2")
            if not active:
                parked = PARK_HEVY if engine in ("upu0", "upu1", "upu2", "upu3") else PARK_MEDM
                require(img[0] == parked and not any(img[1:]), f"{name}: inactive core not parked")
                continue
            if engine in ("upu0", "upu1", "upu2"):
                dp_img = words(images / f"{engine}_dp_iram_init.hex")
                cp_used, dp_used = inspect_heavy(engine, img, dp_img)
                tr = heavy_trace(out / f"{engine}_inst.log", img, cp_used, dp_img, dp_used)
                traces[engine] = tr
                park_pc = cp_used - 1
                park_word = img[park_pc]
                require(park_word & ~0x3FF == 0x81800000, f"{engine}: final CP word is not park")
                park_start = next((t for t, row in enumerate(tr) if row[0] == park_pc), len(tr))
                park_dp = park_word & 0x3FF
                # H2 DP_PASS keeps TX1 selected until the last p is drained. The
                # complete port traces below verify that r2_vld gates later beats.
                require(
                    park_start + 1 < len(tr)
                    and all(cp == park_pc and dp == park_dp for cp, _, dp, _ in tr[park_start + 1:]),
                    f"{engine}: core did not stay in park",
                )
                last_park = park_start if last_park is None else max(last_park, park_start)
                active_shapes = [n for n in SHAPES if n > 0]
                if engine == "upu0":
                    verify_h0_dp(dp_img)
                    loops = check_heavy_cnt0_loops("H0", tr, expected_h0_cnt0_runs())
                elif engine == "upu1":
                    verify_h1_dp(dp_img)
                    loops = check_heavy_cnt0_loops("H1", tr, [(SKEW_P - SKEW_Z) - 2] + active_shapes)
                else:
                    verify_h2_dp(dp_img)
                    loops = check_heavy_cnt0_loops("H2", tr, [(SKEW_TOTAL - SKEW_Z) - 2] + active_shapes)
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


def fixture_banks():
    prefix = (
        0x80000000, 0x00000000, 0x80000001, 0x00000001, 0xBF800000, 0x3F7FFFFF,
        0x3F800000, 0x3F800001, 0xFF7FFFFF, 0x7F7FFFFF, 0x3E800000, 0xC0200000,
    )
    x = [0] * 1024
    for group, n in enumerate(SHAPES):
        for i in range(n):
            if i < len(prefix):
                word = prefix[i]
            else:
                numerator = (47 * i + 19 * group) % 101 - 39
                word = struct.unpack("<I", struct.pack("<f", numerator / 33.0))[0]
            x[PITCH * group + 1 + i] = word
    return (x,)


def reference(source_dir, banks):
    u32 = ctypes.c_uint32
    wptr = ctypes.POINTER(u32)
    fptr = ctypes.POINTER(ctypes.c_float)
    input_images = [(u32 * len(bank))(*bank) for bank in banks]
    refs = []
    with tempfile.TemporaryDirectory(prefix="cw04_ref_") as scratch:
        library = Path(scratch) / "reference.so"
        sources = [
            str(source_dir / (CASE_ID + ".c")),
            str(source_dir / (CASE_ID + "_cmodel.c")),
        ]
        subprocess.run(
            [
                "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-ffp-contract=off", "-fno-fast-math", "-DCASE_NO_MAIN",
                "-fPIC", "-shared", *sources, "-lm", "-o", str(library),
            ],
            check=True,
        )
        api = ctypes.CDLL(str(library))
        standard = api.clip0_1
        standard.argtypes = [fptr, fptr, ctypes.c_int]
        standard.restype = None
        model = api.cw04_l1_clip0_1_cmodel
        model.argtypes = [wptr, wptr, ctypes.c_int]
        model.restype = None

        for group, n in enumerate(SHAPES):
            offset = group * PITCH + 1
            ins = [ctypes.cast(ctypes.byref(img, 4 * offset), fptr) for img in input_images]
            output_size = max(n, 0) + 2
            out_t = u32 * output_size
            result = out_t(*([C_GUARD] * output_size))
            standard(*ins, ctypes.cast(ctypes.byref(result, 4), fptr), n)
            require(result[0] == result[-1] == C_GUARD, f"clean C wrote outside group {group}")
            modeled = out_t(*([C_GUARD] * output_size))
            model(
                ctypes.cast(ins[0], wptr),
                ctypes.cast(ctypes.byref(modeled, 4), wptr),
                n,
            )
            exact(f"cmodel versus clean C, group {group}", list(modeled), list(result))
            refs.extend((offset + i, result[1 + i]) for i in range(n))
    return refs


def check(work, source_dir, console):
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

    require(len(SHAPES) == 5 and all(-(1 << 31) <= n <= PITCH - 2 for n in SHAPES),
            f"invalid five-frame fixture: {SHAPES}")
    last_park, (last, end) = check_programs(images, out)
    banks = fixture_banks()
    exact("raw MB0 input", words(images / "udm_mb0_init.hex"), banks[0])
    exact("MB2 zero init", words(images / "udm_mb2_init.hex"), [0] * 1024)

    refs = reference(source_dir, banks)
    print(f"FP32 clean C vs cmodel: {len(refs)}/{len(refs)} exact, max_ulp=0 max_abs=0")

    ports = {di: handshakes(out / f"dsw_di{di}.log", last) for di in ROUTES.values()}
    # This simulator monitors the UDM routes and DO0. The two internal
    # destinations DO2/DO4 are covered by static routing and the z/p checks.
    for do in (0, 26, 27, 28):
        di = ROUTES[do]
        exact(f"DSW DI{di}/DO{do}", handshakes(out / f"dsw_do{do}.log", last), ports[di])

    inputs, z_tr, p_tr, wa, wd = ports[0], ports[1], ports[3], ports[4], ports[5]
    offsets = [off for off, _ in refs]
    exact("all source read addresses", [v for _, v in inputs], [MB0_BASE + off for off in offsets])
    exact("all source read returns", ports[20], [(t + 2, banks[0][off]) for (t, _), off in zip(inputs, offsets)])
    # With MB2 initially zero, exact comparison of the complete write-address
    # trace also checks that nothing writes to the guard words or empty pages.
    exact("all destination write addresses", [v for _, v in wa], [MB2_BASE + off for off in offsets])
    exact("all paired write cycles", [t for t, _ in wd], [t for t, _ in wa])
    exact("all output bits vs clean C and cmodel", [v for _, v in wd], [v for _, v in refs])

    last_commit = wa[-1][0] + 1 if wa else None
    drained = last_park if last_commit is None else max(last_commit, last_park)
    require(16 <= end - drained <= 32,
            f"SIMEND C{end} must follow commit {last_commit} and park C{last_park} by 16–32 cycles")
    print(f"last_commit={last_commit} last_park=C{last_park} SIMEND=C{end}")

    # Verify exact inter-core lower-clipped z[i] (DI1) and shifted-masked p[i] (DI3)
    exp_z, exp_p = [], []
    for (t, _), off in zip(inputs, offsets):
        u = banks[0][off]
        z = u if u <= 0x80000000 else 0
        signed_z = z - 0x100000000 if z >= 0x80000000 else z
        keep_hi = 1 if signed_z < 0x3F800001 else 0
        p = ((z - 0x3F800000) & MASK) if keep_hi else 0
        exp_z.append((t + SKEW_Z, z))
        exp_p.append((t + SKEW_P, p))
    exact("H0->H1 lower-clipped z[i] on DI1", z_tr, exp_z)
    exact("H1->H2 shifted-masked p[i] on DI3", p_tr, exp_p)

    offset = 0
    representative = None
    for group, n in enumerate(SHAPES):
        if n <= 0:
            print(f"group={group} n={n} reads=0 writes=0")
            continue
        reads = inputs[offset:offset + n]
        writes = wa[offset:offset + n]
        rd_gaps = [b[0] - a[0] for a, b in zip(reads, reads[1:])]
        wr_gaps = [b[0] - a[0] for a, b in zip(writes, writes[1:])]
        require(all(1 <= g <= II_LIMIT for g in rd_gaps + wr_gaps), f"frame {group}: II exceeds {II_LIMIT}")
        exact(f"frame {group} per-item skew", [w[0] - r[0] for w, r in zip(writes, reads)], [SKEW_TOTAL] * n)
        commit = writes[-1][0] + 1
        delay = commit - reads[0][0]
        if representative is None:
            representative = (n, delay, max(wr_gaps, default=None))
        print(
            f"group={group} n={n} first_MRA={reads[0][0]} last_MRA={reads[-1][0]} "
            f"first_pair={writes[0][0]} last_pair={writes[-1][0]} last_commit={commit} "
            f"e2e={delay} read_gaps={sorted(set(rd_gaps))} write_gaps={sorted(set(wr_gaps))} "
            f"intervals={n - 1} skew={SKEW_TOTAL}"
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
    checked, representative = check(work, source_dir, console)
    if not args.no_perf and representative is not None:
        n, delay, ii = representative
        print(f"=== PERFORMANCE (Heavy / UPT0, N={n}) ===")
        print("dtype           : fp32")
        print("core            : Heavy/UPT0")
        print("alu count       : 3 (3 Heavy: H0 lower clamp, H1 upper threshold, H2 restore and write)")
        print(f"input num       : {n}")
        if ii is not None:
            print(f"net throughput  : {ii} cyc/result")
            print(f"per-alu ii      : {ii * 3:.4g} alu*cyc/result")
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
