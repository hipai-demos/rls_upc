#!/usr/bin/env python3
"""Verify cw12_Stencil business reads, ordered sums and paired writes."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

CASE_ID = "cw12_Stencil"
SHAPES = ((6, 6), (8, 8), (1, 1), (1, 63), (7, 5), (33, 1), (0, 8), (2, 0))
BASES = (0, 128, 256, 768, 384, 512, 640, 704)
GUARD = 0x5AA55AA5
PARK_MEDM = 0x8A00FFFFFFFFFFFF
PARK_HEVY = 0x81C00000
PARK_HEVY_ACTIVE = 0x81800000
SIMEND = 0x1EF00000000
ACTIVE_HEVY = (0, 1, 2)
ACTIVE_MEDM = (5,)
ROUTES = {
    26: 0,   # H0.TX0 (DI0)  -> p0.MRA
    29: 1,   # H0.TX1 (DI1)  -> p1.MRA
    27: 5,   # H2.TX1 (DI5)  -> p1.MWA
    28: 4,   # H2.TX0 (DI4)  -> p1.MWD
    10: 20,  # p0.MRD (DI20) -> M5.RX0
    11: 21,  # p1.MRD (DI21) -> M5.RX1
    2: 11,   # M5.TX1 (DI11) -> H1.RX0 (s/w)
    3: 10,   # M5.TX0 (DI10) -> H1.RX1 (c+n/v+e)
    4: 2,    # H1.TX0 (DI2)  -> H2.RX0
}
FUSED_ROUTES = {
    29: 3,   # H1.TX1 (DI3) -> p1.MRA, padded MB1 stream
    0: 21,   # p1.MRD (DI21) -> H0.RX0 and H0.RX1
    1: 21,
    2: 1,    # H0.TX1 (DI1) -> H1.RX0, south
    3: 0,    # H0.TX0 (DI0) -> H1.RX1, c+n
    26: 7,   # H3.TX1 (DI7) -> p0.MRA, raw MB0 stream
    10: 20,  # p0.MRD (DI20) -> M5.RX0
    11: 2,   # H1.TX0 (DI2) -> M5.RX1, (c+n)+s
    6: 11,   # M5.TX1 (DI11) -> H3.RX0, west
    7: 10,   # M5.TX0 (DI10) -> H3.RX1, add east
    4: 6,    # H3.TX0 (DI6) -> H2.RX0, add west
    27: 5,   # H2.TX1 (DI5) -> p1.MWA
    28: 4,   # H2.TX0 (DI4) -> p1.MWD
}
LOGGED_DOS = (0, 1, 4, 6, 26, 27, 28, 32, 38, 48, 49, 52, 55, 58)
FUSED_FIRST_MRA = 27
FUSED_FRAME_OVERLAP = 38


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    if isinstance(actual, int) or isinstance(expected, int):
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
    """Read every cycle of a DSW port log, asserting continuity and zero backpressure."""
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
        fields = line.split()
        require(len(fields) == 5, f"unexpected Heavy trace format in {path.name}")
        cycle, cp_pc, cp_inst, dp_pc, dp_inst = fields
        require(int(cycle) == len(trace), f"discontinuous {path.name}")
        trace.append((int(cp_pc), int(cp_inst, 16), int(dp_pc), int(dp_inst, 16)))
    require(trace, f"empty {path.name}")
    return trace


def check_medm_targets(name, image):
    used = max((i + 1 for i, word in enumerate(image) if word), default=0)
    require(0 < used <= 1024, f"{name}: invalid image extent {used}")
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not (word >> 63):
            continue
        test = (word >> 61) & 1
        destination = (word >> 48) & 511
        if ((word >> 59) & 3) == 2:
            targets.add(pc + destination if test else destination)
        if test and ((word >> 57) & 3) == 2:
            targets.add(destination)
    require(all(0 <= address < used for address in targets), f"{name}: branch outside image")
    return used, sorted(targets)


def checked_programs(images, out, active_heavy, routes):
    medm_traces = {}
    heavy_traces = {}
    heavy_images = {}
    ctl = None
    count = 0
    for upt in range(4):
        prefix = "" if upt == 0 else f"upt{upt}_"
        for unit in (
            "uctl",
            "dsw",
            "tpu",
            *(f"upu{c}_dp" for c in range(8)),
            *(f"upu{c}_cp" for c in range(8)),
        ):
            name = prefix + unit
            image = words(images / f"{name}_iram_init.hex")
            require(len(image) == 1024, f"{name}: IRAM image must contain 1024 words")
            count += 1
            if unit == "tpu":
                require(not any(image), f"{name}: unused TPU IRAM has active instructions")
                continue
            if unit.endswith("_dp"):
                core = int(unit[3])
                if upt == 0 and core in active_heavy:
                    used_dp = max((i + 1 for i, w in enumerate(image) if w), default=0)
                    require(0 < used_dp <= 1024, f"{name}: invalid Heavy DP extent {used_dp}")
                    heavy_images[core] = (used_dp, image)
                else:
                    require(not any(image), f"{name}: unused DP IRAM has active instructions")
                continue

            engine = unit.removesuffix("_cp")
            is_active_hevy = upt == 0 and engine in {f"upu{c}" for c in active_heavy}
            is_active_medm = upt == 0 and (
                engine in ("dsw", "uctl") or engine in {f"upu{c}" for c in ACTIVE_MEDM}
            )
            if not (is_active_hevy or is_active_medm):
                parked = PARK_HEVY if engine in ("upu0", "upu1", "upu2", "upu3") else PARK_MEDM
                require(image[0] == parked and not any(image[1:]), f"{name}: not parked")
                continue

            if is_active_hevy:
                core = int(engine[3])
                used_cp = max((i + 1 for i, w in enumerate(image) if w), default=0)
                require(0 < used_cp <= 1024, f"{name}: invalid Heavy CP extent {used_cp}")
                used_dp, dp_img = heavy_images[core]
                for pc, word in enumerate(image[:used_cp]):
                    dppc = word & 0x3FF
                    require(dppc < used_dp, f"{name}: CP[{pc}] references DP[{dppc}] >= {used_dp}")
                    if word >> 31:
                        val = (word >> 12) & 0x3FF
                        m01 = (word >> 25) & 7
                        m00 = (word >> 22) & 7
                        if m00 == 0:
                            require(val < used_cp, f"{name}: CP[{pc}] M00_ADDR {val} >= {used_cp}")
                        if m01 == 0 and ((word >> 28) & 3) != 0:
                            require(val < used_cp, f"{name}: CP[{pc}] M01_ADDR {val} >= {used_cp}")
                trace = heavy_trace(out / f"{engine}_inst.log")
                require(
                    all(
                        0 <= cp_pc < used_cp
                        and cp_w == image[cp_pc]
                        and 0 <= dp_pc < used_dp
                        and dp_w == dp_img[dp_pc]
                        for cp_pc, cp_w, dp_pc, dp_w in trace
                    ),
                    f"{name}: executed Heavy CP/DP trace differs from assembled image",
                )
                heavy_traces[core] = trace
                print(f"H{core} CP_IRAM={used_cp}/1024 DP_IRAM={used_dp}/1024")
                continue

            used, targets = check_medm_targets(name, image)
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
                packed = sum((word & 0xFFFFFFFF) << (32 * i) for i, word in enumerate(image[:14]))
                want = sum((di + 1) << (6 * do) for do, di in routes.items())
                require(
                    packed == want
                    and all(w >> 32 == 0x10 + i for i, w in enumerate(image[:14]))
                    and image[14] == PARK_MEDM
                    and all(pc == 14 for pc, _ in trace[14:]),
                    "unexpected or changing DSW route",
                )
                print(f"DSW IRAM={used}/1024 static_routes={routes}")
            else:
                core = int(engine[3:])
                modes = [w & 0xFFFFFFFF for _, w in trace if w >> 32 == 15]
                exact(f"M{core} lane modes", modes, [8])
                medm_traces[core] = trace
                print(f"M{core} IRAM={used}/1024 direct_targets={len(targets)}")
    require(count == 76 and ctl is not None, "incomplete IRAM or missing control trace")
    return medm_traces, heavy_traces, ctl


def run_binding(console):
    text = console.read_text(encoding="utf-8")
    require(
        re.search(r"^-case\s*:\s*" + CASE_ID + r"\s*$", text, re.M),
        f"{console}: not a run of {CASE_ID}",
    )
    require(
        re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", text, re.M)
        and ">> Simulation Start" in text
        and ">> Simulation End" in text,
        "missing model or simulation completion",
    )
    execution = text.split("======== [4/5] run_sim ========", 1)[-1].split("======== [5/5]", 1)[0]
    require(
        not re.search(
            r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time|not found",
            execution,
            re.I,
        ),
        "simulation diagnostic",
    )


def fpword(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def cell_count(h, w):
    return h * w if h > 0 and w > 0 else 0


def fixture():
    raw, vertical = [0] * 1024, [0] * 1024
    for group, ((h, w), base) in enumerate(zip(SHAPES, BASES)):
        if not cell_count(h, w):
            continue
        for r in range(h):
            for j in range(w):
                x = f32(((31 * r * r + 17 * j * j + 7 * r * j + 19 * group) % 211 - 98) * f32(0.13))
                y = f32((2 * r - j) * f32(0.047))
                raw[base + 1 + r * w + j] = fpword(-1.75 if group == 2 else x + y)
        for r in range(h + 2):
            source = base + 1 + min(max(r - 1, 0), h - 1) * w
            dest = base + 1 + r * w
            vertical[dest : dest + w] = raw[source : source + w]
    return raw, vertical


def reference(source, raw):
    u32 = ctypes.c_uint32
    ptr = ctypes.POINTER(ctypes.c_float)
    data = (u32 * 1024)(*raw)
    groups = []
    with tempfile.TemporaryDirectory(prefix="codex_cw12_ref_") as tmp:
        library = Path(tmp) / "reference.so"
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
                "-o",
                str(library),
            ],
            check=True,
        )
        api = ctypes.CDLL(str(library))
        standard = api.Stencil
        standard.argtypes = [ptr, ptr, ctypes.c_int, ctypes.c_int]
        standard.restype = None
        model = api.cw12_Stencil_cmodel
        model.argtypes = standard.argtypes + [ptr]
        model.restype = None
        for group, ((h, w), base) in enumerate(zip(SHAPES, BASES)):
            n = cell_count(h, w)
            expected = (u32 * (n + 2))(*([GUARD] * (n + 2)))
            independent = (u32 * (n + 2))(*([GUARD] * (n + 2)))
            steps = (u32 * max(1, 4 * n))()
            src = ctypes.cast(ctypes.byref(data, 4 * (base + 1)), ptr)
            standard(src, ctypes.cast(ctypes.byref(expected, 4), ptr), h, w)
            model(src, ctypes.cast(ctypes.byref(independent, 4), ptr), h, w, ctypes.cast(steps, ptr))
            exact(f"frame {group} cmodel vs clean C", list(independent), list(expected))
            exact(f"frame {group} clean C guards", [expected[0], expected[-1]], [GUARD, GUARD])
            groups.append((list(expected[1:-1]), [tuple(steps[4 * i : 4 * i + 4]) for i in range(n)]))
    return groups


def check_m5_h_window(m5_trace, t_mra, idx, col, width):
    """Verify M5 rotating 3-slot capture and horizontal east/west clamping at exact Native instructions."""
    capture = m5_trace[t_mra + 4][1]
    issue = m5_trace[t_mra + 6][1]
    e_slot = (idx if col == width - 1 else idx + 1) % 3
    w_slot = (idx if col == 0 else idx - 1) % 3
    require(
        capture >> 63 and ((capture >> 24) & 7) == (idx % 3),
        f"C{t_mra + 4}: M5 raw[{idx}] not captured into rotating slot R{idx % 3}",
    )
    require(
        issue >> 63
        and ((issue >> 36) & 63) == 32
        and (issue & 7) == 3
        and ((issue >> 3) & 7) == e_slot
        and ((issue >> 9) & 7) == w_slot
        and ((issue >> 12) & 7) == w_slot,
        f"C{t_mra + 6}: M5 horizontal FADDS/OR slot mismatch for cell {idx} (col={col}/{width})",
    )


def check_m5_v_reuse(m5_trace, t_mra, idx, n, width):
    """Check that each add and south forwarding uses the sampled register."""
    capture = m5_trace[t_mra + 4][1]
    add = m5_trace[t_mra + 5][1]
    center_reg = (capture >> 24) & 7
    north_reg = (capture >> 33) & 7
    require(
        capture >> 63 and center_reg != 7 and north_reg != 7 and center_reg != north_reg
        and add >> 63 and ((add >> 36) & 63) == 32
        and (add & 7) == center_reg and ((add >> 3) & 7) == north_reg,
        f"C{t_mra + 5}: M5 FADDS does not consume the captured center/north of cell {idx}",
    )

    south_capture = m5_trace[t_mra + width + 4][1]
    south_reg = (south_capture >> (24 if idx < n - width else 33)) & 7
    forward = m5_trace[t_mra + width + 5][1]
    require(
        south_capture >> 63 and south_reg != 7
        and forward >> 63 and ((forward >> 42) & 63) == 9
        and ((forward >> 9) & 7) == south_reg and ((forward >> 12) & 7) == south_reg,
        f"C{t_mra + width + 5}: M5 OR does not forward the captured south of cell {idx}",
    )


def check_frames(ports, m5_trace, banks, groups):
    raw, vertical = banks
    expected = {di: [] for di in (0, 1, 2, 4, 5, 10, 11, 20, 21)}
    count = 0
    p0_idx = 0
    representative = None

    for g, ((h, w), base, (results, steps)) in enumerate(zip(SHAPES, BASES, groups)):
        n = cell_count(h, w)
        if not n:
            print(f"group={g} shape={h}x{w} business_reads=0 V_writes=0 H_writes=0")
            continue

        v0 = ports[0][p0_idx][0]
        h0 = ports[0][p0_idx + n][0]
        if p0_idx:
            require(v0 > expected[5][-1][0] + 1, f"frame {g}: preceding output overlaps new frame")

        if h > 1 and 1 <= w <= 8:
            # A center word doubles as the south neighbor one row earlier.
            # Read the clamped bottom row through p1 after the c/n stream.
            align_delay = max(w - 6, 0)
            for i, (first, v, _, _) in enumerate(steps):
                t = v0 + i
                offset = base + 1 + i
                south_offset = offset + w if i < n - w else offset
                expected[0].append((t, 0x0C000C00 + offset))
                expected[20].append((t + 2, raw[offset]))
                expected[21].append((t + 2, vertical[offset]))
                expected[10].append((t + 13, first))
                expected[11].append((t + w + 7, raw[south_offset]))
                expected[2].append((t + 30 + align_delay, v))
                expected[5].append((t + 36 + align_delay, 0x1000 + offset))
                expected[4].append((t + 36 + align_delay, v))
                check_m5_v_reuse(m5_trace, t, i, n, w)
            for col in range(w):
                t = v0 + n + col
                offset = base + 1 + n + w + col
                expected[1].append((t, 0x800 + offset))
                expected[21].append((t + 2, vertical[offset]))
            v_last_mra = v0 + n + w - 1
            v_last_commit = v0 + n - 1 + 37 + align_delay
            require(h0 == v_last_commit + 6, f"frame {g}: expected six cycles from V commit to H read")
            v_ii = 1
            v_reads = n + w
        elif h == 1:
            # V phase II=1 (n == s == c, single MCAST2 read per cell!)
            for i, (first, v, _, _) in enumerate(steps):
                t = v0 + i
                offset = base + 1 + i
                expected[0].append((t, 0x0C000C00 + offset))
                expected[20].append((t + 2, raw[offset]))
                expected[21].append((t + 2, vertical[offset]))
                expected[11].append((t + 7, raw[offset]))
                expected[10].append((t + 13, first))
                expected[2].append((t + 30, v))
                expected[5].append((t + 36, 0x1000 + offset))
                expected[4].append((t + 36, v))
                require(m5_trace[t + 4][1] >> 63, f"C{t + 4}: REG inside M5 V1 capture")
                require(m5_trace[t + 5][1] >> 63, f"C{t + 5}: REG inside M5 V1 issue")
            v_last_mra = v0 + (n - 1)
            v_last_commit = v_last_mra + 37
            v_ii = 1 if n > 1 else "NA"
            v_reads = n
        else:
            # V phase II=2 (MCAST2 c/n + unicast s)
            for i, (first, v, _, _) in enumerate(steps):
                t = v0 + 2 * i
                offset = base + 1 + i
                s_offset = offset + 2 * w
                expected[0].append((t, 0x0C000C00 + offset))
                expected[1].append((t + 1, 0x800 + s_offset))
                expected[20].append((t + 2, raw[offset]))
                expected[21].extend(((t + 2, vertical[offset]), (t + 3, vertical[s_offset])))
                expected[10].append((t + 13, first))
                expected[11].append((t + 13, vertical[s_offset]))
                expected[2].append((t + 30, v))
                expected[5].append((t + 36, 0x1000 + offset))
                expected[4].append((t + 36, v))
                require(
                    all(m5_trace[k][1] >> 63 for k in (t + 4, t + 5, t + 11)),
                    f"C{t}: REG inside M5 V2 stream",
                )
            v_last_mra = v0 + 2 * (n - 1) + 1
            v_last_commit = v_last_mra + 36
            v_ii = 2
            v_reads = 2 * n

        require(h0 > v_last_commit, f"frame {g}: H_first_MRA C{h0} does not follow V_last_commit C{v_last_commit}")

        # H phase II=1 with ZERO row-boundary drain (all shapes!)
        for i, (_, v, through_east, full) in enumerate(steps):
            row, col = divmod(i, w)
            t = h0 + i
            offset = base + 1 + i
            expected[0].append((t, 0x400 + offset))
            expected[1].append((t + 1, 0x1000 + offset))
            expected[20].append((t + 2, raw[offset]))
            expected[21].append((t + 3, v))
            expected[11].append((t + 8, raw[offset - (col > 0)]))
            expected[10].append((t + 14, through_east))
            expected[2].append((t + 31, full))
            expected[5].append((t + 44, 0x2000 + offset))
            expected[4].append((t + 44, results[i]))
            check_m5_h_window(m5_trace, t, i, col, w)
            require(
                all(m5_trace[k][1] >> 63 for k in (t + 4, t + 5, t + 6)),
                f"C{t}: REG inside M5 H stream",
            )

        h_last_mra = h0 + (n - 1)
        h_last_commit = expected[5][-1][0] + 1
        elapsed = h_last_commit - v0
        print(
            f"group={g} shape={h}x{w} first_MRA={v0} V_last_MRA={v_last_mra} "
            f"V_last_commit={v_last_commit} H_first_MRA={h0} H_last_MRA={h_last_mra} "
            f"first_out_pair={h0 + 44} last_out_pair={expected[5][-1][0]} "
            f"last_commit={h_last_commit} e2e={elapsed} "
            f"V_II={v_ii} H_II={1 if n > 1 else 'NA'} H_row_gap={0 if h > 1 else 'NA'} "
            f"H_raw_reads={n} H_partial_reads={n} V_reads={v_reads}"
        )
        p0_idx += 2 * n
        count += n
        if representative is None:
            representative = h, w, elapsed, v_ii

    for di, events in expected.items():
        exact(f"DI{di} business phase values and timing", ports[di], events)
    print(
        f"clean_C_vs_cmodel={count}/{count} "
        f"ordered_add_stages={4 * count}/{4 * count} window_cells={count}"
    )
    return count, representative


def check_fused_frames(ports, m5_trace, banks, groups):
    raw, vertical = banks
    expected = {di: [] for di in FUSED_ROUTES.values()}
    representative = None
    last_commit = None
    count = 0

    for g, ((h, w), base, (results, steps)) in enumerate(zip(SHAPES, BASES, groups)):
        n = cell_count(h, w)
        if not n:
            print(f"group={g} shape={h}x{w} business_reads=0 MB3_writes=0")
            continue
        require(h == 1 or 1 <= w <= 8, f"frame {g}: unsupported fused width {w}")

        previous_commit = last_commit
        t = FUSED_FIRST_MRA if previous_commit is None else previous_commit - FUSED_FRAME_OVERLAP
        # The different receivers of the same MB1 stream consume it at different offsets.
        offset = base + 1
        if h == 1:
            read_words = n
            south_offset = offset
            q0, s0 = t + 17, t + 10
        else:
            read_words = n + 2 * w
            south_offset = offset + 2 * w
            align = int(w == 8) - int(w == 1)
            q0, s0 = t + 17 + w - align, t + 10 + 2 * w - align
        v0 = max(q0, s0) + 15
        out0 = v0 + 40
        last_commit = out0 + n

        expected[3].extend((t + i, 0x800 + offset + i) for i in range(read_words))
        expected[21].extend((t + 2 + i, vertical[offset + i]) for i in range(read_words))
        for i, (first, v, through_east, full) in enumerate(steps):
            col = i % w
            pos = offset + i
            expected[0].append((q0 + i, first))
            expected[1].append((s0 + i, vertical[south_offset + i]))
            expected[2].append((v0 + i, v))
            expected[7].append((v0 - 2 + i, 0x400 + pos))
            expected[20].append((v0 + i, raw[pos]))
            expected[11].append((v0 + 6 + i, raw[pos - (col > 0)]))
            expected[10].append((v0 + 12 + i, through_east))
            expected[6].append((v0 + 27 + i, full))
            expected[5].append((out0 + i, 0x2000 + pos))
            expected[4].append((out0 + i, results[i]))
            check_m5_h_window(m5_trace, v0 - 2 + i, i, col, w)

        elapsed = last_commit - t
        gap = t - previous_commit if previous_commit is not None else "NA"
        ii = 1 if n > 1 else "NA"
        print(
            f"group={g} shape={h}x{w} first_MRA={t} MB1_last_MRA={t + read_words - 1} "
            f"MB0_first_MRA={v0 - 2} MB0_last_MRA={v0 + n - 3} "
            f"first_out_pair={out0} last_out_pair={last_commit - 1} "
            f"last_commit={last_commit} e2e={elapsed} II={ii} frame_gap={gap} "
            f"MB1_reads={read_words} MB0_reads={n}"
        )
        count += n
        if representative is None:
            representative = h, w, elapsed, ii

    for di, events in ports.items():
        exact(f"DI{di} fused values and timing", events, expected.get(di, []))
    print(
        f"clean_C_vs_cmodel={count}/{count} "
        f"ordered_add_stages={4 * count}/{4 * count} window_cells={count}"
    )
    return count, representative


def verify(work, source):
    images, out = work / "run/in", work / "run/out"
    fused = any(words(images / "upu3_dp_iram_init.hex"))
    active_heavy = (*ACTIVE_HEVY, 3) if fused else ACTIVE_HEVY
    routes = FUSED_ROUTES if fused else ROUTES
    medm_traces, heavy_traces, (last, end) = checked_programs(images, out, active_heavy, routes)
    banks = fixture()
    for bank, expected_bank in enumerate((*banks, [0] * 1024, [0] * 1024)):
        exact(f"MB{bank} initialization", words(images / f"udm_mb{bank}_init.hex"), expected_bank)

    traced_dis = range(38) if fused else sorted(set(routes.values()))
    traced_dos = LOGGED_DOS if fused else (4, 26, 27, 28)
    ports = {di: handshakes(out / f"dsw_di{di}.log", last) for di in traced_dis}
    for do in traced_dos:
        di = routes.get(do)
        label = f"DO{do} from DI{di}" if di is not None else f"unused DO{do}"
        exact(label, handshakes(out / f"dsw_do{do}.log", last), ports.get(di, []))

    exact("all paired MWA/MWD cycles", [t for t, _ in ports[5]], [t for t, _ in ports[4]])

    # p1.MRA and p1.MWA may overlap on different banks.
    p1_mra = 3 if fused else 1
    p1_mra_by_cyc = {t: (a >> 10) & 0xFFFF for t, a in ports[p1_mra]}
    for t, a in ports[5]:
        w_mask = (a >> 10) & 0xFFFF
        if t in p1_mra_by_cyc:
            r_mask = p1_mra_by_cyc[t]
            require(
                (r_mask & w_mask) == 0,
                f"C{t}: same-bank p1 read/write conflict (r_mask={r_mask:#x}, w_mask={w_mask:#x})",
            )

    groups = reference(source, banks[0])
    check_business = check_fused_frames if fused else check_frames
    count, representative = check_business(ports, medm_traces[5], banks, groups)

    parks = []
    for core, trace in (*heavy_traces.items(), *medm_traces.items()):
        park = PARK_HEVY_ACTIVE if core in active_heavy else PARK_MEDM
        last_active = max((t for t, (_, word, *_) in enumerate(trace) if word != park), default=-1)
        require(last_active + 1 < end and len(trace) > end, f"UPU{core}: missing final park before SIMEND")
        parks.append(last_active + 1)
    last_park = max(parks)
    last_commit = ports[5][-1][0] + 1 if ports[5] else None
    quiet_cycles = end - max(last_commit or 0, last_park)
    require(16 <= quiet_cycles <= 32, f"SIMEND tail {quiet_cycles} cycles from final commit/park")
    if last_commit is not None:
        first_mra = ports[3 if fused else 0][0][0]
        print(f"whole first_MRA={first_mra} last_commit={last_commit} whole_e2e={last_commit - first_mra}")
    partial_count = 0 if fused else count
    print(f"MB2_partial_write_bitmatch={partial_count}/{partial_count} MB3_result_write_bitmatch={count}/{count} "
          f"last_park=C{last_park} quiet_cycles={quiet_cycles} extra_beats=0 missing_beats=0 SIMEND=1")
    return count, representative, fused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--run-dir", type=Path, help="explicit run directory (containing in/ and out/)")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    if args.run_dir:
        run_dir = args.run_dir.resolve()
        work = run_dir.parent if run_dir.name == "run" else run_dir
        if not (work / "run/in").is_dir() and (run_dir / "in").is_dir():
            # Support passing .../run directly
            work_in_out = run_dir
            console = work_in_out / "out/run_sim.log"
            # Synthesize parent view when run_dir itself holds in/ and out/
            class _Proxy:
                def __truediv__(self, sub):
                    if sub.startswith("run/"):
                        return work_in_out / sub[4:]
                    return work_in_out / sub
            work = _Proxy()
        else:
            console = work / "run/out/run_sim.log"
    elif args.directory:
        work = args.directory.resolve()
        if (work / (CASE_ID + ".c")).is_file():
            source = work
        console = work / "run/out/run_sim.log"
    else:
        work = next(p for p in source.parents if (p / "run_all.py").is_file())
        console = Path(os.environ.get("PUT_CASE_LOG", work / "run/out/run_sim.log"))
    run_binding(console)
    count, representative, fused = verify(work, source)
    if representative is not None:
        h, w, delay, v_ii = representative
        print(f"=== PERFORMANCE ({h}x{w} / UPT0) ===")
        print("dtype           : fp32")
        print("core            : Mixed/UPT0")
        if fused:
            print("alu count       : 6 (4H+1M: H0/H1 vertical, M5/H3 horizontal, H2 scale/write)")
        else:
            print("alu count       : 5 (3H+1M: H0 addr, M5 2-lane FP32+OR, H1 FP32, H2 FP32+MWA)")
        print(f"input num       : {h * w}")
        if h * w == 1:
            print("net throughput  : NA (one cell)")
            print("per-alu ii      : NA (one cell)")
        elif fused:
            print("net throughput  : 1 cyc/result (fused, zero row gap)")
            print("per-alu ii      : 6 alu*cyc/result (fused)")
        else:
            total_ii = v_ii + 1
            print(f"net throughput  : {total_ii} cyc/result (V II={v_ii} + H II=1, zero H row gap)")
            print(f"per-alu ii      : {total_ii * 5} alu*cyc/result (V and H combined)")
        print(f"e2e delay       : {delay} cyc (first vertical MRA to last MB3 commit)")
        print(f"e2e throughput  : {delay / (h * w):.4g} cyc/input")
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
