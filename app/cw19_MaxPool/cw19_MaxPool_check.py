#!/usr/bin/env python3
"""cw19_MaxPool: formal traffic, independent C reference, cross-window reuse, OFG/CNT verification and business transactions."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CASE_ID = "cw19_MaxPool"
GUARD = 0x5AA55AA5
PARK_MEDM = 0x8A00FFFFFFFFFFFF
PARK_HEAVY = 0x81C00000
PARK_HEAVY_HOLD = 0x81800000
SIMEND = 0x1EF00000000
PITCH = 80
SHAPES = (
    (16, 2, 2), (18, 3, 2), (5, 1, 2), (2, 3, 1), (4, 0, 1), (4, 2, 0),
    (64, 2, 2), (65, 3, 2), (67, 5, 3), (1, 1, 1), (0, 2, 2),
)
ACTIVE_HEAVY = (0, 1)
ACTIVE_MEDM = (4,)
ROUTES = {26: 0, 27: 1, 28: 2, 8: 20, 9: 21, 2: 8}
PAIR_MRA = 0x0C000C00
ALUS = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def window_count(n, k, stride):
    return 1 + (n - k) // stride if k > 0 and stride > 0 and n >= k else 0


def generic_period(k):
    return 3 * k + 14


def paired_layout(k, stride):
    return (k, stride) == (2, 2)


def generic_path(k, stride, count):
    return k > 1 and (k, stride) not in ((2, 1), (2, 2)) and (
        count < 8 or (k, stride) not in ((3, 2), (5, 3))
    )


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


def handshakes(path, last_control_cycle):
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


def native_trace(path):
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
        require(len(parts) == 5, f"invalid heavy trace row in {path.name}")
        cyc, cp_pc, cp_w, dp_pc, dp_w = (
            int(parts[0]), int(parts[1]), int(parts[2], 16), int(parts[3]), int(parts[4], 16)
        )
        require(cyc == len(trace), f"discontinuous {path.name}")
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
        dest = (word >> 48) & 511
        if ((word >> 59) & 3) == 2:
            targets.add(pc + dest if test else dest)
        if test and ((word >> 57) & 3) == 2:
            targets.add(dest)
    require(all(0 <= addr < used for addr in targets), f"{name}: branch outside image")
    return used, sorted(targets)


def check_heavy_image(name, cp_img, dp_img):
    cp_used = max((i + 1 for i, w in enumerate(cp_img) if w), default=0)
    dp_used = max((i + 1 for i, w in enumerate(dp_img) if w), default=0)
    require(0 < cp_used <= 1024 and 0 < dp_used <= 1024, f"{name}: invalid CP/DP extent {cp_used}/{dp_used}")
    for pc, word in enumerate(cp_img[:cp_used]):
        dppc = word & 0x3FF
        require(dppc < dp_used, f"{name}: CP[{pc}] references DP[{dppc}] >= {dp_used}")
        if word >> 31:
            val = (word >> 12) & 0x3FF
            m01 = (word >> 25) & 7
            m00 = (word >> 22) & 7
            if m00 == 0:
                require(val < cp_used, f"{name}: CP[{pc}] M00_ADDR {val} >= {cp_used}")
            if m01 == 0 and ((word >> 28) & 3) != 0:
                require(val < cp_used, f"{name}: CP[{pc}] M01_ADDR {val} >= {cp_used}")
    return cp_used, dp_used


def checked_programs(images, out, counts):
    traces = {}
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
            image = words(images / f"{name}_iram_init.hex")
            require(len(image) == 1024, f"{name}: IRAM image must contain 1024 words")
            count += 1
            if unit == "tpu":
                require(not any(image), f"{name}: unused TPU IRAM has active instructions")
                continue
            if unit.endswith("_dp"):
                core = int(unit[3])
                if upt == 0 and core in ACTIVE_HEAVY:
                    continue
                require(not any(image), f"{name}: unused DP IRAM has active instructions")
                continue
            engine = unit.removesuffix("_cp")
            if engine in ("uctl", "dsw"):
                active = upt == 0
                if not active:
                    require(image[0] == PARK_MEDM and not any(image[1:]), f"{name}: not parked")
                    continue
                used, _ = check_medm_targets(name, image)
                trace = native_trace(out / f"{engine}_inst.log")
                require(
                    all(0 <= pc < used and w == image[pc] for pc, w in trace),
                    f"{name}: executed image differs from assembled image",
                )
                if engine == "uctl":
                    ends = [i for i, (_, w) in enumerate(trace) if w == SIMEND]
                    require(
                        len(ends) == 1 and ends[0] + 1 < len(trace)
                        and all(w == PARK_MEDM for _, w in trace[ends[0] + 1 :]),
                        "UCTL must execute one SIMEND followed by quiet park",
                    )
                    ctl = len(trace) - 1, ends[0]
                    print(f"UCTL IRAM={used}/1024 SIMEND=C{ends[0]}")
                else:
                    packed = sum((w & 0xFFFFFFFF) << (32 * i) for i, w in enumerate(image[:14]))
                    want = sum((di + 1) << (6 * do) for do, di in ROUTES.items())
                    require(
                        packed == want
                        and all(w >> 32 == 0x10 + i for i, w in enumerate(image[:14]))
                        and image[14] == PARK_MEDM
                        and all(pc == 14 for pc, _ in trace[14:]),
                        "unexpected or changing DSW route",
                    )
                    print(f"DSW IRAM={used}/1024 static_routes={ROUTES}")
                continue

            core = int(engine[3:])
            if core < 4:
                if upt != 0 or core not in ACTIVE_HEAVY:
                    require(image[0] == PARK_HEAVY and not any(image[1:]), f"{name}: Heavy not parked")
                    continue
                dp_img = words(images / f"{engine}_dp_iram_init.hex")
                cp_used, dp_used = check_heavy_image(name, image, dp_img)
                trace = heavy_trace(out / f"{engine}_inst.log")
                require(
                    all(
                        0 <= cp_pc < cp_used
                        and cp_w == image[cp_pc]
                        and 0 <= dp_pc < dp_used
                        and dp_w == dp_img[dp_pc]
                        for cp_pc, cp_w, dp_pc, dp_w in trace
                    ),
                    f"{name}: executed Heavy CP/DP trace differs from assembled image",
                )
                traces[f"H{core}"] = trace
                cnt0_runs = sum(1 for _, w, _, _ in trace if (w >> 31) == 0 and ((w >> 26) & 31) == 13 and (w >> 10) & 1)
                ofg_execs = sum(1 for _, w, _, _ in trace if (w >> 31) == 1 and ((w >> 22) & 7) == 2)
                g3_emit_inc = sum(
                    1
                    for _, _, _, dw in trace
                    if (dw >> 75) == 1 and ((dw >> 33) & 7) == 3 and ((dw >> 69) & 7) != 0
                )
                print(
                    f"H{core} CP={cp_used}/1024 DP={dp_used}/1024 "
                    f"CNT0_starts={cnt0_runs} OFG_execs={ofg_execs}"
                    + (f" G3_R11ADD_emit={g3_emit_inc}" if core == 1 else "")
                )
                needs_cnt0 = core == 0 or any(
                    m > 5 or (m > 0 and generic_path(k, stride, m))
                    for (_, k, stride), m in zip(SHAPES, counts)
                )
                if needs_cnt0:
                    require(cnt0_runs > 0, f"H{core}: expected hardware CNT0 loop starts")
                if core == 1:
                    expected_merges = sum(
                        m for (_, k, stride), m in zip(SHAPES, counts) if (k, stride) == (5, 3) and m >= 8
                    )
                    require(ofg_execs == expected_merges, f"H1: expected {expected_merges} OFG dispatches, got {ofg_execs}")
                    require(g3_emit_inc == sum(counts), f"H1: expected {sum(counts)} G3 R11ADD window count increments, got {g3_emit_inc}")
            else:
                if upt != 0 or core not in ACTIVE_MEDM:
                    require(image[0] == PARK_MEDM and not any(image[1:]), f"{name}: Medm not parked")
                    continue
                used, targets = check_medm_targets(name, image)
                trace = native_trace(out / f"{engine}_inst.log")
                require(
                    all(0 <= pc < used and w == image[pc] for pc, w in trace),
                    f"{name}: executed Medm image differs from assembled image",
                )
                modes = [w & 0xFFFFFFFF for _, w in trace if w >> 32 == 15]
                exact(f"M{core} lane modes", modes, [0x200])
                cnt0_starts = sum(1 for _, w in trace if (w >> 32) == 2 and (w & 1))
                require(cnt0_starts >= len(SHAPES), f"M{core}: missing hardware frame loops or waits, got {cnt0_starts}")
                traces[f"M{core}"] = trace
                print(f"M{core} IRAM={used}/1024 direct_targets={targets} CNT0_starts={cnt0_starts}")

    require(count == 76 and ctl is not None, "incomplete IRAM or missing control trace")
    return traces, ctl


def fixture_words():
    first = [
        [-2147483648, -3, 11, -7, -8, -8, 2147483647, -9, 0, -1, -21, -32, 4, 7, -2, 13],
        [-4, -2, -9, 12, 12, -7, -2147483648, -1, -5, -2, -11, 6, -9, 5, 1, -3, 3, 2147483647],
        [-2147483648, 11, 0, 12, 2147483647],
        [4, -1],
        [4, 3, 2, 1],
        [-3, -2, -1, 0],
    ]
    x = [0] * 1024
    for g, (n, k, stride) in enumerate(SHAPES):
        for i in range(n):
            if g < len(first):
                v = first[g][i] if i < len(first[g]) else 0
            elif i % 19 == 0:
                v = -2147483648
            elif i % 23 == 7 or i == n - 1:
                v = 2147483647
            elif i % 11 in (5, 6):
                v = -88
            else:
                v = (97 * i + 31 * g) % 223 - 141
            x[PITCH * g + 1 + i] = v & 0xFFFFFFFF
    return x


def input_banks(raw, counts):
    mb0 = raw.copy()
    mb1 = [0] * len(raw)
    for g, ((n, k, stride), m) in enumerate(zip(SHAPES, counts)):
        if m and paired_layout(k, stride):
            start = PITCH * g + 1
            values = raw[start:start+n]
            evens, odds = values[::2], values[1::2]
            mb0[start:start+n] = [0] * n
            mb0[start:start+len(evens)] = evens
            mb1[start:start+len(odds)] = odds
    return mb0, mb1


def reference(source_dir, raw):
    u32 = ctypes.c_uint32
    ptr = ctypes.POINTER(ctypes.c_int32)
    x = (u32 * 1024)(*raw)
    results, groups = [], []
    with tempfile.TemporaryDirectory(prefix="codex_cw19_ref_") as tmp:
        so = Path(tmp) / "reference.so"
        subprocess.run(
            [
                "/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-DCASE_NO_MAIN", "-fPIC", "-shared",
                str(source_dir / (CASE_ID + ".c")), "-o", str(so),
            ],
            check=True,
        )
        api = ctypes.CDLL(str(so))
        fn = api.MaxPool
        fn.argtypes = [ptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ptr, ptr]
        fn.restype = None
        for g, (n, k, stride) in enumerate(SHAPES):
            b = PITCH * g
            y = (u32 * PITCH)(*([GUARD] * PITCH))
            length = ctypes.c_int32(-1)
            fn(
                ctypes.cast(ctypes.byref(x, 4 * (b + 1)), ptr),
                n, k, stride,
                ctypes.cast(ctypes.byref(y, 4), ptr),
                ctypes.byref(length),
            )
            m = length.value
            want = window_count(n, k, stride)
            require(m == want and y[0] == GUARD and all(v == GUARD for v in y[m + 1 :]), "C bounds or length")
            results.extend((b + 1 + j, y[1 + j]) for j in range(m))
            results.append((b + PITCH - 2, m))
            groups.append(m)
    return results, groups


def signed(word):
    return word - (1 << 32) if word & 0x80000000 else word


def expected_read_addresses(counts):
    per_frame = []
    for g, ((n, k, stride), m) in enumerate(zip(SHAPES, counts)):
        base = g * PITCH
        if m == 0:
            per_frame.append([])
        elif k == 1:
            per_frame.append([0x400 + base + 1 + w * stride for w in range(m)])
        elif paired_layout(k, stride):
            per_frame.append([PAIR_MRA + base + 1 + w for w in range(m)])
        elif generic_path(k, stride, m):
            per_frame.append([0x400 + base + 1 + w * stride + j for w in range(m) for j in range(k)])
        else:
            # Cross-window reuse: every element in valid complete windows [0 .. (m-1)*stride + k - 1] read ONCE!
            unique_len = (m - 1) * stride + k
            per_frame.append([0x400 + base + 1 + i for i in range(unique_len)])
    return per_frame


def expected_m4_stream(banks, counts, per_frame, reads):
    """Exact cycle-and-value oracle for M4.TX0 (DI8) across all frames."""
    stream = []
    rp = 0
    for g, ((n, k, stride), m, raw_addrs) in enumerate(zip(SHAPES, counts, per_frame)):
        nr = len(raw_addrs)
        rs = reads[rp : rp + nr]
        rp += nr
        if m == 0:
            continue
        vals = [signed(banks[0][a & 1023]) for _, a in rs]
        t0 = rs[0][0]  # DI0 first MRA = T_frame + 3
        if k == 1:
            for w in range(m):
                stream.append((t0 + 7 + w, vals[w] & 0xFFFFFFFF))
        elif generic_path(k, stride, m):
            period = generic_period(k)
            for w in range(m):
                maximum = vals[w*k]
                for j in range(1, k):
                    maximum = max(maximum, vals[w*k + j])
                    stream.append((t0 + w*period + 8 + 3*j, maximum & 0xFFFFFFFF))
        elif k == 2 and stride == 1:
            for w in range(m):
                stream.append((t0 + 9 + w, max(vals[w], vals[w + 1]) & 0xFFFFFFFF))
        elif paired_layout(k, stride):
            for w, (_, addr) in enumerate(rs):
                offset = addr & 1023
                maximum = max(vals[w], signed(banks[1][offset]))
                stream.append((t0 + 8 + w, maximum & 0xFFFFFFFF))
        elif k == 3 and stride == 2:
            # Emits Q_w at t0+9+2w (w=0..m-1) and y_w at t0+12+2w (w=0..m-1)
            events = []
            for w in range(m):
                qw = max(vals[2 * w], vals[2 * w + 1])
                yw = max(qw, vals[2 * w + 2])
                events.append((t0 + 9 + 2 * w, qw & 0xFFFFFFFF))
                events.append((t0 + 12 + 2 * w, yw & 0xFFFFFFFF))
            events.sort(key=lambda pair: pair[0])
            stream.extend(events)
        elif k == 5 and stride == 3:
            # Emits P_w at t0+9+3w (w=0..m) and Q_w at t0+11+3w (w=0..m-1)
            events = []
            for w in range(m + 1):
                pw = max(vals[3 * w], vals[3 * w + 1])
                events.append((t0 + 9 + 3 * w, pw & 0xFFFFFFFF))
                if w < m:
                    qw = max(pw, vals[3 * w + 2])
                    events.append((t0 + 11 + 3 * w, qw & 0xFFFFFFFF))
            events.sort(key=lambda pair: pair[0])
            stream.extend(events)
    return stream


def run_binding(console):
    text = console.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*" + CASE_ID + r"\s*$", text, re.M), f"{console}: not a run of {CASE_ID}")
    require(
        re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", text, re.M)
        and ">> Simulation Start" in text
        and ">> Simulation End" in text,
        "missing model or simulation completion",
    )
    execution = text.split("======== [4/5] run_sim ========", 1)[-1].split("======== [5/5]", 1)[0]
    require(
        not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time|not found", execution, re.I),
        "simulation diagnostic",
    )


def verify(work, source_dir):
    images, out = work / "run/in", work / "run/out"
    for g, (n, k, stride) in enumerate(SHAPES):
        m = window_count(n, k, stride)
        require(n <= PITCH - 2 and m <= PITCH - 4, f"group {g} exceeds input/output page: {n=}, {m=}")
    raw = fixture_words()
    refs, counts = reference(source_dir, raw)
    banks = input_banks(raw, counts)
    exact("MB0 linear or even-striped input", words(images / "udm_mb0_init.hex"), banks[0])
    exact("MB1 odd-striped input", words(images / "udm_mb1_init.hex"), banks[1])
    exact("MB2 output prefill", words(images / "udm_mb2_init.hex"), [0] * 1024)
    traces, (last, end) = checked_programs(images, out, counts)

    ports = {di: handshakes(out / f"dsw_di{di}.log", last) for di in set(ROUTES.values())}
    for do in (26, 27, 28):
        exact(f"DI{ROUTES[do]} to UDM DO{do}", handshakes(out / f"dsw_do{do}.log", last), ports[ROUTES[do]])

    reads, wa, wd = ports[0], ports[1], ports[2]
    exact("all business write addresses", [a for _, a in wa], [0x1000 + off for off, _ in refs])
    exact("paired write cycles", [t for t, _ in wd], [t for t, _ in wa])
    exact("all business write words", [v for _, v in wd], [v for _, v in refs])

    per_frame = expected_read_addresses(counts)
    business_addrs = [a for frame in per_frame for a in frame]
    exact("all business MRA", [a for _, a in reads], business_addrs)
    exact("MRD0 linear or even input", ports[20], [(t + 2, banks[0][a & 1023]) for t, a in reads])
    pair_reads = [(t, a) for t, a in reads if a & PAIR_MRA == PAIR_MRA]
    exact("MRD1 odd input", ports[21], [(t + 2, banks[1][a & 1023]) for t, a in pair_reads])

    last_commit = wa[-1][0] + 1
    park_cycles = []
    for name, trace in traces.items():
        park_word = PARK_HEAVY_HOLD if name.startswith("H") else PARK_MEDM
        require(len(trace) > last and trace[-1][1] == park_word, f"{name}: incomplete final park")
        park_cycles.append(1 + max((t for t, row in enumerate(trace) if row != trace[-1]), default=-1))
    last_park = max(park_cycles)
    quiet = end - max(last_commit, last_park)
    require(16 <= quiet <= 32, f"SIMEND C{end}: final commit C{last_commit}, final core park C{last_park}, quiet {quiet} cycles")

    # Verify M4 -> H1 intermediate / result stream bit-by-bit and cycle-by-cycle
    exact("M4->H1 stream (DI8)", ports[8], expected_m4_stream(banks, counts, per_frame, reads))

    # Per-frame timing report
    rp = wp = 0
    representative = None
    for g, ((n, k, stride), m, raw_addrs) in enumerate(zip(SHAPES, counts, per_frame)):
        nr = len(raw_addrs)
        rs, ws = reads[rp : rp + nr], wa[wp : wp + m + 1]
        rp += nr
        wp += m + 1
        if not m:
            print(f"group={g} n={n} k={k} stride={stride} input_reads=0 maxima=0 count_commit={ws[0][0]+1}")
            continue
        paired = paired_layout(k, stride)
        generic = generic_path(k, stride, m)
        if generic:
            read_offsets = [w * generic_period(k) + 3*j for w in range(m) for j in range(k)]
        else:
            read_offsets = range(nr)
        exact(f"group {g} read timing", [t for t, _ in rs], [rs[0][0] + t for t in read_offsets])
        require(ws[-1][0] == ws[-2][0] + 1, f"group {g}: out_n not immediately after last max")
        gaps = [b[0] - a[0] for a, b in zip(ws[:m], ws[1:m])]
        if paired:
            require(ws[0][0] - rs[0][0] == 14, f"group {g}: paired write fill")
        want_ii = generic_period(k) if generic else (1 if k <= 2 else stride)
        exact(f"group {g} steady output II", gaps, [want_ii] * (m - 1))
        e2e = ws[-1][0] + 1 - rs[0][0]
        print(
            f"group={g} n={n} k={k} stride={stride} input_reads={nr * (2 if paired else 1)} read_requests={nr} maxima={m} "
            f"first={rs[0][0]} first_max_pair={ws[0][0]} last_max_pair={ws[-2][0]} "
            f"count_commit={ws[-1][0]+1} e2e={e2e} read_II={3 if generic else 1} result_gaps={sorted(set(gaps))} "
            f"intervals={len(gaps)} planned_II={want_ii}"
        )
        if g == 0:
            representative = e2e, gaps[0] if gaps else None

    if reads:
        first_read = reads[0][0]
        print(f"whole first_MRA={first_read} last_commit={last_commit} e2e={last_commit-first_read} total_reads={len(reads) + len(pair_reads)} total_requests={len(reads)}")
    print(
        f"write_bitmatch={len(refs)}/{len(refs)} extra_beats=0 missing_beats=0 stalled_business_beats=0 "
        f"SIMEND=1 last_commit=C{last_commit} last_park=C{last_park} quiet_cycles={quiet}"
    )
    return len(refs), representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="optional archive directory")
    parser.add_argument("--run-dir", type=Path, help="archive containing run/in and run/out")
    args = parser.parse_args()
    if args.directory and args.run_dir:
        parser.error("choose one run directory")
    source = Path(__file__).resolve().parent
    selected = args.run_dir or args.directory
    if selected:
        work = selected.resolve()
        if (work / (CASE_ID + ".c")).is_file():
            source = work
        console = work / "run/out/run_sim.log"
    else:
        work = next(p for p in source.parents if (p / "run_all.py").is_file())
        console = Path(os.environ.get("PUT_CASE_LOG", work / "run/out/run_sim.log"))
    run_binding(console)
    count, representative = verify(work, source)
    n, k, stride = SHAPES[0]
    print(f"=== PERFORMANCE ({n} inputs, k={k}, stride={stride} / UPT0) ===")
    print("dtype           : int32")
    print("core            : Mixed/UPT0")
    print(f"alu count       : {ALUS} (H0 dual-AGU; M4 block max; H1 gate/OFG merge/count)")
    print(f"input num       : {n}")
    if representative is not None:
        delay, ii = representative
        if ii is not None:
            print(f"net throughput  : {ii} cyc/result (representative)")
            print(f"per-alu ii      : {ii * ALUS:.4g} alu*cyc/result")
        print(f"e2e delay       : {delay} cyc (first MRA to final out_n commit)")
        print(f"e2e throughput  : {delay / n:.4g} cyc/input")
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
