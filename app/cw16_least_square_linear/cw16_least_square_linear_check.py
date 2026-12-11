#!/usr/bin/env python3
"""cw16_least_square_linear: formal traffic, independent numerical reference, timing (2 Heavy / 2 ALU)."""
import argparse
import ctypes
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

CASE_ID = "cw16_least_square_linear"
GUARD = 0x5AA55AA5
MEDM_PARK = 0x8A00FFFFFFFFFFFF
HEVY_PARK = 0x81C00000
SIMEND = 0x1EF00000000
PITCH = 128
SHAPES = (8, 8, 4, 0, 1, 64, 33)
PARITY_MIN_SAMPLES = 8
ACTIVE_HEAVY = (0, 1)
ROUTES = {26: 0, 0: 20, 1: 21, 2: 1, 27: 2, 28: 3}
ALUS = 2
H0_ALUCFG = 0x00080000
H1_ALUCFG = 0x00080000


@dataclass
class FrameReference:
    coefficients: tuple[int, int]
    ordered: tuple[int, int]
    products: list[tuple[int, int]]
    guarded: bool


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        for index, (got, want) in enumerate(zip(actual, expected)):
            if got != want:
                raise ValueError(
                    f"{label}[{index}]: got {got!r}, expected {want!r}; "
                    f"counts {len(actual)}/{len(expected)}"
                )
        raise ValueError(f"{label}: got {len(actual)} entries, expected {len(expected)}")
    raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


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
        cycle, cp_pc, cp_inst, dp_pc, dp_inst = line.split()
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


def check_heavy_cp_targets(name, image):
    used = max((i + 1 for i, word in enumerate(image) if word), default=0)
    require(0 < used <= 1024, f"{name}: invalid CP extent {used}")
    targets = set()
    for word in image[:used]:
        if not (word >> 31):
            continue
        val = (word >> 12) & 0x3FF
        m01 = (word >> 25) & 7
        m00 = (word >> 22) & 7
        if m00 == 0 or m01 == 0:
            targets.add(val)
    require(all(0 <= addr < used for addr in targets), f"{name}: CP branch outside image")
    return used, sorted(targets)


def check_heavy_cnt0_loops(core, trace, expected_loops):
    """Check Heavy CP counter backedges and carry exits, including one-word waits."""
    label = f"H{core}"
    end_val = None
    start_cyc = None
    loops = []
    for i, (cp_pc, cp_w, dp_pc, _) in enumerate(trace):
        if (cp_w >> 31) == 0:
            reg = (cp_w >> 26) & 31
            val = (cp_w >> 10) & 0xFFFF
            if reg == 12:  # RADR_CNT0_ENDXX
                end_val = val
            elif reg == 13 and (val & 1):  # RADR_CNT0_MISCX run=1
                start_cyc = i
        else:
            m10 = (cp_w >> 28) & 3
            m01 = (cp_w >> 25) & 7
            m00 = (cp_w >> 22) & 7
            target = (cp_w >> 12) & 0x3FF
            if m10 == 2 and m01 == 5 and (m00 == 6 or (m00 == 0 and target < cp_pc)):
                if m00 == 6:  # M00_PLS0: repeat current instruction until carry
                    target = cp_pc
                period = cp_pc - target + 1
                require(end_val is not None and start_cyc is not None, f"{label}: CNT0 not armed at C{i}")
                span = end_val + 3
                carry = start_cyc + span
                idle_wait = core == 0 and period == 1
                if period == 1:
                    wait_dp = 0 if idle_wait else trace[start_cyc][2]
                    require(dp_pc == wait_dp, f"{label}: unexpected DP during counted self-loop at C{i}")
                next_pc = trace[i + 1][0] if i + 1 < len(trace) else -1
                if next_pc == cp_pc + 1:
                    require(i == carry, f"{label}: loop exit C{i}, expected carry C{carry}")
                    require(span % period == 0, f"{label}: CNT0 span {span} is not a multiple of {period}")
                    if not idle_wait:
                        loops.append((period, span // period))
                    start_cyc = None
                    end_val = None
                else:
                    require(next_pc == target and i < carry, f"{label}: bad backedge at C{i}")
    require(start_cyc is None, f"{label}: unfinished CNT0 loop")
    exact(f"{label} CNT0 (period, trips)", loops, expected_loops)
    return loops


def check_heavy_alucfg(label, trace, expected_cfg):
    cfgs = []
    for cyc, (_, _, _, dp_w) in enumerate(trace):
        if (dp_w >> 75) == 0:
            addr = (dp_w >> 32) & 0xFFFFFFFF
            if addr & 0x00010000:  # DP_SFR1_ALUCFG
                cfgs.append((cyc, dp_w & 0xFFFFFFFF))
    exact(f"{label} ALUCFG writes (0 mode switches)", [v for _, v in cfgs], [expected_cfg])


def checked_programs(images, out, shapes):
    htraces = {}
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
                require(not any(image), f"{name}: unused TPU IRAM not blank")
                continue
            if unit.endswith("_dp"):
                core = int(unit[3])
                if upt == 0 and core in ACTIVE_HEAVY:
                    dp_used = max((i + 1 for i, w in enumerate(image) if w), default=0)
                    require(0 < dp_used <= 1024, f"{name}: invalid DP extent {dp_used}")
                    htraces[(core, "dp_img")] = (dp_used, image)
                else:
                    require(not any(image), f"{name}: unused DP IRAM has active instructions")
                continue
            engine = unit.removesuffix("_cp")
            is_active_heavy = upt == 0 and engine in {f"upu{c}" for c in ACTIVE_HEAVY}
            is_active_ctl = upt == 0 and engine in ("dsw", "uctl")
            if not (is_active_heavy or is_active_ctl):
                parked = HEVY_PARK if engine in ("upu0", "upu1", "upu2", "upu3") else MEDM_PARK
                require(image[0] == parked and not any(image[1:]), f"{name}: not parked")
                continue
            if is_active_ctl:
                used, _ = check_medm_targets(name, image)
                trace = medm_trace(out / f"{engine}_inst.log")
                require(
                    all(0 <= pc < used and word == image[pc] for pc, word in trace),
                    f"{name}: executed image differs from assembled image",
                )
                if unit == "uctl":
                    ends = [i for i, (_, w) in enumerate(trace) if w == SIMEND]
                    require(
                        len(ends) == 1 and all(w == MEDM_PARK for _, w in trace[ends[0] + 1 :]),
                        "UCTL must execute one SIMEND followed by quiet park",
                    )
                    ctl = len(trace) - 1, ends[0]
                    print(f"UCTL IRAM={used}/1024 SIMEND=C{ends[0]}")
                else:
                    packed = sum((word & 0xFFFFFFFF) << (32 * i) for i, word in enumerate(image[:14]))
                    want = sum((di + 1) << (6 * do) for do, di in ROUTES.items())
                    require(
                        packed == want
                        and all(w >> 32 == 0x10 + i for i, w in enumerate(image[:14]))
                        and image[14] == MEDM_PARK
                        and all(pc == 14 for pc, _ in trace[14:]),
                        "unexpected or changing DSW route",
                    )
                    print(f"DSW IRAM={used}/1024 static_routes={ROUTES}")
            else:
                core = int(engine[3])
                cp_used, targets = check_heavy_cp_targets(name, image)
                htraces[(core, "cp_img")] = (cp_used, targets, image)
                htraces[core] = heavy_trace(out / f"{engine}_inst.log")

    for core in ACTIVE_HEAVY:
        cp_used, targets, cp_img = htraces[(core, "cp_img")]
        dp_used, dp_img = htraces[(core, "dp_img")]
        tr = htraces[core]
        require(
            all(
                0 <= cp_pc < cp_used
                and cp_w == cp_img[cp_pc]
                and 0 <= dp_pc < dp_used
                and dp_w == dp_img[dp_pc]
                for cp_pc, cp_w, dp_pc, dp_w in tr
            ),
            f"H{core}: executed CP/DP trace differs from assembled image",
        )
        check_heavy_alucfg(f"H{core}", tr, H0_ALUCFG if core == 0 else H1_ALUCFG)
        exp_loops = []
        g_idx = 0
        while g_idx < len(shapes):
            n = shapes[g_idx]
            if (g_idx + 1 < len(shapes) and n >= PARITY_MIN_SAMPLES
                    and shapes[g_idx + 1] >= PARITY_MIN_SAMPLES and n >= shapes[g_idx + 1]):
                m = shapes[g_idx + 1]
                tail = n - m
                if core == 0:
                    if 8 * m - 24 >= 16:
                        exp_loops.append((8, m - 3))
                    if tail >= 5:
                        exp_loops.append((7, tail - 3))
                else:
                    exp_loops.append((1, 8 * m - 18))
                    if tail >= 2:
                        exp_loops.append((7, tail - 1))
                g_idx += 2
            else:
                if core == 0 and n >= 5:
                    exp_loops.append((7, n - 3))
                elif core == 1 and n >= 2:
                    exp_loops.append((7, n - 1))
                g_idx += 1
        loops = check_heavy_cnt0_loops(core, tr, exp_loops)
        print(f"H{core} CP={cp_used}/1024 DP={dp_used}/1024 targets={targets} CNT0_period_trips={loops}")

    require(count == 76 and ctl is not None, "incomplete IRAM or missing control trace")
    return {c: htraces[c] for c in ACTIVE_HEAVY}, ctl


def fpword(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def fpvalue(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def fixture_banks():
    x0 = [-3.25, -2, -1.25, 0, 0.5, 1.75, 3, 4.25]
    y0 = [6.125, 4.25, 3.125, 1.25, 0.5, -1.375, -3.25, -5.125]
    x1 = [-2.1, -1.6, -0.35, 0.2, 1.4, 1.9, 3.2, 4.1]
    y1 = [1.7, 1.0, -0.2, -0.8, -2.6, -2.1, -4.4, -5.05]
    x, y = [0] * 1024, [0] * 1024
    for g, n in enumerate(SHAPES):
        for i in range(n):
            if g == 0:
                a, b = x0[i], y0[i]
            elif g == 1:
                a, b = x1[i], y1[i]
            elif g == 2:
                a, b = 1, (-2, 3, 1, 6)[i]
            elif g == 4:
                a, b = -2.125, 4.5
            else:
                a, b = ((37 * i + 11 * g) % 83 - 41) / 13.0, ((29 * i + 7 * g) % 101 - 50) / 19.0
            x[PITCH * g + 1 + i], y[PITCH * g + 1 + i] = fpword(a), fpword(b)
    return x, y


def reference(source_dir, banks, shapes):
    """Evaluate the original C and the independent model for the chosen reduction."""
    u32 = ctypes.c_uint32
    ptr = ctypes.POINTER(ctypes.c_float)
    x, y = [(u32 * 1024)(*v) for v in banks]
    refs = []
    with tempfile.TemporaryDirectory(prefix="cw16_ref_") as tmp:
        so = Path(tmp) / "reference.so"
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
                str(source_dir / (CASE_ID + ".c")),
                str(source_dir / (CASE_ID + "_cmodel.c")),
                "-o",
                str(so),
            ],
            check=True,
        )
        api = ctypes.CDLL(str(so))
        standard = api.least_square_linear
        standard.argtypes = [ptr, ptr, ctypes.c_int, ptr, ptr]
        standard.restype = None
        model = api.cw16_least_square_linear_model
        model.argtypes = standard.argtypes + [ptr, ctypes.c_int]
        model.restype = ctypes.c_int
        for g, n in enumerate(shapes):
            b = g * PITCH + 1
            args = [ctypes.cast(ctypes.byref(image, b * 4), ptr) for image in (x, y)] + [n]
            out = (u32 * 2)(GUARD, GUARD)
            cmp = (u32 * 2)(GUARD, GUARD)
            target = lambda arr: [ctypes.cast(ctypes.byref(arr, 4 * j), ptr) for j in (0, 1)]
            steps = (u32 * max(1, 6 * n))()
            standard(*args, *target(out))
            guarded = model(*args, *target(cmp), ctypes.cast(steps, ptr), 0)
            exact(f"ordered cmodel vs original C group {g}", tuple(cmp), tuple(out))
            products = [tuple(steps[6 * i : 6 * i + 2]) for i in range(n)]
            refs.append(FrameReference(tuple(cmp), tuple(out), products, bool(guarded)))
    return refs


def exact_fit(xs, ys):
    """Fit the stored input words using rational arithmetic for diagnostics."""
    n = len(xs)
    if not n:
        return 0, 0
    x, y = [tuple(Fraction(fpvalue(word)) for word in seq) for seq in (xs, ys)]
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    centered_x = [xi - mean_x for xi in x]
    variance = sum(dx * dx for dx in centered_x)
    if not variance:
        return 0, 0
    a = sum(dx * (yi - mean_y) for dx, yi in zip(centered_x, y)) / variance
    return a, mean_y - a * mean_x


def report_numerical_differences(banks, shapes, refs):
    print("coefficient absolute differences (diagnostic, a/b)")
    for g, (n, ref) in enumerate(zip(shapes, refs)):
        start = PITCH * g + 1
        xs, ys = (bank[start : start + n] for bank in banks)
        got = tuple(map(fpvalue, ref.coefficients))
        ordered = tuple(map(fpvalue, ref.ordered))
        if not all(isfinite(fpvalue(word)) for seq in (xs, ys) for word in seq):
            print(f"group={g} n={n} nonfinite input")
            continue
        precise = exact_fit(xs, ys)
        vs_c = "/".join(f"{abs(a - b):.6g}" for a, b in zip(got, ordered))
        vs_exact = "/".join(f"{float(abs(Fraction(a) - b)):.6g}" if isfinite(a) else "nonfinite"
                            for a, b in zip(got, precise))
        c_vs_exact = "/".join(f"{float(abs(Fraction(a) - b)):.6g}" if isfinite(a) else "nonfinite"
                              for a, b in zip(ordered, precise))
        print(f"group={g} n={n} model_vs_c={vs_c} model_vs_exact={vs_exact} c_vs_exact={c_vs_exact}")


def addresses(shapes):
    frames = []
    g = 0
    while g < len(shapes):
        n = shapes[g]
        if (g + 1 < len(shapes) and n >= PARITY_MIN_SAMPLES
                and shapes[g + 1] >= PARITY_MIN_SAMPLES and n >= shapes[g + 1]):
            m = shapes[g + 1]
            ba, bb = PITCH * g, PITCH * (g + 1)
            inter = []
            for i in range(m):
                inter.append(0x0C000C00 + ba + 1 + i)
                inter.append(0x0C000C00 + bb + 1 + i)
            for i in range(m, n):
                inter.append(0x0C000C00 + ba + 1 + i)
            frames.append(inter)
            g += 2
        else:
            b = PITCH * g
            frames.append([0x0C000C00 + b + 1 + i for i in range(n)])
            g += 1
    return frames


def verify_pipeline(traces, ports, banks, refs, shapes, reads, wa):
    # Verify H0 -> H1 DI1 intermediate stream (4 words per sample: x, y, x*y, x*x) at exact cycles
    expected_di1 = []
    representative = None
    rp = 0
    expected_fdiv_count = 0
    g = 0
    while g < len(shapes):
        n = shapes[g]
        if (g + 1 < len(shapes) and n >= PARITY_MIN_SAMPLES
                and shapes[g + 1] >= PARITY_MIN_SAMPLES and n >= shapes[g + 1]):
            m = shapes[g + 1]
            tail = n - m
            rs_pair = reads[rp : rp + 2 * m]
            rp += 2 * m
            rs_tail = reads[rp : rp + tail]
            rp += tail
            gaps_pair = [b[0] - a[0] for a, b in zip(rs_pair, rs_pair[1:])]
            exact(f"pair ({g},{g+1}) sample read intervals", gaps_pair, [4] * (2 * m - 1))
            ev = []
            for idx, (t, addr) in enumerate(rs_pair):
                fg = g if idx % 2 == 0 else g + 1
                fi = idx // 2
                xx, xy = refs[fg].products[fi]
                ev.append((t + 7, banks[0][addr & 1023]))
                ev.append((t + 8, banks[1][addr & 1023]))
                ev.append((t + 17, xy))
                ev.append((t + 18, xx))
            ev.sort(key=lambda item: item[0])
            expected_di1.extend(ev)
            if tail > 0:
                gaps_tail = [b[0] - a[0] for a, b in zip(rs_tail, rs_tail[1:])]
                exact(f"group {g} tail sample read intervals", gaps_tail, [7] * (tail - 1))
                ev_t = []
                for idx, (t, addr) in enumerate(rs_tail):
                    xx, xy = refs[g].products[m + idx]
                    ev_t.append((t + 7, banks[0][addr & 1023]))
                    ev_t.append((t + 8, banks[1][addr & 1023]))
                    ev_t.append((t + 16, xy))
                    ev_t.append((t + 17, xx))
                ev_t.sort(key=lambda item: item[0])
                expected_di1.extend(ev_t)
            for fg in (g, g + 1):
                a_w, b_w = wa[2 * fg : 2 * fg + 2]
                require(b_w[0] == a_w[0] + 1, f"group {fg}: a,b write pairing/order")
                fn_len = shapes[fg]
                if not refs[fg].guarded:
                    expected_fdiv_count += 1 if (fn_len & (fn_len - 1)) == 0 else 2
                first_t = rs_pair[0][0] if fg == g else rs_pair[1][0]
                elapsed = b_w[0] + 1 - first_t
                print(
                    f"group={fg} n={fn_len} first={first_t} a_pair={a_w[0]} "
                    f"b_commit={b_w[0]+1} e2e={elapsed} paired_ii=4 zero_den={int(refs[fg].guarded)}"
                )
                if representative is None:
                    representative = elapsed, 4
            g += 2
        else:
            ref = refs[g]
            rs = reads[rp : rp + n]
            rp += n
            a_write, b_write = wa[2 * g : 2 * g + 2]
            require(b_write[0] == a_write[0] + 1, f"group {g}: a,b write pairing/order")
            ev = []
            for (t, addr), (xx, xy) in zip(rs, ref.products):
                ev.append((t + 7, banks[0][addr & 1023]))
                ev.append((t + 8, banks[1][addr & 1023]))
                ev.append((t + 16, xy))
                ev.append((t + 17, xx))
            ev.sort(key=lambda item: item[0])
            expected_di1.extend(ev)
            if not n:
                print(f"group={g} n=0 reads=0 coefficients=+0,+0 a_pair={a_write[0]} b_commit={b_write[0]+1}")
            else:
                gaps = [b[0] - a[0] for a, b in zip(rs, rs[1:])]
                exact(f"group {g} sample read intervals", gaps, [7] * (n - 1))
                if not ref.guarded:
                    expected_fdiv_count += 1 if (n & (n - 1)) == 0 else 2
                elapsed = b_write[0] + 1 - rs[0][0]
                print(
                    f"group={g} n={n} first={rs[0][0]} last_read={rs[-1][0]} "
                    f"a_pair={a_write[0]} b_commit={b_write[0]+1} e2e={elapsed} "
                    f"sample_gaps={sorted(set(gaps))} intervals={len(gaps)} coeff_gap=1 zero_den={int(ref.guarded)}"
                )
            g += 1

    exact("DI1 full H0->H1 stream (x, y, x*y, x*x) values and cycles", ports[1], expected_di1)

    h1_tr = traces[1]
    fdiv_launches = []
    for cyc in range(1, len(h1_tr)):
        prev_dp = h1_tr[cyc - 1][3]
        cur_dp = h1_tr[cyc][3]
        if (cur_dp >> 75) == 1 and ((cur_dp >> 42) & 7) == 4:
            if (prev_dp >> 75) == 1 and ((prev_dp >> 42) & 7) != 4:
                fdiv_launches.append(cyc)
    exact("FDIV.S launch count on H1", len(fdiv_launches), expected_fdiv_count)

    print(
        f"sample_products={2*rp} DI1_words={len(expected_di1)} FDIV_issues={len(fdiv_launches)}"
    )
    return representative


def run_binding(console):
    text = console.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*" + CASE_ID + r"\s*$", text, re.M), f"{console}: not a run of {CASE_ID}")
    require(
        re.search(r"^\+ (?:.*/)?upc_noVCD\.vrl\s*$", text, re.M)
        and ">> Simulation Start" in text
        and ">> Simulation End" in text,
        "missing model or simulation completion",
    )
    execution = text.split("======== [4/5] run_sim ========", 1)[-1].split("======== [5/5]", 1)[0]
    require(
        not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time|not found", execution, re.I),
        "simulation diagnostic",
    )


def verify(work, source_dir, shapes=SHAPES, banks=None):
    images, out = work / "run/in", work / "run/out"
    traces, (last, end) = checked_programs(images, out, shapes)
    if banks is None:
        banks = fixture_banks()
    for bank, expected in enumerate(banks):
        exact(f"MB{bank} original input", words(images / f"udm_mb{bank}_init.hex"), expected)
    exact("output prefill", words(images / "udm_mb2_init.hex"), [0] * 1024)
    refs = reference(source_dir, banks, shapes)
    ports = {di: handshakes(out / f"dsw_di{di}.log", last) for di in set(ROUTES.values())}
    for do in (26, 27, 28):
        exact(f"DI{ROUTES[do]} to UDM DO{do}", handshakes(out / f"dsw_do{do}.log", last), ports[ROUTES[do]])
    req, wa, wd = ports[0], ports[2], ports[3]
    write_addresses = [0x1000 + PITCH * g + j for g in range(len(shapes)) for j in (1, 2)]
    exact("all business write addresses", [a for _, a in wa], write_addresses)
    exact("paired write cycles", [t for t, _ in wd], [t for t, _ in wa])
    expected_words = [word for ref in refs for word in ref.coefficients]
    exact("all business write words (selected FP32 model)", [v for _, v in wd], expected_words)
    per_frame = addresses(shapes)
    business = [a for frame in per_frame for a in frame]
    exact("all input MRA", [a for _, a in req], business)
    last_commit = wa[-1][0] + 1
    last_park = 0
    for core, tr in traces.items():
        park_pc, park_inst, park_dp, _ = tr[-1]
        require(park_inst == (0x81800000 | park_pc << 12) and park_dp == 0, f"H{core}: final CP is not parked")
        park_cyc = next(t for t in range(len(tr) - 1, -1, -1) if tr[t][0] != park_pc) + 1
        last_park = max(last_park, park_cyc)
    require(
        16 <= end - max(last_commit, last_park) <= 32,
        f"SIMEND C{end} must follow last commit C{last_commit} and core park C{last_park} by 16-32 cycles",
    )
    exact("MRD0 raw x", ports[20], [(t + 2, banks[0][a & 1023]) for t, a in req])
    exact("MRD1 raw y", ports[21], [(t + 2, banks[1][a & 1023]) for t, a in req])
    result = verify_pipeline(traces, ports, banks, refs, shapes, req, wa)
    report_numerical_differences(banks, shapes, refs)
    if req:
        print(f"whole first_MRA={req[0][0]} last_commit={last_commit} e2e={last_commit - req[0][0]}")
    print(
        f"write_bitmatch={len(expected_words)}/{len(expected_words)} "
        "extra_beats=0 missing_beats=0 stalled_business_beats=0 SIMEND=1"
    )
    return len(expected_words), result


def beat(root,port):
    path=root/"run/out"/f"dsw_{port}.log"
    with path.open() as f:
        header=next(f).strip()
        assert header=="# cyc vld data rdy",path
        rows=[]
        for line in f:
            c,v,d,r=line.split()
            if v=="1":
                assert r=="1",(port,c,"backpressure")
                rows.append((int(c),int(d,16)))
    return rows

def three_frame_coefficients(root,source):
    ims=[(root/"run/in"/f"udm_mb{b}_init.hex").read_text().split() for b in (0,1)]
    f32=lambda w:struct.unpack(">f",bytes.fromhex(w))[0]
    i32=lambda f:struct.unpack(">I",struct.pack(">f",f))[0]
    result=[]
    with tempfile.TemporaryDirectory(prefix="cw16-e2e-ref-") as tmp:
        so=Path(tmp)/"ref.so"
        subprocess.run(["gcc","-O2","-shared","-fPIC","-ffp-contract=off","-fno-fast-math",
            "-DCASE_NO_MAIN",str(source/"cw16_least_square_linear.c"),"-o",str(so)],check=True)
        model=ctypes.CDLL(str(so)).least_square_linear
        floatp=ctypes.POINTER(ctypes.c_float)
        model.argtypes=[floatp,floatp,ctypes.c_int,floatp,floatp]
        model.restype=None
        for g in range(3):
            pos=g*128+1
            x,y=[(ctypes.c_float*16)(*[f32(w) for w in image[pos:pos+16]]) for image in ims]
            a,b=ctypes.c_float(),ctypes.c_float()
            model(x,y,16,ctypes.byref(a),ctypes.byref(b))
            result.extend((i32(a.value),i32(b.value)))
    return result

def check_three_frame(root, source, require_readback):
    values = three_frame_coefficients(root, source)
    inputs=[(c,v&1023) for c,v in beat(root,"do26") if v&0x3c00==0x2c00]
    offsets=[n%3*128+n//3+1 for n in range(48)]
    assert [v for _,v in inputs]==offsets,(len(inputs),inputs[:3],inputs[-3:])
    first=inputs[0][0]
    assert [c for c,_ in inputs]==list(range(first,first+48*3,3)),inputs
    wa=beat(root,"do27")
    wd=beat(root,"do28")
    wanted=[0x1000+g*128+i for g in range(3) for i in (1,2)]
    assert [v for _,v in wa]==wanted,wa
    assert [c for c,_ in wa]==[c for c,_ in wd],(wa,wd)
    assert [v for _,v in wd]==values,(wd,[f"{v:08x}" for v in values])
    readback=beat(root,"di22")
    if readback or require_readback:
        assert [v for _,v in readback]==values, (readback,values)
    last=wa[-1][0]+1
    print(f"three-frame read C{first}..C{inputs[-1][0]}, II=3; first b commit C{wa[1][0]+1}; last b commit C{last}")
    ctrl = (root/"run/out/uctl_inst.log").read_text().splitlines()[1:]
    stops = [int(row[0]) for line in ctrl if (row:=line.split()) and int(row[-1],16)==SIMEND]
    assert len(stops)==1,stops
    simend=stops[0]
    rows = [(int(c),int(pc),int(op,16)) for c,pc,op in
            (line.split() for line in (root/"run/out/upu4_inst.log").read_text().splitlines()[1:] if line)]
    previous = next(t for t, _, inst in reversed(rows[:simend]) if inst != MEDM_PARK)
    park = previous+1
    assert 16 <= simend-park <= 32, (park, simend)
    print(f"first frame E2E {wa[1][0]+1-first}; batch E2E {last-first}; C coefficients 6/6, WA/WD coincident")
    if readback:
        print("SRAM readback : 6/6")
    print(f"M4 park        : C{park}, SIMEND C{simend}")
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print("core           : Medm/UPT0")
    print("alu count      : 2 (1 Medm)")
    print("input num      : 48")
    print("net throughput : 3 cyc/input")
    print("per-alu ii     : 6 alu*cyc/input")
    print(f"e2e delay      : {wa[1][0]+1-first} cyc (first-frame MRA to b commit)")
    print(f"e2e throughput : {(wa[1][0]+1-first)/16:.6g} cyc/input")
    print("bit_match      : 6")
    print("bit_mismatch   : 0")
    print("RESULT          : PASS")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="optional archive directory")
    parser.add_argument("--run-dir", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--require-readback", action="store_true", help="require the Medm SRAM replay")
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
    image = work / "run/in/upu4_cp_iram_init.hex"
    with image.open() as f:
        m4_started = int(f.readline(),16) != MEDM_PARK
    if m4_started:
        check_three_frame(work, source, args.require_readback)
        return
    run_binding(console)
    count, (delay, ii) = verify(work, source)
    print("=== PERFORMANCE (8 sample pairs / UPT0) ===")
    print("dtype          : fp32")
    print("core           : Heavy/UPT0")
    print(f"alu count       : {ALUS} (H0 dual-cursor/products; H1 4+4 ordered 0-ULP reduction/solve/writeback)")
    print("input num       : 8")
    print(f"net throughput  : {ii} cyc/input (representative)")
    print(f"per-alu ii      : {ii * ALUS:.4g} alu*cyc/input")
    print(f"e2e delay       : {delay} cyc (first MRA to final b commit)")
    print(f"e2e throughput  : {delay / 8:.4g} cyc/input")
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
