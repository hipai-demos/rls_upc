#!/usr/bin/env python3
"""Verify ordered FP32 Kalman updates, zero-den FDIV bypass, and MB2/MB3 dual-bank writes (2 Heavy / 2 ALU)."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

CASE = "cw31_kalman_filter"
MEDM_PARK = 0x8A00FFFFFFFFFFFF
HEVY_PARK = 0x81C00000
SIMEND = 0x1EF00000000
GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF
PERIOD = 50
FAST_PERIOD = 22
ONE_F_BITS = 0x3F800000
PAGE = 128
ALUS = 2
ACTIVE_HEAVY = (0, 1)
HEVY_ALUCFG = 0x00080000
ROUTES = {26: 0, 0: 20, 2: 20, 3: 1, 27: 2, 28: 3}

FIXTURES = (
    (8, 0.05, 0.25, [4, 4.6, 4.9, 5.1, 4.8, 5.2, 5.05, 4.95]),
    (48, 0.125, 0.375, [((i * 11) % 51 - 25) / 8 for i in range(48)]),
    (1, 0.0625, 0.5, [-2.125]),
    (5, 0, 0, [2, 3, -1, 0.75, -5]),
    (0, 0.125, 0.25, []),
    (-3, 0, 0, []),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        for index, (got, want) in enumerate(zip(actual, expected)):
            if got != want:
                raise ValueError(f"{label} at {index}: {got!r} != {want!r} (length {len(actual)}/{len(expected)})")
        raise ValueError(f"{label}: length {len(actual)}/{len(expected)}")
    raise ValueError(f"{label}: {actual!r} != {expected!r}")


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
            require(
                cycle == last + 1 and row["vld"] in ("0", "1") and row["rdy"] in ("0", "1"),
                f"{path.name}: invalid or missing row at C{cycle}",
            )
            last = cycle
            if row["vld"] == "1":
                require(row["rdy"] == "1", f"{path.name}: blocked at C{cycle}")
                events.append((cycle, int(row["data"], 16)))
    require(last >= through, f"{path.name}: trace ends before SIMEND")
    return events


def medm_trace(path, image, used):
    trace = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            cycle, address, word = line.split()
            pc, instruction = int(address), int(word, 16)
            require(
                int(cycle) == len(trace) and 0 <= pc < used and instruction == image[pc],
                f"{path.name}: incomplete trace or image mismatch at C{cycle}",
            )
            trace.append((pc, instruction))
    require(trace, f"{path.name}: empty trace")
    return trace


def heavy_trace(path, cp_img, cp_used, dp_img, dp_used):
    trace = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            cycle, cp_pc, cp_w, dp_pc, dp_w = line.split()
            cpc, cw, dpc, dw = int(cp_pc), int(cp_w, 16), int(dp_pc), int(dp_w, 16)
            require(
                int(cycle) == len(trace)
                and 0 <= cpc < cp_used
                and cw == cp_img[cpc]
                and 0 <= dpc < dp_used
                and dw == dp_img[dpc],
                f"{path.name}: trace mismatch at C{cycle}",
            )
            trace.append((cpc, cw, dpc, dw))
    require(trace, f"{path.name}: empty trace")
    return trace


def inspect_medm(image):
    require(len(image) == 1024, "wrong Medm image length")
    used = max((i + 1 for i, w in enumerate(image) if w), default=0)
    require(0 < used <= 1024, "invalid Medm image extent")
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not (word >> 63):
            continue
        cond, false_s, true_s = (word >> 61) & 1, (word >> 59) & 3, (word >> 57) & 3
        val = (word >> 48) & 511
        if false_s == 2:
            targets.add(pc + val if cond else val)
        if cond and true_s == 2:
            targets.add(val)
    require(all(0 <= t < used for t in targets), "Medm jump outside image")
    return used, sorted(targets)


def inspect_heavy_cp(image):
    require(len(image) == 1024, "wrong Heavy CP image length")
    used = max((i + 1 for i, w in enumerate(image) if w), default=0)
    require(0 < used <= 1024, "invalid Heavy CP extent")
    targets = set()
    for word in image[:used]:
        if not (word >> 31):
            continue
        val = (word >> 12) & 0x3FF
        m01 = (word >> 25) & 7
        m00 = (word >> 22) & 7
        if m00 == 0 or m01 == 0:
            targets.add(val)
    require(all(0 <= t < used for t in targets), "Heavy CP jump outside image")
    return used, sorted(targets)


def check_all_programs(images, out):
    traces = {}
    h_imgs = {}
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
            require(len(image) == 1024, f"{name}: must contain 1024 words")
            count += 1
            if unit == "tpu":
                require(not any(image), f"{name}: unused TPU IRAM not blank")
                continue
            if unit.endswith("_dp"):
                core = int(unit[3])
                if upt == 0 and core in ACTIVE_HEAVY:
                    dp_used = max((i + 1 for i, w in enumerate(image) if w), default=0)
                    require(0 < dp_used <= 1024, f"{name}: invalid DP extent")
                    h_imgs[(core, "dp")] = (image, dp_used)
                else:
                    require(not any(image), f"{name}: unused DP IRAM not blank")
                continue
            engine = unit.removesuffix("_cp")
            is_ctl = upt == 0 and engine in ("uctl", "dsw")
            is_h = upt == 0 and engine in {f"upu{c}" for c in ACTIVE_HEAVY}
            if not (is_ctl or is_h):
                parked = HEVY_PARK if engine in ("upu0", "upu1", "upu2", "upu3") else MEDM_PARK
                require(image[0] == parked and not any(image[1:]), f"{name}: not parked")
                continue
            if is_ctl:
                used, targets = inspect_medm(image)
                tr = medm_trace(out / f"{engine}_inst.log", image, used)
                traces[engine] = tr
                print(f"{engine} IRAM={used}/1024 targets={targets}")
                if engine == "dsw":
                    encoded = sum((w & MASK) << (32 * i) for i, w in enumerate(image[:14]))
                    exact("DSW route", encoded, sum((di + 1) << (6 * do) for do, di in ROUTES.items()))
                    require(
                        all(w >> 32 == 16 + i for i, w in enumerate(image[:14]))
                        and image[14] == MEDM_PARK
                        and all(pc == 14 for pc, _ in tr[14:]),
                        "DSW must hold static route",
                    )
            else:
                core = int(engine[3])
                cp_used, targets = inspect_heavy_cp(image)
                h_imgs[(core, "cp")] = (image, cp_used, targets)

    for core in ACTIVE_HEAVY:
        cp_img, cp_used, targets = h_imgs[(core, "cp")]
        dp_img, dp_used = h_imgs[(core, "dp")]
        tr = heavy_trace(out / f"upu{core}_inst.log", cp_img, cp_used, dp_img, dp_used)
        traces[f"upu{core}"] = tr
        # Verify 0 mode switches (ALUCFG written once)
        cfgs = [dw & MASK for _, _, _, dw in tr if (dw >> 75) == 0 and ((dw >> 32) & 0x00010000)]
        exact(f"H{core} ALUCFG (0 mode switches)", cfgs, [HEVY_ALUCFG])
        # Verify runtime CNT1 sample-counter activations (one per non-empty frame: RADR_CNT1_MISCX=16, val=0x01e1)
        cnt_runs = [i for i, (_, cw, _, _) in enumerate(tr)
                    if (cw >> 31) == 0 and ((cw >> 26) & 31) == 16 and ((cw >> 10) & 0xFFFF) == 0x01E1]
        exp_nonempty = sum(1 for n, _, _, _ in FIXTURES if n > 0)
        exact(f"H{core} runtime CNT1 runs", len(cnt_runs), exp_nonempty)
        print(f"H{core} CP={cp_used}/1024 DP={dp_used}/1024 targets={targets} CNT1_runs={len(cnt_runs)}")

    require(count == 76, "incomplete IRAM set")
    ctl = traces["uctl"]
    ends = [i for i, (_, w) in enumerate(ctl) if w == SIMEND]
    require(len(ends) == 1 and all(w == MEDM_PARK for _, w in ctl[ends[0] + 1 :]),
            "UCTL must reach one SIMEND and park")
    sim_end = ends[0]
    ports = {di: handshakes(out / f"dsw_di{di}.log", sim_end) for di in set(ROUTES.values())}
    monitored = {0, 1, 4, 6, 26, 27, 28, 32, 38, 48, 49, 52, 55, 58}
    for do in ROUTES.keys() & monitored:
        di = ROUTES[do]
        exact(f"DSW DI{di}/DO{do}", handshakes(out / f"dsw_do{do}.log", sim_end), ports[di])
    return traces, sim_end, ports


def run_binding(log, case):
    source = log.read_text(encoding="utf-8")
    require(
        re.search(r"^(?:-case\s*:|@ 1\. running case:)\s*" + case + r"\s*$", source, re.M)
        and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", source, re.M),
        "case or upc_noVCD.vrl run identity mismatch",
    )
    body = source.split("======== [4/5] run_sim ========", 1)[-1].split("@ 4. running sim", 1)[-1].split("======== [5/5]", 1)[0]
    require(
        ">> Simulation Start" in body
        and ">> Simulation End" in body
        and not re.search(r"%Er" r"ror|%Warning|FATAL|Assertion failed|Reached max sim time|not found", body, re.I),
        "incomplete simulation or model diagnostic",
    )


def locations():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--run-dir", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--host-only", action="store_true", help="compare the two C models")
    args = parser.parse_args()
    if args.directory and args.run_dir:
        parser.error("choose one run directory")
    current = Path(__file__).resolve().parent
    selected = args.run_dir or args.directory
    if selected:
        root = selected.resolve()
        source = root if (root / (CASE + ".c")).is_file() else current
        log = root / "run/out/run_sim.log"
    else:
        root = next(p for p in current.parents if (p / "run_all.py").is_file())
        source = current
        log = Path(os.environ.get("PUT_CASE_LOG", root / "run/out/run_sim.log"))
    return root, source, log, args.host_only


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def model_results(source):
    result = []
    with tempfile.TemporaryDirectory(prefix="cw31_reference_") as tmp:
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
                "-shared",
                "-fPIC",
                str(source / (CASE + ".c")),
                str(source / (CASE + "_cmodel.c")),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        fptr = ctypes.POINTER(ctypes.c_float)
        u32ptr = ctypes.POINTER(ctypes.c_uint32)
        argtypes = [fptr, ctypes.c_int, ctypes.c_float, ctypes.c_float, fptr, fptr]
        lib.kalman_filter.argtypes = argtypes
        lib.cw31_kalman_filter_model.argtypes = [*argtypes, fptr, u32ptr]
        lib.kalman_filter.restype = lib.cw31_kalman_filter_model.restype = None
        for n, q, r, observations in FIXTURES:
            words_n = max(0, n)
            z = (ctypes.c_float * words_n)(*observations)
            arrays = [(ctypes.c_uint32 * PAGE)(*[GUARD] * PAGE) for _ in range(5)]
            ref_x, ref_p, model_x, model_p, gain = arrays
            guards = (ctypes.c_uint32 * PAGE)()
            xref, pref, xmod, pmod, kgain = (ctypes.cast(v, fptr) for v in arrays)
            lib.kalman_filter(z, n, q, r, xref, pref)
            lib.cw31_kalman_filter_model(z, n, q, r, xmod, pmod, kgain, guards)
            exact("clean C vs FP32 model x", list(ref_x), list(model_x))
            exact("clean C vs FP32 model p", list(ref_p), list(model_p))
            for label, values in (("x", ref_x), ("p", ref_p), ("gain", gain)):
                exact(f"{label} C guard", values[words_n:], [GUARD] * (PAGE - words_n))
            result.append((ref_x[:words_n], ref_p[:words_n], gain[:words_n], guards[:words_n]))
    print(f"clean C / FP32 model: {2 * sum(len(row[0]) for row in result)} result words, max 0 ULP")
    return result


def expected_images():
    bank = [[0] * 1024, [0] * 1024, [0] * 1024, [0] * 1024]
    for i, (n, q, r, obs) in enumerate(FIXTURES):
        z = i * PAGE + 1
        bank[0][z : z + len(obs)] = [bits(value) for value in obs]
        bank[1][8 * i : 8 * i + 3] = [n & MASK, bits(q), bits(r)]
    return bank


def verify(root, log, reference):
    run_binding(log, CASE)
    inp, out = root / "run/in", root / "run/out"
    banks = expected_images()
    for i, expected in enumerate(banks):
        exact(f"UDM MB{i} init", words(inp / f"udm_mb{i}_init.hex"), expected)
    traces, sim_end, ports = check_all_programs(inp, out)
    mra, mrd, kp_stream = ports[0], ports[20], ports[1]
    wa, wd = ports[2], ports[3]

    # Single UDM p1 write port interleaves MB2 (x_est) and MB3 (p_est) 2 cycles apart per sample
    exact("paired MWA/MWD cycles", [c for c, _ in wa], [c for c, _ in wd])
    expected_writes = []
    for f, (xs, ps, _, _) in enumerate(reference):
        for i, (xv, pv) in enumerate(zip(xs, ps)):
            expected_writes.append((0x1000 + f * PAGE + i + 1, xv))
            expected_writes.append((0x2000 + f * PAGE + i + 1, pv))
    exact("complete MB2/MB3 write pairs", list(zip([a for _, a in wa], [v for _, v in wd])), expected_writes)

    kp_map = dict(kp_stream)
    h0_tr = traces["upu0"]
    sample_offset, read_offset, guard_count = 0, 0, 0
    first_e2e, first_n = None, 0
    total_kp_expected = 0
    total_fast_samples = 0
    previous_last_commit = None
    previous_fast_end = False
    for f, (xs, ps, gains, guarded) in enumerate(reference):
        n = len(xs)
        b = f * PAGE
        z_offsets = [b + 1, *range(b + 1, b + 1 + n)] if n else []
        ds = list(range(8 * f, 8 * f + 3))
        addresses = [0x800 + i for i in ds] + [0x400 + i for i in z_offsets]
        reads = mra[read_offset : read_offset + len(addresses)]
        returns = mrd[read_offset : read_offset + len(addresses)]
        exact(f"frame {f}: complete read addresses", [a for _, a in reads], addresses)
        exact(f"frame {f}: read return phase", [c for c, _ in returns], [c + 2 for c, _ in reads])
        expected_mrd = [banks[1][i] for i in ds] + [banks[0][i] for i in z_offsets]
        exact(f"frame {f}: source MRD words", [v for _, v in returns], expected_mrd)
        first = reads[0][0]
        if previous_last_commit is not None:
            exp_skew = 1 if previous_fast_end else -3
            exact(f"frame {f}: descriptor prefetch relative to prior p commit", first - previous_last_commit, exp_skew)
        if n:
            # Determine exact fixed-point trigger index (first i where bits(p[i]) == bits(p_prev))
            p_prev = ONE_F_BITS
            trig = None
            for idx, pv in enumerate(ps):
                if pv == p_prev:
                    trig = idx + 1
                    break
                p_prev = pv
            slow_n = n if (trig is None or trig >= n) else trig
            fast_n = n - slow_n
            total_fast_samples += fast_n

            obs_cycles = [c for c, _ in reads[4 : 4 + n]]
            x_w_cycles = [wa[2 * (sample_offset + i)][0] for i in range(n)]
            p_w_cycles = [wa[2 * (sample_offset + i) + 1][0] for i in range(n)]
            x_commits = [c + 1 for c in x_w_cycles]
            p_commits = [c + 1 for c in p_w_cycles]

            exp_x_dts = []
            for idx in range(n - 1):
                if idx + 1 < slow_n:
                    exp_x_dts.append(PERIOD)
                elif idx + 1 == slow_n:
                    exp_x_dts.append(24)
                else:
                    exp_x_dts.append(FAST_PERIOD)
            exact(f"frame {f}: x II intervals", [b_ - a_ for a_, b_ in zip(x_commits, x_commits[1:])], exp_x_dts)
            exact(f"frame {f}: p II intervals", [b_ - a_ for a_, b_ in zip(p_commits, p_commits[1:])], exp_x_dts)
            exact(f"frame {f}: x/p write offset", [pc - xc for xc, pc in zip(x_w_cycles, p_w_cycles)], [2] * n)
            exact(
                f"frame {f}: slow x write skew from obs MRA",
                [c + 58 for c in obs_cycles[:slow_n]],
                x_w_cycles[:slow_n],
            )
            # Verify K and p on DI1 (H0 -> H1) ONLY for slow_n samples (fast samples skip DI1!)
            exact(f"frame {f}: slow K gains on DI1", [kp_map.get(c + 36) for c in obs_cycles[:slow_n]], list(gains[:slow_n]))
            exact(f"frame {f}: slow p values on DI1", [kp_map.get(c + 50) for c in obs_cycles[:slow_n]], list(ps[:slow_n]))
            total_kp_expected += 2 * slow_n
            # Verify FDIV.S launch on H0 DP for slow_n samples, and ZERO FDIV on fast_n samples!
            fdiv_flags = [((h0_tr[c + 13][3] >> 75) == 1 and ((h0_tr[c + 13][3] >> 42) & 7) == 4) for c in obs_cycles[:slow_n]]
            exact(f"frame {f}: FDIV issue vs zero-den guard", fdiv_flags, [not g for g in guarded[:slow_n]])
            if fast_n > 0:
                fast_fdivs = [
                    cyc for cyc in range(obs_cycles[slow_n], p_commits[-1])
                    if (h0_tr[cyc][3] >> 75) == 1 and ((h0_tr[cyc][3] >> 42) & 7) == 4
                ]
                exact(f"frame {f}: zero FDIV during fast path", fast_fdivs, [])
            previous_last_commit = p_commits[-1]
            previous_fast_end = fast_n > 0
            if first_e2e is None:
                first_e2e, first_n = p_commits[-1] - first, n
            print(
                f"frame={f} samples={n} slow={slow_n} fast={fast_n} first_MRA={first} "
                f"first_x_commit={x_commits[0]} last_p_commit={p_commits[-1]} "
                f"E2E={p_commits[-1] - first} zero_den={sum(guarded)}"
            )
        else:
            previous_last_commit = None
            previous_fast_end = False
            print(f"frame={f} samples=0 first_MRA={first}")
        guard_count += sum(guarded)
        sample_offset += n
        read_offset += len(addresses)

    require(read_offset == len(mra) == len(mrd), "unexpected reads beyond final frame")
    exact("total DI1 K/p beats (no extras)", len(kp_stream), total_kp_expected)

    last_commit = wa[-1][0] + 1
    last_park = 0
    for core in ACTIVE_HEAVY:
        tr = traces[f"upu{core}"]
        park_pc = tr[-1][0]
        park_cyc = next(t for t in range(len(tr) - 1, -1, -1) if tr[t][0] != park_pc) + 1
        last_park = max(last_park, park_cyc)
    require(
        16 <= sim_end - max(last_commit, last_park) <= 32,
        f"SIMEND C{sim_end} must follow last commit C{last_commit} and park C{last_park} by 16-32 cycles",
    )
    print(f"SIMEND=C{sim_end} last_commit=C{last_commit} business_batch={last_commit - mra[0][0]} "
          f"last_park=C{last_park} margin={sim_end - max(last_commit, last_park)}")
    return sample_offset, guard_count, first_e2e, first_n


def main():
    try:
        root, source, log, host_only = locations()
        reference = model_results(source)
        if host_only:
            return 0
        samples, guards, e2e, n_samples = verify(root, log, reference)
        print("=== PERFORMANCE (UPT0) ===")
        print("dtype          : fp32")
        print("core           : Heavy/UPT0")
        print(f"alu count      : {ALUS} (H0 MRA/p/K/zero-den-bypass; H1 x-update/MB2+MB3 writeback)")
        print(f"input num      : {n_samples}")
        print(f"net throughput : {FAST_PERIOD} cyc/result")
        print(f"per-alu ii     : {FAST_PERIOD * ALUS:.4g} alu*cyc/result")
        print(f"transient ii   : {PERIOD} cyc/result ({PERIOD * ALUS:.4g} alu*cyc/result)")
        print(f"e2e delay      : {f'{e2e} cyc' if e2e is not None else 'N/A'}")
        print(f"e2e throughput : {f'{e2e / n_samples:.4g} cyc/input' if (e2e is not None and n_samples > 0) else 'N/A'}")
        print("=== SUMMARY ===")
        print(f"bit_match      : {2 * samples}")
        print("bit_mismatch   : 0")
        print(
            f"detail         : {2 * samples} output words, {samples} gains, "
            f"{guards} zero-den guards, extra_beats=0 missing_beats=0"
        )
        print("RESULT         : PASS")
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print(f"RESULT : FAIL ({error})")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
