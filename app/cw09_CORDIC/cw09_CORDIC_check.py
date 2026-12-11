#!/usr/bin/env python3
"""Strict verification for cw09_CORDIC (2 Heavy: H0 + H1, 2 ALU, Heavy/UPT0)."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PARK_MEDM = 0x8A00FFFFFFFFFFFF
PARK_HEVY_ZERO = 0x81C00000
SIMEND = 0x1EF00000000
MASK = 0xFFFFFFFF

CASE = "cw09_CORDIC"
INPUT_BASE = 0x0C000C00
ATAN_BASE = INPUT_BASE + 128
OUTPUT_BASE = 0x1000
ROUTES = {1: 20, 2: 1, 3: 21, 26: 0, 27: 2, 28: 3}
FRAMES = 6
PAIR_II = 243
LUT_BASE = 0x400 + 582
LUT_MIN, LUT_MAX = -422, 421
TABLE = (8192, 4836, 2555, 1297, 651, 326, 163, 81, 41, 20, 10, 5, 3, 1, 1, 0)

DP_SFR1_ALUCFG = 0x00010000
RADR_CNT0_ENDXX = 0x0C  # bank0 addr 01100
RADR_CNT0_MISCX = 0x0D  # bank0 addr 01101
RADR_CNT1_MISCX = 0x10  # bank0 addr 10000
RADR_CNT2_MISCX = 0x13  # bank0 addr 10011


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
                    f"{label} at {index}: {got!r} != {want!r} "
                    f"(length {len(actual)}/{len(expected)})"
                )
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


def native_trace(path, image, used):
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


def heavy_trace(path, cp_image, dp_image, cp_used, dp_used):
    trace = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            require(len(parts) == 5, f"{path.name}: expected 5 columns for Heavy trace")
            cycle, cp_pc, cp_word, dp_pc, dp_word = (
                int(parts[0]),
                int(parts[1]),
                int(parts[2], 16),
                int(parts[3]),
                int(parts[4], 16),
            )
            require(
                cycle == len(trace)
                and 0 <= cp_pc < cp_used
                and cp_word == cp_image[cp_pc]
                and 0 <= dp_pc < dp_used
                and dp_word == dp_image[dp_pc],
                f"{path.name}: incomplete trace or CP/DP image mismatch at C{cycle}",
            )
            trace.append((cp_pc, cp_word, dp_pc, dp_word))
    require(trace, f"{path.name}: empty trace")
    return trace


def inspect_medm_image(image):
    require(len(image) == 1024, "wrong number of words in Medm image")
    used = max((index + 1 for index, word in enumerate(image) if word), default=0)
    require(used, "empty active Medm image")
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not (word >> 63):
            continue
        cond, false, true = (word >> 61) & 1, (word >> 59) & 3, (word >> 57) & 3
        value = (word >> 48) & 511
        if false == 2:
            targets.add(pc + value if cond else value)
        if cond and true == 2:
            targets.add(value)
    require(all(target < used for target in targets), "Medm jump outside effective image")
    return used, sorted(targets)


def inspect_heavy_images(cp_image, dp_image):
    require(len(cp_image) == 1024 and len(dp_image) == 1024, "wrong Heavy image length")
    cp_used = max((i + 1 for i, w in enumerate(cp_image) if w), default=0)
    dp_used = max((i + 1 for i, w in enumerate(dp_image) if w), default=0)
    require(cp_used > 0 and dp_used > 0, "empty active Heavy image")
    targets = set()
    for pc, w in enumerate(cp_image[:cp_used]):
        if w >> 31:
            dppc = w & 0xFFF
            addr = (w >> 12) & 0x3FF
            m00 = (w >> 22) & 7
            m01 = (w >> 25) & 7
            m10 = (w >> 28) & 3
            if m00 == 0 and m10 in (0, 2, 3):
                targets.add(addr)
            if m01 == 0 and m10 in (1, 2, 3):
                targets.add(addr)
        else:
            dppc = w & 0x3FF
        require(0 <= dppc < dp_used, f"Heavy CP PC {pc} references out-of-range DPPC {dppc}/{dp_used}")
    require(all(t < cp_used for t in targets), f"Heavy jump outside effective image: {sorted(targets)}")
    return cp_used, dp_used, sorted(targets)


def check_inactive_images(images):
    for u in range(4):
        prefix = "" if u == 0 else f"upt{u}_"
        for c in range(8):
            cp = words(images / f"{prefix}upu{c}_cp_iram_init.hex")
            dp = words(images / f"{prefix}upu{c}_dp_iram_init.hex")
            dr = words(images / f"{prefix}upu{c}_dp_Dram_init.hex")
            require(len(cp) == 1024 and len(dp) == 1024 and len(dr) == 1024, "bad IRAM/Dram len")
            exact(f"{prefix}upu{c} Dram zeros", dr, [0] * 1024)
            if u == 0 and c in (0, 1):
                continue
            if c < 4:
                exact(f"{prefix}upu{c} parked Heavy CP", cp, [PARK_HEVY_ZERO] + [0] * 1023)
                exact(f"{prefix}upu{c} parked Heavy DP", dp, [0] * 1024)
            else:
                exact(f"{prefix}upu{c} parked Medm CP", cp, [PARK_MEDM] + [0] * 1023)
                exact(f"{prefix}upu{c} parked Medm DP", dp, [0] * 1024)
        exact(f"{prefix}tpu zeros", words(images / f"{prefix}tpu_iram_init.hex"), [0] * 1024)
        if u != 0:
            exact(f"{prefix}uctl parked", words(images / f"{prefix}uctl_iram_init.hex"), [PARK_MEDM] + [0] * 1023)
            exact(f"{prefix}dsw parked", words(images / f"{prefix}dsw_iram_init.hex"), [PARK_MEDM] + [0] * 1023)
        for b in range(16):
            if u == 0 and b in (0, 1):
                continue
            exact(f"{prefix}udm_mb{b} initial zeros", words(images / f"{prefix}udm_mb{b}_init.hex"), [0] * 1024)
    for b in range(6):
        exact(f"shmem_mb{b} zeros", words(images / f"shmem_mb{b}_init.hex"), [0] * 1024)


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
        and not re.search(
            r"%Er" r"ror|%Warning|FATAL|Assertion failed|Reached max sim time|not found",
            body,
            re.I,
        ),
        "incomplete simulation or model diagnostic",
    )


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
    subprocess.run(
        [
            "/usr/bin/gcc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DCASE_NO_MAIN",
            "-shared",
            "-fPIC",
            *(str(source / name) for name in inputs),
            *extra,
            "-o",
            str(library),
        ],
        check=True,
    )
    return ctypes.CDLL(str(library))


def clean_c(source, angles):
    with tempfile.TemporaryDirectory(prefix="cw09_ref_c_") as tmp:
        fn = shared_reference(source, tmp, CASE + ".c").CORDIC
        ptr = ctypes.POINTER(ctypes.c_int32)
        fn.argtypes = (ctypes.c_int32, ptr, ptr, ptr)
        fn.restype = None
        out = []
        for pair in angles:
            pair_res = []
            for angle in pair:
                res = [ctypes.c_int32() for _ in range(3)]
                fn(angle, *(ctypes.byref(v) for v in res))
                pair_res.append(tuple(v.value & MASK for v in res))
            out.append(pair_res)
        return out


def independent_model(angle):
    z = (angle - 1 + 0x8000) % 65536 - 0x8000 + 1
    x, y = 19898, 0
    if z > 16384:
        x, z = -x, z - 32768
    elif z < -16384:
        x, z = -x, z + 32768
    for i, a in enumerate(TABLE):
        sx, sy = x >> i, y >> i
        d = 1 if z >= 0 else -1
        x, y, z = x - d * sy, y + d * sx, z - d * a
    s, c = y, x
    z = 0
    if x < 0:
        x, y, z = -x, -y, (32768 if y >= 0 else -32768)
    for i, a in enumerate(TABLE[:8]):
        sx, sy = x >> i, y >> i
        d = 1 if y >= 0 else -1
        x, y, z = x + d * sy, y - d * sx, z + d * a
    return (s & MASK, c & MASK, (z + tail_delta(y)) & MASK), y


def tail_delta(y):
    delta = 0
    for dx, a in zip((210, 105, 52, 26, 13, 6, 3, 1), TABLE[8:]):
        sign = 1 if y >= 0 else -1
        y -= sign * dx
        delta += sign * a
    return delta


def verify(root, source):
    images, out = root / "run/in", root / "run/out"
    check_inactive_images(images)

    # 1. UCTL & DSW static route checks
    uctl_img = words(images / "uctl_iram_init.hex")
    uctl_used, uctl_targets = inspect_medm_image(uctl_img)
    uctl_tr = native_trace(out / "uctl_inst.log", uctl_img, uctl_used)
    print(f"uctl IRAM={uctl_used}/1024 targets={uctl_targets}")

    ends = [i for i, (_, w) in enumerate(uctl_tr) if w == SIMEND]
    require(
        len(ends) == 1 and all(w == PARK_MEDM for _, w in uctl_tr[ends[0] + 1 :]),
        "UCTL must reach one SIMEND and park",
    )
    simend = ends[0]

    dsw_img = words(images / "dsw_iram_init.hex")
    dsw_used, dsw_targets = inspect_medm_image(dsw_img)
    dsw_tr = native_trace(out / "dsw_inst.log", dsw_img, dsw_used)
    print(f"dsw IRAM={dsw_used}/1024 targets={dsw_targets}")
    encoded = sum((w & MASK) << (32 * i) for i, w in enumerate(dsw_img[:14]))
    expected_route = sum((di + 1) << (6 * do) for do, di in ROUTES.items())
    exact("DSW static route (6 routes)", encoded, expected_route)
    require(all(w >> 32 == 16 + i for i, w in enumerate(dsw_img[:14])),
            "DSW initial register sequence")
    lookup_routes = {**ROUTES, 29: 2}
    del lookup_routes[27]
    lookup_encoded = sum((di + 1) << (6 * do) for do, di in lookup_routes.items())
    normal_sdo5 = (expected_route >> 160) & MASK
    lookup_sdo5 = (lookup_encoded >> 160) & MASK
    updates = [(cycle, word & MASK) for cycle, (_, word) in enumerate(dsw_tr)
               if cycle >= 14 and word >> 32 == 21]
    exact("DSW alternate p1 MRA and MWA", [w for _, w in updates],
          [lookup_sdo5, normal_sdo5] * FRAMES)
    require(all(word == PARK_MEDM for _, word in dsw_tr[updates[-1][0] + 1 :]),
            "DSW must park after restoring the final write window")

    # 2. Heavy H0 & H1 IRAM, traces, 0 mode switches, CNT0/CNT1/CNT2 hardware loops, lockstep park
    h_traces = {}
    h_parks = []
    for cid in (0, 1):
        cp_img = words(images / f"upu{cid}_cp_iram_init.hex")
        dp_img = words(images / f"upu{cid}_dp_iram_init.hex")
        cp_used, dp_used, targets = inspect_heavy_images(cp_img, dp_img)
        tr = heavy_trace(out / f"upu{cid}_inst.log", cp_img, dp_img, cp_used, dp_used)
        h_traces[cid] = tr
        print(f"upu{cid} CP={cp_used}/1024 DP={dp_used}/1024 targets={len(targets)}")

        alucfg_writes = []
        cnt0_arms, cnt1_arms, cnt2_arms = 0, 0, 0
        for cyc, (pc, cw, dppc, dw) in enumerate(tr):
            if not (cw >> 31):
                radr = (cw >> 26) & 0x1F
                val = (cw >> 10) & 0xFFFF
                if radr == RADR_CNT0_MISCX and val == 0x0161:
                    cnt0_arms += 1
                elif radr == RADR_CNT1_MISCX and val == 0x0171:
                    cnt1_arms += 1
                elif radr == RADR_CNT2_MISCX and val == 0x0175:
                    cnt2_arms += 1
            if not (dw >> 75):
                addr = (dw >> 32) & MASK
                val = dw & MASK
                if addr & DP_SFR1_ALUCFG:
                    alucfg_writes.append((cyc, val))
        exact(f"upu{cid} ALUCFG writes (0 mode switches)", [v for _, v in alucfg_writes], [0])
        exact(f"upu{cid} CNT0 loop arms (6 rot + 6 vec)", cnt0_arms, 2 * FRAMES)
        exact(f"upu{cid} CNT1 round-index arms", cnt1_arms, 2 * FRAMES)
        exact(f"upu{cid} CNT2 period-6 arms", cnt2_arms, 2 * FRAMES)

        park_pc = tr[-1][0]
        park_word = cp_img[park_pc]
        require(
            (park_word >> 31) == 1 and ((park_word >> 28) & 3) == 0 and ((park_word >> 22) & 7) == 6,
            f"upu{cid} must end parked on M00_PLS0",
        )
        last_active = max(c for c, (p, _, _, _) in enumerate(tr) if p != park_pc)
        require(all(p == park_pc for p, _, _, _ in tr[last_active + 1 :]), f"upu{cid} left park PC")
        h_parks.append(last_active + 1)

    exact("H0/H1 lockstep park cycle", h_parks[0], h_parks[1])
    last_park = max(h_parks)

    # Read the query words from the image so frozen-IRAM pressure is checked by the same path.
    banks = [words(images / f"udm_mb{bank}_init.hex") for bank in (0, 1)]
    angles = [(ctypes.c_int32(banks[0][g]).value, ctypes.c_int32(banks[1][g]).value)
              for g in range(FRAMES)]
    for bank in (0, 1):
        expected_bank = [0] * 1024
        expected_bank[:FRAMES] = [pair[bank] & MASK for pair in angles]
        expected_bank[128:144] = list(TABLE)
        if bank == 0:
            for y in range(LUT_MIN, LUT_MAX + 1):
                expected_bank[LUT_BASE - 0x400 + y] = tail_delta(y) & MASK
        exact(f"MB{bank} input and constant layout", banks[bank], expected_bank)

    ports = {di: handshakes(out / f"dsw_di{di}.log", simend) for di in set(ROUTES.values())}
    monitored = {0, 1, 4, 6, 26, 28, 32, 38, 48, 49, 52, 55, 58}
    for do in sorted(ROUTES.keys() & monitored):
        di = ROUTES[do]
        exact(f"DSW DI{di}/DO{do}", handshakes(out / f"dsw_do{do}.log", simend), ports[di])

    reference = clean_c(source, angles)
    residuals = []
    for g, angle_pair in enumerate(angles):
        expected_y = []
        for lane, angle in enumerate(angle_pair):
            expected, y = independent_model(angle)
            exact(f"frame {g} lane {lane} Python prefix/tail vs GCC clean C", expected, reference[g][lane])
            require(LUT_MIN <= y <= LUT_MAX, f"frame {g} y8 outside proven range: {y}")
            expected_y.append(y)
        residuals.append(expected_y)

    di0, di1, di2, di3 = ports[0], ports[1], ports[2], ports[3]
    di20, di21 = ports[20], ports[21]
    writes = handshakes(out / "dsw_do27.log", simend)
    write_cycles = {cycle for cycle, _ in di3}
    lookup_p1 = [(t, value) for t, value in di2 if t not in write_cycles]
    exact("every H1 write IP beat routed to p1 MWA",
          [(t, value) for t, value in di2 if t in write_cycles], writes)
    exact("p1 MWA/MWD pairing cycles", [t for t, _ in writes], [t for t, _ in di3])
    exact("p1 LUT read count", len(lookup_p1), FRAMES)
    exact("p0 total read count", len(di0), 26 * FRAMES)
    exact("write count", len(writes), FRAMES * 6)
    angle_mras = [di0[26*g][0] for g in range(FRAMES)]
    exact("periodic angle-pair MRA cadence", angle_mras,
          [angle_mras[0] + PAIR_II * g for g in range(FRAMES)])

    expected_mrd0, expected_mrd1 = [], []
    expected_di1, expected_writes = [], []
    round_iis, e2e_list = set(), []
    for g, (u, v) in enumerate(angles):
        begin = 26 * g
        f_mra = angle_mras[g]
        exact(f"frame {g} angle MRA addr", di0[begin][1], INPUT_BASE + g)
        expected_mrd0.append((f_mra + 2, u & MASK))
        expected_mrd1.append((f_mra + 2, v & MASK))

        for phase, base_idx, count in (("rot", begin+1, 16), ("vec", begin+17, 8)):
            ph_reads = di0[base_idx : base_idx+count]
            exact(f"frame {g} {phase} live atan table addresses",
                  [a for _, a in ph_reads], [ATAN_BASE+i for i in range(count)])
            round_iis.update(ph_reads[i+1][0]-ph_reads[i][0] for i in range(1, count-1))
            for (tick, _), val in zip(ph_reads, TABLE):
                expected_mrd0.append((tick+2, val))
                expected_mrd1.append((tick+2, val))

        y0, y1 = residuals[g]
        t0, a0 = di0[begin+25]
        t1, a1 = lookup_p1[g]
        exact(f"frame {g} residual addresses", (a0, a1), (LUT_BASE+y0, LUT_BASE+y1))
        exact(f"frame {g} disjoint shared-bank request cycles", t1, t0+1)
        on, off = updates[2*g][0], updates[2*g+1][0]
        require(on < t1 < off < writes[6*g+4][0], f"frame {g} lookup route window")
        expected_mrd0.append((t0+2, tail_delta(y0) & MASK))
        expected_mrd1.append((t1+2, tail_delta(y1) & MASK))

        l_ref, r_ref = reference[g]
        expected_di1.extend(l_ref)
        left, right = OUTPUT_BASE+1+3*g, OUTPUT_BASE+513+3*g
        expected_writes.extend(((right, r_ref[0]), (right+1, r_ref[1]),
                               (left, l_ref[0]), (left+1, l_ref[1]),
                               (right+2, r_ref[2]), (left+2, l_ref[2])))
        last_commit = writes[6*g+5][0]+1
        e2e = last_commit-f_mra
        e2e_list.append(e2e)
        print(f"group={g} first_MRA={f_mra} LUT={t0}/{t1} residuals={y0}/{y1} "
              f"last_commit={last_commit} e2e={e2e} round_II=6 pairs_II={PAIR_II}")

    exact("steady-state CORDIC round_II", sorted(round_iis), [6])
    exact("p0 return data, including left tail correction", di20, expected_mrd0)
    exact("p1 return data, including right tail correction", di21, expected_mrd1)
    exact("H0->H1 left handoff stream (DI1)", [v for _, v in di1], expected_di1)
    exact("all 36 UDM writes vs GCC clean C",
          [(a, val) for (_, a), (_, val) in zip(writes, di3)], expected_writes)
    exact("E2E across all frames", e2e_list, [PAIR_II+5] * FRAMES)
    pairs_ii = PAIR_II
    di2 = writes

    last_commit = di2[-1][0] + 1
    margin = simend - max(last_commit, last_park)
    require(
        16 <= margin <= 32,
        f"SIMEND margin {margin} (simend={simend}, commit={last_commit}, park={last_park}) outside [16, 32]",
    )
    print(
        f"live_reads={len(di0)+len(lookup_p1)} LUT_reads={2*len(lookup_p1)} di1_handoff={len(di1)}/{len(di1)} "
        f"angles={2 * FRAMES} write_bitmatch={len(expected_writes)}/{len(expected_writes)} "
        f"extra_beats=0 missing_beats=0 SIMEND=1 margin={margin}"
    )
    return pairs_ii, e2e_list[0]


def main():
    root, source, log = locations()
    run_binding(log, CASE)
    pairs_ii, e2e = verify(root, source)
    net_ii = pairs_ii / 2.0
    alu_ii = 2.0 * net_ii
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print("core           : Heavy/UPT0")
    print("alu count       : 2 (2 Heavy cores: H0 left+MCAST2 MRA, H1 right+WB)")
    print("input num       : 2")
    print(f"net throughput  : {net_ii:g} cyc/result")
    print(f"per-alu ii      : {alu_ii:g} alu*cyc/result")
    print("feedback gap    : 6 cyc/round (16 rotation and 8 vector rounds per track)")
    print(f"e2e delay       : {e2e} cyc (per angle pair)")
    print(f"e2e throughput  : {e2e / 2.0:g} cyc/input")
    print("=== SUMMARY ===")
    print("bit_match       : 36")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT          : FAIL")
        sys.exit(1)
