#!/usr/bin/env python3
"""Check 9-way parallel on-device Armstrong scan, ordered merge, capacity filtering, full writes and clean C."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PARK = 0x8A00FFFFFFFFFFFF
PARK_HEAVY = 0x8D800000
SIMEND = 0x1EF00000000
C_GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF

CASE = "cw01_NarcissusNumber"
CAPS = (8, 2, 0)
# Static 12-edge DSW routes (DO -> DI):
#   DI0 (H0.TX0 p(j,k)) -> DO2(H1), DO4(H2), DO6(H3), DO8(M4), DO10(M5)
#   DI1 (H0.TX1 MRA0)   -> DO26(UDM p0.MRA)
#   DI20 (UDM p0.MRD)   -> DO3(H1.RX1)
#   Ordered daisy chain: DI3(H1)->DO5(H2), DI5(H2)->DO7(H3), DI7(H3)->DO11(M5) [M4 bypassed!]
#   Paired writes: DI10(M5.TX0)->DO27(UDM p1.MWA), DI11(M5.TX1)->DO28(UDM p1.MWD)
ROUTES = {
    2: 0, 4: 0, 6: 0, 8: 0, 10: 0,
    26: 1, 3: 20,
    5: 3, 7: 5, 11: 7,
    27: 10, 28: 11,
}
BASE0, BASE2 = 0x400, 0x1000
PAGE = 32
LANES = 9
BEATS_PER_FRAME = 100
ITEMS = LANES * BEATS_PER_FRAME  # 900 candidates (100..999)
ALU_COUNT = 8  # 4 Heavy (4 ALU) + 2 Medm (4 ALU)
NET_II = 1.0 / LANES  # 0.1111 cyc/candidate (9 parallel lanes at II=1)
PER_ALU_II = ALU_COUNT / float(LANES)  # 0.8889 alu*cyc/candidate

EXP_PJK = [((j ** 3 - 10 * j) + (k ** 3 - k)) & MASK for j in range(10) for k in range(10)]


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
    require(all(0 <= target < used and target <= 511 for target in targets),
            "medm jump outside effective image or > 511")
    return used, sorted(targets)


def inspect_heavy_images(cp_image, dp_image):
    require(len(cp_image) == 1024 and len(dp_image) == 1024, "wrong heavy image size")
    cp_used = max((i + 1 for i, w in enumerate(cp_image) if w), default=0)
    dp_used = max((i + 1 for i, w in enumerate(dp_image) if w), default=0)
    require(0 < cp_used <= 1024 and 0 < dp_used <= 1024, "invalid active heavy image size")
    return cp_used, dp_used


def control_and_routes(images, out, routes, heavy_ids, medm_modes):
    traces = {}
    for u in heavy_ids:
        cp_img = words(images / f"upu{u}_cp_iram_init.hex")
        dp_img = words(images / f"upu{u}_dp_iram_init.hex")
        cp_used, dp_used = inspect_heavy_images(cp_img, dp_img)
        traces[f"upu{u}"] = heavy_trace(out / f"upu{u}_inst.log", cp_img, cp_used, dp_img, dp_used)
        print(f"upu{u} CP_IRAM={cp_used}/1024 DP_IRAM={dp_used}/1024")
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
                    and image[14] == PARK and all(pc == 14 for pc, _ in trace[14:]),
                    "DSW must adopt a static route")
        elif unit.startswith("upu"):
            mode_writes = [word & MASK for _, word in trace if word >> 32 == 15]
            exact(f"{unit} integer lane modes", mode_writes, [medm_modes[int(unit[3:])]])
    ctl = traces["uctl"]
    ends = [i for i, (_, word) in enumerate(ctl) if word == SIMEND]
    require(len(ends) == 1 and ends[0] + 1 < len(ctl) and all(word == PARK for _, word in ctl[ends[0] + 1:]),
            "UCTL must reach one SIMEND and park")
    end = ends[0]
    for name, trace in traces.items():
        require(len(trace) > end, f"{name}: trace ends before SIMEND C{end}")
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
    parser.add_argument("--caps", type=int, nargs=3, default=CAPS, metavar=("C0", "C1", "C2"),
                        help="expected signed int32 capacity for each of the three frames")
    args = parser.parse_args()
    if any(not -(1 << 31) <= cap < (1 << 31) for cap in args.caps):
        parser.error("capacities must fit signed int32")
    current = Path(__file__).resolve().parent
    if args.directory:
        root = args.directory.resolve()
        source = root if (root / (CASE + ".c")).is_file() else current
        log = root / "run/out/run_sim.log"
    else:
        root = next(p for p in current.parents if (p / "run_all.py").is_file())
        source = current
        log = Path(os.environ.get("PUT_CASE_LOG", root / "run/out/run_sim.log"))
    return root, source, log, tuple(args.caps)


def shared_reference(source, tmp, *inputs, extra=()):
    library = Path(tmp) / "reference.so"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DCASE_NO_MAIN", "-shared", "-fPIC",
                    *(str(source / name) for name in inputs), *extra, "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))


def c_answers(source, caps):
    with tempfile.TemporaryDirectory(prefix="codex_cw01_ref_") as tmp:
        api = shared_reference(source, tmp, CASE + ".c").NarcissusNumber
        api.argtypes = (ctypes.POINTER(ctypes.c_int32), ctypes.c_int32)
        api.restype = ctypes.c_int32
        results = []
        for cap in caps:
            output = (ctypes.c_int32 * 10)(*([C_GUARD] * 10))
            start = ctypes.cast(ctypes.byref(output, 4), ctypes.POINTER(ctypes.c_int32))
            total = api(start, cap)
            n = min(max(cap, 0), total)
            exact("clean C guards", [output[0], *output[n + 1:]], [C_GUARD] * (10 - n))
            results.append((list(output[1:n + 1]), total))
        return results


def medm_targets(trace, tick, unit):
    """Reconstruct the two input-load packets and the MAC/SUB target setup at frame entry."""
    start = next((i for i in range(tick - 1, max(-1, tick - 48), -1)
                  if trace[i][0] == 3), None)
    require(start is not None, f"M{unit}: missing frame entry before C{tick}")
    regs = [None] * 8
    mem = {}
    osel = None
    for _, w in trace[start:tick]:
        if not w >> 63:
            dst, value = w >> 32, w & MASK
            if dst in (5, 6):
                mem[dst] = value
            if dst == 13:
                osel = value
            continue
        prev = regs.copy()
        for lane in range(2):
            op = (w >> (36 + 6 * lane)) & 63
            a, b, c = ((w >> (9 * lane + shift)) & 7 for shift in (0, 3, 6))
            dest = (w >> (18 + 9 * lane)) & 7
            if dest != 7:
                require(op in (26, 1) and prev[a] is not None and prev[b] is not None
                        and (op != 26 or prev[c] is not None), f"M{unit}: invalid target arithmetic")
                regs[dest] = ((prev[a] * prev[b] + prev[c]) if op == 26 else prev[a] - prev[b]) & MASK
            side = (w >> (24 + 9 * lane)) & 7
            if side != 7:
                sel = (osel >> (4 * lane)) & 15 if osel is not None else None
                regs[side] = mem.get(sel) if sel in (5, 6) else None
    digits = (7, 8) if unit == 4 else (9,)
    exact(f"M{unit} initialized targets", regs[:len(digits)], [100 * i - i**3 for i in digits])


def heavy_targets(trace, tick, unit):
    """Follow the G3 multiply and G0 subtract path in the executed worker prologue."""
    first = next((i for i in range(tick - 1, max(-1, tick - 48), -1)
                  if trace[i][2] == 1), None)
    require(first is not None, f"H{unit}: missing target initialization")
    r = [0] * 32
    for _, _, _, w in trace[first:tick]:
        if not w >> 75:
            for reg in range(32):
                if (w >> (32 + reg)) & 1:
                    r[reg] = w & MASK
            continue
        old = r.copy()
        for a, shift in ((0, 0), (3, 9), (9, 27)):
            for side in (0, 1):
                sel = (w >> (shift + 3 * (1 - side))) & 7
                sources = (0, old[a + 1 - side], old[a + 2], old[28 + side],
                           old[30 + side], old[a + side])
                require(sel < len(sources), f"H{unit}: unsupported target input selector {sel}")
                r[a + side] = sources[sel]
        for h in range(28, 32):
            sel = (w >> (45 + 3 * (h - 28))) & 7
            if sel == 4:
                r[h] = old[2]
            elif sel == 7:
                r[h] = old[11 if h % 2 == 0 else 14]
            elif sel != 3:
                # CP counters/RX carry candidates, never the retained targets here.
                r[h] = 0
        g0, g3 = (w >> 6) & 7, (w >> 33) & 7
        require(g0 in (0, 1) and g3 in (0, 1, 2), f"H{unit}: unexpected target arithmetic")
        r[2] = (old[0] - old[1] if g0 == 1 else old[0] + old[1]) & MASK
        if g3 == 2:
            r[11] = (old[9] * old[10] + old[11]) & MASK
        else:
            r[11] = (old[9] - old[10] if g3 == 1 else old[9] + old[10]) & MASK
    a = 2 * unit - 1
    exact(f"H{unit} initialized targets", (r[1], r[4]), tuple(100*i - i**3 for i in (a, a+1)))


def check_frame_parallel_scan(pjk_frame, traces, frame):
    """Verify exact 100-beat II=1 p(j,k) multicast and genuine 9-lane evaluation (900 candidates/frame)."""
    require(len(pjk_frame) == BEATS_PER_FRAME, f"frame {frame}: missing p(j,k) beats")
    t0 = pjk_frame[0][0]
    exact(f"frame {frame} H0 DI0 II=1 timestamps",
          [t for t, _ in pjk_frame], list(range(t0, t0 + BEATS_PER_FRAME)))
    exact(f"frame {frame} H0 DI0 dynamic p(j,k) values",
          [v for _, v in pjk_frame], EXP_PJK)

    # Verify Heavy workers H1(i=1,2), H2(i=3,4), H3(i=5,6) execute 100 II=1 dual-lane scan ops (G0_SUB + G1_XOR)
    # and trigger LocalDRAM write (mwa!=0, mwd!=0) on the exact Armstrong indices!
    for u in (1, 2, 3):
        digits = (2*u - 1, 2*u)
        exp_hits = {(idx, 6 + lane) for idx, (_, p) in enumerate(pjk_frame)
                    for lane, i in enumerate(digits) if p == 100*i - i**3}
        tr = traces[f"upu{u}"]
        heavy_targets(tr, t0 + 5, u)
        actual_hits = set()
        for idx in range(BEATS_PER_FRAME):
            # Beat idx on DI0 at t0+idx -> RX0->r28 at t0+idx+3 -> r0/r3 at t0+idx+4 -> G0/G1 eval at t0+idx+5
            _, _, _, dp_w = tr[t0 + 5 + idx]
            require((dp_w >> 75) & 1, f"frame {frame} H{u} beat {idx}: scan cycle must be DP OPR")
            g0, g1 = (dp_w >> 6) & 7, (dp_w >> 15) & 7
            require(g0 == 1 and g1 == 3, f"frame {frame} H{u} beat {idx}: missing G0_SUB/G1_XOR scan")
            exact(f"H{u} sample and target selectors C{t0+5+idx}",
                  ((dp_w >> 45) & 7, dp_w & 63, (dp_w >> 9) & 63), (1, 3*8+5, 3*8+5))
            # Hit emit DP executes 3 cycles after G0/G1 eval (t0 + 8 + idx)
            _, _, _, emit_w = tr[t0 + 8 + idx]
            if (emit_w >> 75) & 1:
                mwa = (emit_w >> 57) & 7
                mwd = (emit_w >> 60) & 7
                if mwa != 0 or mwd != 0:
                    require(mwa == 4, f"frame {frame} H{u} beat {idx}: unexpected mwa={mwa}")
                    actual_hits.add((idx, mwd))
        exact(f"frame {frame} H{u} LocalDRAM hit writes", sorted(actual_hits), sorted(exp_hits))

    # Verify Medm M4 (i=7,8: dual ALU_USUB) and M5 (i=9: ALU_USUB + n_9 counter) execute 100 II=1 scan cycles
    for u, exp_f1 in ((4, 1), (5, 0)):  # f0=1 (ALU_USUB); f1=1 (ALU_USUB on M4), 0 (ALU_UADD on M5)
        tr = traces[f"upu{u}"]
        medm_targets(tr, t0 + 4, u)
        digits = (7, 8) if u == 4 else (9,)
        require(all(p != 100*i - i**3 for _, p in pjk_frame for i in digits),
                f"M{u}: high-hundred no-match invariant violated")
        for idx in range(BEATS_PER_FRAME):
            _, w = tr[t0 + 4 + idx]
            require((w >> 63) & 1, f"frame {frame} M{u} beat {idx}: scan cycle must be Medm OPR")
            f0, f1, rx0 = (w >> 36) & 63, (w >> 42) & 63, (w >> 24) & 7
            require(f0 == 1 and f1 == exp_f1 and rx0 == 2,
                    f"frame {frame} M{u} beat {idx}: unexpected scan op f0={f0} f1={f1} rx0={rx0}")
            inputs = tuple((w >> s) & 7 for s in (0, 3, 9, 12))
            exact(f"M{u} scan operand registers C{t0+4+idx}", inputs,
                  (2, 0, 2, 1) if u == 4 else (2, 0, 6, 1))


def verify(root, source, caps=CAPS):
    images, out = root / "run/in", root / "run/out"
    traces, end, ports = control_and_routes(images, out, ROUTES, (0, 1, 2, 3), {4: 0, 5: 0})

    # Verify clean UDM and Heavy LocalDRAM initial images (no preloaded candidate/cube/hit tables)
    wire_caps = [cap & MASK for cap in caps]
    exact("MB0 capacity descriptors", words(images / "udm_mb0_init.hex"), wire_caps + [0] * 1021)
    exact("MB2 zero init", words(images / "udm_mb2_init.hex"), [0] * 1024)
    for b in (1, *range(3, 16)):
        exact(f"UDM MB{b} zero init", words(images / f"udm_mb{b}_init.hex"), [0] * 1024)
    for u in range(8):
        exact(f"UPU{u} LocalDRAM zero init", words(images / f"upu{u}_dp_Dram_init.hex"), [0] * 1024)

    full, *expected = c_answers(source, (8, *caps))
    all_matches, _ = full
    exact("clean C full Armstrong list", full, ([153, 370, 371, 407], 4))

    reads, writes, data = ports[1], ports[10], ports[11]
    exact("all capacity MRA", [addr for _, addr in reads],
          [BASE0 + g for g in range(len(caps))])
    exact("paired write ticks", [t for t, _ in writes], [t for t, _ in data])
    exact("all p(j,k) multicast beats count", len(ports[0]), len(caps) * BEATS_PER_FRAME)

    expected_writes = []
    delays = []
    for f, (values, count) in enumerate(expected):
        pjk_frame = ports[0][f * BEATS_PER_FRAME:(f + 1) * BEATS_PER_FRAME]
        check_frame_parallel_scan(pjk_frame, traces, f)

        begin = reads[f][0]
        next_begin = reads[f + 1][0] if f + 1 < len(reads) else end

        # Verify ordered daisy-chain merge: H1(DI3) -> H2(DI5) -> H3(DI7) -> M5(DO11)
        di3_f = [v for t, v in ports[3] if begin < t < next_begin]
        di5_f = [v for t, v in ports[5] if begin < t < next_begin]
        di7_f = [v for t, v in ports[7] if begin < t < next_begin]
        exact(f"frame {f} H1->H2 (DI3) ordered stream", di3_f, [wire_caps[f], 153, 0])
        exact(f"frame {f} H2->H3 (DI5) ordered stream", di5_f, [wire_caps[f], *all_matches, 0])
        exact(f"frame {f} H3->M5 (DI7) ordered stream", di7_f, [wire_caps[f], *all_matches, 0])

        # Verify actual MWA1/MWD1 writes for frame f
        frame_wr = [(t, a, v) for (t, a), (_, v) in zip(writes, data) if begin < t < next_begin]
        offsets = [f * PAGE + 1 + i for i in range(len(values))] + [f * PAGE + 10]
        want_av = [(BASE2 + off, val) for off, val in zip(offsets, [*values, count])]
        exact(f"frame {f} MWA1/MWD1 (addr, val)", [(a, v) for _, a, v in frame_wr], want_av)
        merge_ticks = [t for t, _ in ports[7] if begin < t < next_begin]
        require(begin < pjk_frame[0][0] and pjk_frame[-1][0] + 5 < merge_ticks[0],
                f"frame {f}: scan outside its capacity/merge window")
        # M5 receives DI7 word directly, tests fused EOS/capacity and opens write window.
        # Permitted match pair lands at token+9; EOS count write lands at token+11.
        expected_ticks = [t + 9 for t in merge_ticks[1:1 + len(values)]] + [merge_ticks[-1] + 11]
        exact(f"frame {f} token-to-write timing", [t for t, _, _ in frame_wr], expected_ticks)
        expected_writes.extend(frame_wr)

        last_pair = frame_wr[-1][0]
        commit = last_pair + 1
        delay = commit - begin
        delays.append(delay)
        print(f"frame={f} cap={caps[f]} count={count} array_writes={len(values)} "
              f"first_MRA={begin} first_pjk={pjk_frame[0][0]} last_pjk={pjk_frame[-1][0]} "
              f"last_pair={last_pair} last_commit={commit} e2e={delay} II={NET_II:.4f}")

    exact("total actual writes across all frames", len(writes), len(expected_writes))
    exact("all capacity MRD", ports[20], [(t + 2, v) for (t, _), v in zip(reads, wire_caps)])
    last_commit = writes[-1][0] + 1
    last_park = max(
        1 + max(t for t, row in enumerate(traces[f"upu{core}"])
                if row[1] != (PARK_HEAVY if core < 4 else PARK))
        for core in range(6)
    )
    require(16 <= end - max(last_commit, last_park) <= 32,
            f"SIMEND C{end} must follow commit C{last_commit} and park C{last_park} by 16–32 cycles")
    print(f"last_commit=C{last_commit} last_park=C{last_park} SIMEND=C{end}")
    count = len(expected_writes)
    print(f"candidates={len(caps) * ITEMS}/{len(caps) * ITEMS} (3x100 multicast x 9 lanes) "
          f"write_bitmatch={count}/{count} extra_beats=0 missing_beats=0 SIMEND=1")
    return count, delays[0]


def main():
    root, source, log, caps = locations()
    run_binding(log, CASE)
    count, delay = verify(root, source, caps)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype           : int32")
    print("core            : Mixed/UPT0")
    print(f"alu count       : {ALU_COUNT} (4 Heavy + 2 Medm; 6 UPU cores: H0 p(j,k)+MRA, H1..H3 i=1..6, M4 i=7..8, M5 i=9+gate+writer)")
    print(f"input num       : {ITEMS}")
    print(f"net throughput  : {NET_II:.4f} cyc/candidate")
    print(f"per-alu ii      : {PER_ALU_II:.4f} alu*cyc/candidate")
    print(f"ii bound        : {NET_II:.4f} cyc/candidate (for this 9-lane mapping)")
    print(f"e2e delay       : {delay} cyc (cap MRA to count SRAM commit)")
    print(f"e2e throughput  : {delay / ITEMS:.4g} cyc/input")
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
