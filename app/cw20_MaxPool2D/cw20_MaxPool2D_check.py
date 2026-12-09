#!/usr/bin/env python3
"""Verify row-major MaxPool2D results and all active bank, reduction and write streams."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CASE = "cw20_MaxPool2D"
PAGE = 96
BASE0, BASE2 = 0x400, 0x1000
TILE_READ = 0x0C006C00
TILE_BANKS = (0, 1, 3, 4)
TILE_FIRST_WRITE = 20
GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF
PARK = 0x8A00FFFFFFFFFFFF
PARK_HEAVY = 0x81C00000
PARK_HEAVY_HOLD = 0x81800000
SIMEND = 0x1EF00000000
ACTIVE_HEAVY = (0, 1)
ROUTES = {26: 0, 27: 1, 28: 2, 8: 20, 2: 8}
TILE_ROUTES = {9: 21, 10: 23, 11: 24, 3: 10}
SHAPES = (
    (5, 5, 2, 2),
    (8, 8, 2, 2),
    (7, 7, 3, 2),
    (3, 5, 1, 2),
    (2, 4, 2, 1),
    (1, 5, 2, 1),
    (5, 1, 2, 1),
    (5, 5, 0, 1),
    (5, 5, 2, 0),
    (0, 5, 1, 2),
)
HAS_TILES = any(k == 2 and s >= 2 and min(h, w) >= 2 for h, w, k, s in SHAPES)
ACTIVE_MEDM = (4, 5) if HAS_TILES else (4,)
EXTRA_STREAMS = tuple(TILE_ROUTES.values()) if HAS_TILES else ()
if HAS_TILES:
    ROUTES.update(TILE_ROUTES)

DEFAULT = (
    -2147483648, -5, 3, -1, 2147483647,
    -10, -2, 7, 4, 2147483647,
    0, 11, -12, -8, 2147483647,
    -3, 6, -9, 2147483647, 2147483647,
    2147483647, 2147483647, 2147483647, 2147483647, 2147483647,
)


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def exact(label, got, want):
    if got == want:
        return
    if isinstance(got, int) and isinstance(want, int):
        raise ValueError(f"{label}: got {got!r}, expected {want!r}")
    for idx, (a, b) in enumerate(zip(got, want)):
        if a != b:
            raise ValueError(f"{label}[{idx}]: got {a!r}, expected {b!r}; counts {len(got)}/{len(want)}")
    raise ValueError(f"{label}: counts {len(got)}/{len(want)}")


def words(path):
    return [int(w, 16) for w in path.read_text(encoding="ascii").split()]


def signed32(v):
    return v if v < 0x80000000 else v - (1 << 32)


def handshakes(path, through):
    events = []
    header = None
    last = -1
    with path.open(encoding="ascii") as fh:
        for line in fh:
            if not line.strip():
                continue
            if line.startswith("#"):
                cols = line.lstrip("# ").lower().split()
                if cols in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]):
                    header = cols
                continue
            fields = line.split()
            require(header and len(fields) == 4, f"{path.name}: malformed row")
            row = dict(zip(header, fields))
            cyc = int(row["cyc"])
            require(cyc == last + 1 and row["vld"] in ("0", "1") and row["rdy"] in ("0", "1"),
                    f"{path.name}: bad cycle/vld/rdy at C{cyc}")
            last = cyc
            if row["vld"] == "1":
                require(row["rdy"] == "1", f"{path.name}: backpressure at C{cyc}")
                events.append((cyc, int(row["data"], 16)))
    require(last >= through, f"{path.name}: trace ended before SIMEND C{through}")
    return events


def read_inst_trace(path, image, used):
    trace = []
    with path.open(encoding="ascii") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            cyc_s, pc_s, word_s = line.split()
            cyc, pc, inst = int(cyc_s), int(pc_s), int(word_s, 16)
            require(cyc == len(trace) and 0 <= pc < used and inst == image[pc],
                    f"{path.name}: mismatch at C{cyc} pc={pc}")
            trace.append((pc, inst))
    require(trace, f"{path.name}: empty trace")
    return trace


def inspect_medm(image):
    require(len(image) == 1024, "Medm IRAM length != 1024")
    used = max((i + 1 for i, w in enumerate(image) if w), default=0)
    require(used > 0, "empty Medm IRAM")
    targets = set()
    for pc, w in enumerate(image[:used]):
        if not (w >> 63):
            continue
        cond, br0, br1 = (w >> 61) & 1, (w >> 59) & 3, (w >> 57) & 3
        val = (w >> 48) & 511
        if br0 == 2:
            targets.add(pc + val if cond else val)
        if cond and br1 == 2:
            targets.add(val)
    require(all(0 <= t < used for t in targets), f"Medm branch target out of bounds: {sorted(targets)}")
    return used, sorted(targets)


def read_heavy_trace(path, cp_img, dp_img):
    cp_used = max((i + 1 for i, w in enumerate(cp_img) if w), default=0)
    dp_used = max((i + 1 for i, w in enumerate(dp_img) if w), default=0)
    require(len(cp_img) == 1024 and len(dp_img) == 1024 and 0 < cp_used <= 1024 and 0 < dp_used <= 1024,
            f"{path.name}: invalid Heavy IRAM")
    for pc, word in enumerate(cp_img[:cp_used]):
        dppc = word & 0x3FF
        require(dppc < dp_used, f"{path.name}: CP[{pc}] references DP[{dppc}] >= {dp_used}")
        if word >> 31:
            val = (word >> 12) & 0x3FF
            m01 = (word >> 25) & 7
            m00 = (word >> 22) & 7
            if m00 == 0:
                require(val < cp_used, f"{path.name}: CP[{pc}] M00_ADDR {val} >= {cp_used}")
            if m01 == 0 and ((word >> 28) & 3) != 0:
                require(val < cp_used, f"{path.name}: CP[{pc}] M01_ADDR {val} >= {cp_used}")
    trace = []
    with path.open(encoding="ascii") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            cyc_s, cpc_s, cinst_s, dpc_s, dinst_s = line.split()
            cyc, cpc, cinst = int(cyc_s), int(cpc_s), int(cinst_s, 16)
            dpc, dinst = int(dpc_s), int(dinst_s, 16)
            require(cyc == len(trace) and 0 <= cpc < cp_used and cinst == cp_img[cpc]
                    and 0 <= dpc < dp_used and dinst == dp_img[dpc],
                    f"{path.name}: mismatch at C{cyc} cpc={cpc} dpc={dpc}")
            trace.append((cpc, cinst, dpc, dinst))
    require(trace, f"{path.name}: empty trace")
    cnt0_starts = cnt1_starts = ofg_execs = 0
    dp_execs = []
    for _, cinst, _, dinst in trace:
        dp_execs.append(dinst)
        if (cinst >> 31) == 0:
            addr = (cinst >> 26) & 0x1F
            val = (cinst >> 10) & 0xFFFF
            if addr == 0b01101 and (val & 1):
                cnt0_starts += 1
            if addr == 0b10000 and (val & 1):
                cnt1_starts += 1
        else:
            m10 = (cinst >> 28) & 3
            m00 = (cinst >> 22) & 7
            if m10 == 0 and m00 == 2:
                ofg_execs += 1
    return cp_used, dp_used, cnt0_starts, cnt1_starts, ofg_execs, dp_execs, trace


def x_fixture():
    data = [0xBAADF00D] * 1024
    for g, (h, w, _, _) in enumerate(SHAPES):
        if h <= 0 or w <= 0:
            continue
        n = h * w
        require(n <= PAGE - 2, f"frame {g}: input size {h}x{w}={n} exceeds page limit {PAGE - 2}")
        vals = []
        for i in range(n):
            if g == 0:
                x = DEFAULT[i] if i < len(DEFAULT) else 0
            elif g == 1 and i // w < 2 and i % w < 2:
                x = -(1 << 31)
            elif g == 1 and i == 63:
                x = (1 << 31) - 1
            else:
                x = (37 * i + 29 * g) % 101 - 120
            vals.append(x & MASK)
        start = g * PAGE + 1
        data[start:start + n] = vals
    return data


def clean_c_refs(source, x_data):
    with tempfile.TemporaryDirectory(prefix="codex_cw20_ref_") as tmp:
        so = Path(tmp) / "ref.so"
        subprocess.run(
            ["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-DCASE_NO_MAIN", "-shared", "-fPIC", str(source / f"{CASE}.c"), "-o", str(so)],
            check=True,
        )
        api = ctypes.CDLL(str(so)).MaxPool2D
        ptr = ctypes.POINTER(ctypes.c_int32)
        api.argtypes = (ptr, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ptr, ptr, ptr)
        api.restype = None
        raw = (ctypes.c_uint32 * 1024)(*x_data)
        out = []
        for g, (h, w, k, s) in enumerate(SHAPES):
            # The clean C API can write up to PAGE - 2 words (the input capacity).
            # Allow that many words plus guards on both sides, even for oversized assembly outputs.
            tgt = (ctypes.c_uint32 * PAGE)(*([GUARD] * PAGE))
            src = ctypes.cast(ctypes.byref(raw, 4 * (g * PAGE + 1)), ptr)
            dst = ctypes.cast(ctypes.byref(tgt, 4), ptr)
            oh, ow = ctypes.c_int32(-1), ctypes.c_int32(-1)
            api(src, h, w, k, s, dst, ctypes.byref(oh), ctypes.byref(ow))
            end = 1 + oh.value * ow.value
            require(oh.value >= 0 and ow.value >= 0 and 1 <= end < len(tgt),
                    f"clean C frame {g}: invalid output shape {oh.value}x{ow.value}")
            exact(f"clean C frame {g} guards", [tgt[0], *tgt[end:]], [GUARD] * (1 + len(tgt) - end))
            out.append((oh.value, ow.value, list(tgt[1:end])))
    return out


def locations():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    p.add_argument("--run-dir", type=Path, help="archive containing run/in and run/out")
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    target = args.run_dir or args.directory
    if target:
        root = target.resolve()
        source = root if (root / f"{CASE}.c").is_file() else here
        log = root / "run/out/run_sim.log"
    else:
        root = next(d for d in here.parents if (d / "run_all.py").is_file())
        source = here
        log = Path(os.environ.get("PUT_CASE_LOG", root / "run/out/run_sim.log"))
    return root, source, log


def check_run_binding(log):
    txt = log.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*" + CASE + r"\s*$", txt, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", txt, re.M),
            "case or upc_noVCD.vrl run identity mismatch")
    body = txt.split("======== [4/5] run_sim ========", 1)[-1].split("======== [5/5]", 1)[0]
    require(">> Simulation Start" in body and ">> Simulation End" in body
            and not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time|not found", body, re.I),
            "incomplete simulation or model diagnostic")


def packed_shape(k, s):
    return k == 2 and s >= 2


def packed_tiles(g, x_data, answer):
    _, w, _, s = SHAPES[g]
    oh, ow = answer[:2]
    for r in range(oh):
        for c in range(ow):
            i = PAGE * g + 1 + r * s * w + c * s
            yield (x_data[i], x_data[i + w], x_data[i + 1], x_data[i + w + 1])


def physical_inputs(x_data, outputs):
    banks = {bank: [0] * len(x_data) for bank in TILE_BANKS}
    banks[0] = x_data.copy()
    for g, ((_, _, k, s), (oh, ow, ys)) in enumerate(zip(SHAPES, outputs)):
        if not (oh and packed_shape(k, s)):
            continue
        start = PAGE * g + 1
        banks[0][start:start + PAGE - 1] = [0xBAADF00D] * (PAGE - 1)
        for idx, tile in enumerate(packed_tiles(g, x_data, (oh, ow, ys))):
            for bank, value in zip(TILE_BANKS, tile):
                banks[bank][start + idx] = value
    return banks


def expected_packed_streams(g, f_t0, x_data, answer, extra):
    oh, ow, ys = answer
    base = PAGE * g
    reads, rets, lefts, writes = [], [], [], []
    for idx, (tl, bl, tr, br) in enumerate(packed_tiles(g, x_data, answer)):
        addr_t = f_t0 + 3 + idx
        reads.append((addr_t, TILE_READ + base + 1 + idx))
        rets.append((addr_t + 2, tl))
        for di, value in ((21, bl), (23, tr), (24, br)):
            extra[di].append((addr_t + 2, value))
        left, right = max((tl, bl), key=signed32), max((tr, br), key=signed32)
        lefts.append((addr_t + 8, left))
        extra[10].append((addr_t + 8, right))
        value = max((left, right), key=signed32)
        exact(f"g{g} tile {idx}", value, ys[idx])
        writes.append((f_t0 + TILE_FIRST_WRITE + idx, BASE2 + base + 1 + idx, value))
    last = writes[-1][0]
    writes.extend(((last + 9, BASE2 + base + 94, oh), (last + 10, BASE2 + base + 95, ow)))
    return reads, rets, lefts, writes


def expected_frame_streams(g, f_t0, x_data, answer, extra):
    """Build exact expected MRA, MRD, DI8 (M4->H1), and (MWA, MWD) streams for frame g."""
    h, w, k, s = SHAPES[g]
    oh, ow, ys = answer
    base = g * PAGE
    reads, rets, di8, writes = [], [], [], []
    if oh == 0:
        require(ow == 0 and not ys, f"frame {g}: empty shape has non-empty outputs")
        # Empty frame: oh at T+4, ow at T+5 (body T=0 is f_t0)
        writes.append((f_t0 + 4, BASE2 + base + 94, 0))
        writes.append((f_t0 + 5, BASE2 + base + 95, 0))
        return reads, rets, di8, writes

    if packed_shape(k, s):
        return expected_packed_streams(g, f_t0, x_data, answer, extra)
    if k == 1:
        columns = range(0, s * ow, s)
    elif k == 3 and s == 2 and ow >= 2:
        columns = range(2 * ow + 1)
    elif k == 2 and s == 1:
        columns = range(ow + 1)
    else:
        raise ValueError(f"unsupported shape {(h, w, k, s)}")
    acols = len(columns)
    rlen = acols * k
    # 1. Exact column-strip MRA/MRD
    vals_2d = []
    idx_stream = 0
    for r in range(oh):
        row_cols = []
        for c in columns:
            col_vals = []
            for ki in range(k):
                addr = base + 1 + (r * s + ki) * w + c
                v = x_data[addr]
                cyc = f_t0 + 3 + idx_stream
                reads.append((cyc, BASE0 + addr))
                rets.append((cyc + 2, v))
                col_vals.append(v)
                idx_stream += 1
            row_cols.append(col_vals)
        vals_2d.append(row_cols)

    # 2. Exact DI8 intermediate stream (M4->H1) & exact MWA/MWD schedule
    if k == 1:
        for idx in range(oh * ow):
            r, c = idx // ow, idx % ow
            v = vals_2d[r][c][0]
            di8.append((f_t0 + 10 + idx, v))
            exact(f"g{g} k1 y[{r},{c}]", v, ys[idx])
            writes.append((f_t0 + 16 + idx, BASE2 + base + 1 + idx, v))
        last_y = f_t0 + 16 + oh * ow - 1
    elif k == 3 and s == 2:
        # DI8 emits m01 at u=3*c+3 -> T+7+u+2, C at u=3*c+5 -> T+7+u+2, Q at u=6*w+10 -> T+7+u+2
        di8_map = {}
        for r in range(oh):
            c_list = []
            for c in range(acols):
                a, b, d = vals_2d[r][c]
                m01 = max((a, b), key=signed32)
                cv = max((m01, d), key=signed32)
                c_list.append(cv)
                di8_map[f_t0 + 9 + r * rlen + 3 * c + 3] = m01
                di8_map[f_t0 + 9 + r * rlen + 3 * c + 5] = cv
            for w_idx in range(ow):
                qv = max((c_list[2 * w_idx], c_list[2 * w_idx + 1]), key=signed32)
                di8_map[f_t0 + 9 + r * rlen + 6 * w_idx + 10] = qv
                y_v = max((qv, c_list[2 * w_idx + 2]), key=signed32)
                idx = r * ow + w_idx
                exact(f"g{g} k3s2 y[{r},{w_idx}]", y_v, ys[idx])
                writes.append((f_t0 + r * rlen + 6 * w_idx + 29, BASE2 + base + 1 + idx, y_v))
        di8 = sorted(di8_map.items())
        last_y = f_t0 + (oh - 1) * rlen + 6 * (ow - 1) + 29
    elif k == 2:
        di8_map = {}
        flat_c = []
        for r in range(oh):
            for c in range(acols):
                cv = max(vals_2d[r][c], key=signed32)
                j = r * acols + c
                flat_c.append(cv)
                di8_map[f_t0 + 9 + 2 * j + 3] = cv
                if j >= 1:
                    di8_map[f_t0 + 9 + 2 * j + 6] = max((flat_c[j - 1], flat_c[j]), key=signed32)
            for c in range(ow):
                y_v = max((flat_c[r * acols + c], flat_c[r * acols + c + 1]), key=signed32)
                idx = r * ow + c
                exact(f"g{g} k2 horizontal merge y[{r},{c}]", y_v, ys[idx])
                writes.append((f_t0 + r * rlen + 2 * c + 23, BASE2 + base + 1 + idx, y_v))
        di8 = sorted(di8_map.items())
        last_y = f_t0 + (oh - 1) * rlen + 2 * (ow - 1) + 23
    else:
        raise ValueError(f"unsupported shape {(h, w, k, s)}")

    writes.append((last_y + 1, BASE2 + base + 94, oh))
    writes.append((last_y + 2, BASE2 + base + 95, ow))
    return reads, rets, di8, writes


def verify(root, source):
    images, out = root / "run/in", root / "run/out"
    # 1. UCTL & DSW
    uctl_img = words(images / "uctl_iram_init.hex")
    uctl_used, _ = inspect_medm(uctl_img)
    uctl_tr = read_inst_trace(out / "uctl_inst.log", uctl_img, uctl_used)
    simends = [i for i, (_, w) in enumerate(uctl_tr) if w == SIMEND]
    require(len(simends) == 1 and simends[0] + 1 < len(uctl_tr)
            and all(w == PARK for _, w in uctl_tr[simends[0] + 1:]),
            "UCTL must execute exactly one SIMEND and park")
    simend = simends[0]
    print(f"UCTL IRAM={uctl_used}/1024 SIMEND=C{simend}")

    dsw_img = words(images / "dsw_iram_init.hex")
    dsw_used, _ = inspect_medm(dsw_img)
    dsw_tr = read_inst_trace(out / "dsw_inst.log", dsw_img, dsw_used)
    encoded = sum((w & MASK) << (32 * i) for i, w in enumerate(dsw_img[:14]))
    exact("DSW static route", encoded, sum((di + 1) << (6 * do) for do, di in ROUTES.items()))
    require(all((w >> 32) == 16 + i for i, w in enumerate(dsw_img[:14]))
            and dsw_img[14] == PARK and all(pc == 14 for pc, _ in dsw_tr[14:]),
            "DSW must hold static route")
    print(f"DSW IRAM={dsw_used}/1024 static_routes={ROUTES}")

    # 2. H0, H1, M4 images & traces
    h0_cp = words(images / "upu0_cp_iram_init.hex")
    h0_dp = words(images / "upu0_dp_iram_init.hex")
    h0_cu, h0_du, h0_c0, h0_c1, h0_ofg, _, h0_tr = read_heavy_trace(out / "upu0_inst.log", h0_cp, h0_dp)
    print(f"H0 CP={h0_cu}/1024 DP={h0_du}/1024 CNT0_starts={h0_c0} OFG_execs={h0_ofg}")

    h1_cp = words(images / "upu1_cp_iram_init.hex")
    h1_dp = words(images / "upu1_dp_iram_init.hex")
    h1_cu, h1_du, h1_c0, h1_c1, h1_ofg, h1_dp_execs, h1_tr = read_heavy_trace(out / "upu1_inst.log", h1_cp, h1_dp)
    g4_imad_cnt = sum(1 for w in h1_dp_execs if (w >> 75) == 1 and ((w >> 42) & 7) == 2)
    g0_acc_cnt  = sum(1 for w in h1_dp_execs if (w >> 75) == 1 and ((w >> 6) & 7) == 2)
    g3_inc_cnt  = sum(1 for w in h1_dp_execs if (w >> 75) == 1 and ((w >> 33) & 7) == 3)
    print(f"H1 CP={h1_cu}/1024 DP={h1_du}/1024 CNT0_starts={h1_c0} CNT1_starts={h1_c1} OFG_execs={h1_ofg} G4_IMAD={g4_imad_cnt}")

    medm_traces = {}
    for core in ACTIVE_MEDM:
        img = words(images / f"upu{core}_cp_iram_init.hex")
        used, targets = inspect_medm(img)
        trace = read_inst_trace(out / f"upu{core}_inst.log", img, used)
        exact(f"M{core} WD_ALUC", [w & MASK for _, w in trace if (w >> 32) == 15], [0x200])
        loops = sum(1 for _, w in trace if (w >> 32) == 2 and (w & 1))
        require(loops >= 3, f"M{core} must use CNT0 hardware loops (got {loops})")
        medm_traces[core] = trace
        print(f"M{core} IRAM={used}/1024 direct_targets={targets} CNT0_starts={loops}")

    # 2b. Verify all 76 IRAM images across UPT0..3 (unused cores parked, unused DP/TPU zeroed)
    iram_count = 0
    for upt in range(4):
        pfx = "" if upt == 0 else f"upt{upt}_"
        for unit in (
            "uctl", "dsw", "tpu",
            *(f"upu{c}_cp" for c in range(8)),
            *(f"upu{c}_dp" for c in range(8)),
        ):
            name = pfx + unit
            img = words(images / f"{name}_iram_init.hex")
            require(len(img) == 1024, f"{name}: IRAM image must contain 1024 words")
            iram_count += 1
            if unit == "tpu":
                require(not any(img), f"{name}: unused TPU IRAM has active instructions")
            elif unit.endswith("_dp"):
                core = int(unit[3])
                if not (upt == 0 and core in ACTIVE_HEAVY):
                    require(not any(img), f"{name}: unused DP IRAM has active instructions")
            elif unit in ("uctl", "dsw"):
                if upt != 0:
                    require(img[0] == PARK and not any(img[1:]), f"{name}: not parked")
            else:
                core = int(unit[3])
                if core < 4:
                    if not (upt == 0 and core in ACTIVE_HEAVY):
                        require(img[0] == PARK_HEAVY and not any(img[1:]), f"{name}: Heavy not parked")
                elif not (upt == 0 and core in ACTIVE_MEDM):
                    require(img[0] == PARK and not any(img[1:]), f"{name}: Medm not parked")
    require(iram_count == 76, f"expected 76 IRAM images, checked {iram_count}")

    # 3. DSW port integrity & monitored DO mirror check
    ports = {di: handshakes(out / f"dsw_di{di}.log", simend) for di in set(ROUTES.values())}
    monitored = {0, 1, 4, 6, 26, 27, 28, 32, 38, 48, 49, 52, 55, 58}
    for do in ROUTES.keys() & monitored:
        di = ROUTES[do]
        exact(f"DSW DI{di}/DO{do}", handshakes(out / f"dsw_do{do}.log", simend), ports[di])

    # 4. Input/output bank init + clean C reference
    x_data = x_fixture()
    outputs = clean_c_refs(source, x_data)
    for bank, data in physical_inputs(x_data, outputs).items():
        exact(f"UDM MB{bank} input fixture", words(images / f"udm_mb{bank}_init.hex"), data)
    exact("UDM MB2 zero prefill", words(images / "udm_mb2_init.hex"), [0] * 1024)
    for g, (oh, ow, _) in enumerate(outputs):
        require(oh * ow <= PAGE - 4, f"frame {g}: output size {oh}x{ow} exceeds page limit {PAGE - 4}")

    ofg_branches = ofg_rows = acc_ops = ow_ops = packed_row_updates = 0
    h0_loop_floor = 1  # Startup delay uses CNT0 even for an all-empty batch.
    for (_, _, k, s), (oh, ow, _) in zip(SHAPES, outputs):
        if oh == 0:
            # Reset before and inside the empty-frame subroutine, then preserve ow on the oh write.
            acc_ops += 2
            ow_ops += 3
            continue
        ow_ops += 1  # Preserve ow on the oh write.
        if packed_shape(k, s):
            packed_row_updates += oh - 1
            ow_ops += ow + 1  # Two priming increments replace the original one during shape send.
        elif k == 3 and s == 2:
            h0_loop_floor += ow >= 2
            ofg_rows += oh
            # The final window takes the separate row-end path.
            ofg_branches += oh * (ow - 1)
            ow_ops += oh * ow
        else:
            acc_ops += oh
            ow_ops += ow  # Pass-through frames count ow on the first row.
    require(h0_c0 >= h0_loop_floor, f"H0 expected at least {h0_loop_floor} CNT0 starts, found {h0_c0}")
    exact("H1 shared OFG branch executions", h1_ofg, ofg_branches)
    exact("H1 G4 IMAD row increments", g4_imad_cnt, ofg_rows)
    exact("H1 G0 ACC row counting and empty-frame resets", g0_acc_cnt, acc_ops)
    exact("H1 G3 R11ADD column counting and shape writes", g3_inc_cnt, ow_ops)
    mac_ops = sum(1 for w in h1_dp_execs if (w >> 75) == 1 and ((w >> 33) & 7) == 2)
    exact("H1 packed row updates after the first row", mac_ops, packed_row_updates)

    # 5. Anchor frame 0 body T=0 from observed first MRA (DI0[0] == T0 + 3) or empty oh write (DI1[0] == T0 + 4)
    mra, mwa, mwd, mrd, di8 = ports[0], ports[1], ports[2], ports[20], ports[8]
    require(len(mwa) >= 2 * len(SHAPES) and (outputs[0][0] == 0 or mra), "too few MRA/MWA transactions")
    f_t0 = (mra[0][0] - 3) if outputs[0][0] > 0 else (mwa[0][0] - 4)

    exp_reads, exp_rets, exp_di8, exp_writes = [], [], [], []
    extra = {di: [] for di in EXTRA_STREAMS}
    total_input_words = 0
    g0_rep = None
    first_biz_mra = None
    last_biz_commit = None

    for g, (ans, (h, w, k, s)) in enumerate(zip(outputs, SHAPES)):
        oh, ow, ys = ans
        r_g, ret_g, d8_g, wr_g = expected_frame_streams(g, f_t0, x_data, ans, extra)
        raw_words = len(r_g) * (4 if packed_shape(k, s) else 1)
        total_input_words += raw_words
        exp_reads += r_g
        exp_rets += ret_g
        exp_di8 += d8_g
        exp_writes += wr_g

        if oh:
            fm = r_g[0][0]
            yt = [t for t, _, _ in wr_g[:oh * ow]]
            oh_t, ow_t = wr_g[-2][0], wr_g[-1][0]
            commit = ow_t + 1
            e2e = commit - fm
            if first_biz_mra is None:
                first_biz_mra = fm
            last_biz_commit = commit
            in_row = sorted({yt[r * ow + c + 1] - yt[r * ow + c] for r in range(oh) for c in range(ow - 1)})
            row_b = sorted({yt[(r + 1) * ow] - yt[r * ow + ow - 1] for r in range(oh - 1)})
            if g == 0:
                g0_ii = in_row[0] if len(in_row) == 1 else (row_b[0] if not in_row and len(row_b) == 1 else None)
                g0_rep = (oh, ow, e2e, g0_ii)
            print(f"frame={g} h={h} w={w} k={k} s={s} oh={oh} ow={ow} reads={raw_words} requests={len(r_g)} "
                  f"first_MRA={fm} last_y_commit={yt[-1]+1} shape_pair={oh_t}/{ow_t} "
                  f"last_commit={commit} e2e={e2e} window_II={in_row if in_row else 'NA'} "
                  f"row_boundary={row_b if row_b else 'NA'}")
        else:
            oh_t, ow_t = wr_g[0][0], wr_g[1][0]
            last_biz_commit = ow_t + 1
            print(f"frame={g} h={h} w={w} k={k} s={s} oh=0 ow=0 reads=0 "
                  f"first_MRA=NA last_y_commit=NA shape_pair={oh_t}/{ow_t} last_commit={ow_t+1}")

        # Advance f_t0 to next frame body T=0
        r_cnt = len(r_g)
        if oh == 0:
            body_len = 5
        elif packed_shape(k, s):
            body_len = r_cnt + TILE_FIRST_WRITE + 7
        elif k == 1:
            body_len = r_cnt + 17
        elif k == 3 and s == 2:
            body_len = r_cnt + 23
        else:
            body_len = r_cnt + 22
        if g + 1 < len(SHAPES):
            nh, nw, nk, ns = SHAPES[g + 1]
            next_oh = 0 if (nk <= 0 or ns <= 0 or nh < nk or nw < nk) else 1 + (nh - nk) // ns
            next_setup = 5 if next_oh == 0 else 13
            f_t0 += body_len + next_setup

    # 6. Exact transaction checks
    exact("all x read cycles and exact 2-D coordinates", mra, exp_reads)
    exact("MRD raw inputs on DI20", mrd, exp_rets)
    for di, stream in extra.items():
        exact(f"packed DI{di} stream", ports[di], stream)
    exact("M4->H1 intermediate stream (DI8)", di8, exp_di8)
    exact("MWA/MWD pairing cycles", [t for t, _ in mwa], [t for t, _ in mwd])
    exact("all y/oh/ow writes including zero windows",
          [(t, a, v) for (t, a), (_, v) in zip(mwa, mwd)], exp_writes)
    park_cycles = []
    traces = [("H0", h0_tr, PARK_HEAVY_HOLD), ("H1", h1_tr, PARK_HEAVY_HOLD)]
    traces.extend((f"M{core}", trace, PARK) for core, trace in medm_traces.items())
    for name, trace, park_word in traces:
        require(len(trace) > simend and trace[-1][1] == park_word, f"{name}: incomplete final park")
        park_cycles.append(1 + max((t for t, row in enumerate(trace) if row != trace[-1]), default=-1))
    last_park = max(park_cycles)
    quiet = simend - max(last_biz_commit, last_park)
    require(16 <= quiet <= 32,
            f"SIMEND C{simend}: final commit C{last_biz_commit}, final core park C{last_park}, quiet {quiet} cycles")

    total_writes = len(exp_writes)
    if first_biz_mra is not None:
        print(f"whole first_MRA={first_biz_mra} last_commit={last_biz_commit} "
              f"e2e={last_biz_commit - first_biz_mra} total_reads={total_input_words} total_requests={len(exp_reads)} di8_beats={len(exp_di8)}")
    else:
        print(f"whole first_MRA=NA last_commit={last_biz_commit} "
              f"total_reads=0 di8_beats=0")
    print(f"write_bitmatch={total_writes}/{total_writes} extra_beats=0 missing_beats=0 stalled_business_beats=0 "
          f"SIMEND=1 last_commit=C{last_biz_commit} last_park=C{last_park} quiet_cycles={quiet}")
    return total_writes, g0_rep


def main():
    root, source, log = locations()
    check_run_binding(log)
    count, rep = verify(root, source)
    if rep is not None:
        h, w, k, s = SHAPES[0]
        oh, ow, delay, ii = rep
        out_cnt = oh * ow
        print(f"=== PERFORMANCE ({h}x{w}, k={k}, s={s} -> {oh}x{ow} / UPT0) ===")
        print("dtype           : int32")
        print("core            : Mixed/UPT0")
        alus = len(ACTIVE_HEAVY) + 2 * len(ACTIVE_MEDM)
        print(f"alu count       : {alus} (H0/H1 and M4/M5 in the installed image)")
        print(f"input num       : {out_cnt}")
        if ii is not None:
            print(f"net throughput  : {ii} cyc/result")
            print(f"per-alu ii      : {ii * alus:.4g} alu*cyc/result")
            print(f"ii bound        : {ii} cyc/window")
        print(f"e2e delay       : {delay} cyc (first x MRA through ow commit)")
        print(f"e2e throughput  : {delay / out_cnt:.4g} cyc/result")
    print("=== SUMMARY ===")
    print(f"bit_match       : {count}")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as err:
        print(f"ERROR: {err}")
        print("RESULT          : FAIL")
        sys.exit(1)
