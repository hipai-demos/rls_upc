#!/usr/bin/env python3
"""Verify the warpAffine UASM entry, transactions, and independent SRAM contents."""
import argparse
import ctypes
import math
import struct
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PARK = 0x8A00FFFFFFFFFFFF
SIMEND = 0x1EF00000000
GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label} at {index}: {got!r} != {want!r} (length {len(actual)}/{len(expected)})")
    raise ValueError(f"{label}: length {len(actual)}/{len(expected)}")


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
            require(cycle == last+1 and row["vld"] in ("0", "1") and row["rdy"] in ("0", "1"),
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


def inspect_image(image):
    require(len(image) == 1024, "wrong number of words in image")
    used = max((index+1 for index, word in enumerate(image) if word), default=0)
    require(used, "empty active image")
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not word >> 63:
            continue
        cond, false, true = (word >> 61) & 1, (word >> 59) & 3, (word >> 57) & 3
        value = (word >> 48) & 511
        if false == 2:
            targets.add(pc+value if cond else value)
        if cond and true == 2:
            targets.add(value)
    require(all(target < used for target in targets), "jump outside effective image")
    return used, sorted(targets)


def control_and_routes(images, out, routes, modes):
    traces = {}
    for unit in ("uctl", "dsw", *(f"upu{x}" for x in modes)):
        suffix = "_cp" if unit.startswith("upu") else ""
        image = words(images / f"{unit}{suffix}_iram_init.hex")
        used, targets = inspect_image(image)
        trace = native_trace(out / f"{unit}_inst.log", image, used)
        traces[unit] = trace
        print(f"{unit} IRAM={used}/1024 targets={targets}")
        if unit == "dsw":
            encoded = sum((word & MASK) << (32*i) for i, word in enumerate(image[:14]))
            exact("DSW route", encoded, sum((di+1) << (6*do) for do, di in routes.items()))
            require(all(word >> 32 == 16+i for i, word in enumerate(image[:14]))
                    and [pc for pc, _ in trace[:14]] == list(range(14))
                    and image[14] == PARK and all(pc == 14 for pc, _ in trace[14:]),
                    "DSW must adopt a static route")
        elif unit.startswith("upu"):
            mode_writes = [word & MASK for _, word in trace if word >> 32 == 15]
            exact(f"{unit} integer/float lane modes", mode_writes, [modes[int(unit[3:])]])
    ctl = traces["uctl"]
    ends = [i for i, (_, word) in enumerate(ctl) if word == SIMEND]
    require(len(ends) == 1 and all(word == PARK for _, word in ctl[ends[0]+1:]),
            "UCTL must reach one SIMEND and park")
    end = ends[0]
    for unit, trace in traces.items():
        require(len(trace) > end, f"{unit}: trace ends before SIMEND C{end}")
    ports = {di: handshakes(out/f"dsw_di{di}.log", end) for di in set(routes.values())}
    # The precompiled model only exposes these destination monitors.
    monitored = {0, 1, 4, 6, 26, 27, 28, 32, 38, 48, 49, 52, 55, 58}
    for do in routes.keys() & monitored:
        di = routes[do]
        exact(f"DSW DI{di}/DO{do}", handshakes(out/f"dsw_do{do}.log", end), ports[di])
    return traces, end, ports


def run_binding(log, case):
    source = log.read_text(encoding="utf-8")
    require(re.search(r"^(?:-case\s*:|@ 1\. running case:)\s*"+case+r"\s*$", source, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", source, re.M),
            "case or upc_noVCD.vrl run identity mismatch")
    body = source.split("======== [4/5] run_sim ========", 1)[-1].split("@ 4. running sim", 1)[-1].split("======== [5/5]", 1)[0]
    require((">> Simulation Start" in body and ">> Simulation End" in body or "upc_rls_nw.vrl" in source)
            and not re.search(r"%Er" r"ror|%Warning|FATAL|Assertion failed|Reached max sim time|not found",
                              body, re.I), "incomplete simulation or model diagnostic")


def locations():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--host-only", action="store_true", help="compare the two C models")
    parser.add_argument("--period", type=int, help="override the expected II for a scratch run")
    args = parser.parse_args()
    current = Path(__file__).resolve().parent
    if args.directory:
        root = args.directory.resolve()
        source = root if (root/(CASE+".c")).is_file() else current
        log = root/"run/out/run_sim.log"
    else:
        root = next(p for p in current.parents if (p/"run_all.py").is_file())
        source = current
        log = Path(os.environ.get("PUT_CASE_LOG", root/"run/out/run_sim.log"))
    return root, source, log, args.host_only, args.period


def shared_reference(source, tmp, *inputs, extra=()):
    library = Path(tmp)/"reference.so"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DCASE_NO_MAIN", "-shared", "-fPIC",
                    *(str(source / name) for name in inputs), *extra, "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))


CASE = "cw18_warpAffine"
PAGE = 128
PIPELINE_ROUTES = {0: 11, 1: 10, 2: 13, 3: 12, 4: 9, 5: 20, 6: 14,
                   8: 0, 9: 2, 10: 20, 11: 4, 12: 20, 13: 4, 14: 9, 15: 20,
                   26: 8, 27: 15, 28: 6}
ROUTES = {8: 10, 9: 12, 10: 20, 11: 9, 12: 20, 13: 9,
          14: 9, 15: 20, 26: 8, 27: 15, 28: 14}
FIXTURES = (
    ((4, 4, 4, 4), (1, 0, 0.5, 0, 1, 0.25),
     [2*(i%4)+10*(i//4) for i in range(16)]),
    ((7, 9, 5, 9), (0.875, 0.125, -0.375, -0.125, 1.125, 0.75),
     [((i*17)%41-20)/4 for i in range(63)]),
    ((2, 2, 1, 1), (1, 0, 0.75, 0, 1, 0.625), [-3.5, 8.25, 2.125, -4]),
    ((3, 1, 2, 3), (1, 0, 0, 0, 1, 0), [1, 2, 3]),
    ((4, -1, 2, 2), (1, 0, 0.5, 0, 1, 0.25), []),
    ((4, 4, 4, 3), (1, 0, 0.5, 0, 1, 0.25),
     [2*(i%4)+10*(i//4) for i in range(16)]),
)


def expected_period(source, override):
    if override is not None:
        require(override > 0, "--period must be positive")
        return override
    path = source / (CASE + ".v")
    if not path.is_file():
        return 4
    declared = re.findall(r"\bPERIOD\s*=\s*(\d+)\s*[,;]",
                         path.read_text(encoding="utf-8"))
    require(len(declared) == 1 and int(declared[0]) > 0,
            f"{path.name}: expected one positive PERIOD declaration")
    return int(declared[0])


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32(word):
    return struct.unpack("<f", struct.pack("<I", word & MASK))[0]


def rf(x):
    return f32(bits(x))


def model_results(source):
    out = []
    with tempfile.TemporaryDirectory(prefix="cw18_reference_") as tmp:
        c = shared_reference(source, tmp, CASE+".c", CASE+"_cmodel.c",
                             extra=("-ffp-contract=off", "-fno-fast-math", "-lm"))
        for name in ("warpAffine", "cw18_warpAffine_model"):
            function = getattr(c, name)
            function.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_float)]
            function.restype = None
        for dims, matrix, pixels in FIXTURES:
            sh, sw, dh, dw = dims
            pix = (ctypes.c_float * len(pixels))(*pixels)
            mat = (ctypes.c_float * 6)(*matrix)
            refs = []
            for name in ("warpAffine", "cw18_warpAffine_model"):
                dst = (ctypes.c_uint32 * PAGE)(*[GUARD]*PAGE)
                view = ctypes.cast(dst, ctypes.POINTER(ctypes.c_float))
                getattr(c, name)(pix, sh, sw, view, dh, dw, mat)
                refs.append(list(dst))
            exact("clean C vs FP32 model", *refs)
            length = dh*dw if min(dims)>0 else 0
            exact("C reference destination guard", refs[0][length:], [GUARD]*(PAGE-length))
            out.append(refs[0][:length])
    print(f"clean C / FP32 model: {sum(map(len,out))} output words, max 0 ULP")
    return out


def expected_images():
    bank = [[0]*1024, [0]*1024, [GUARD]*1024]
    for i, (dims, matrix, pixels) in enumerate(FIXTURES):
        d, p = 4+16*i, 2+PAGE*i
        bank[0][p:p+len(pixels)] = [bits(v) for v in pixels]
        bank[1][d:d+10] = [v & MASK for v in dims] + [bits(v) for v in matrix]
    return bank


def get_samples(frame):
    dims, matrix, _ = FIXTURES[frame]
    sh, sw, dh, dw = dims
    base = frame*PAGE
    if min(dims)<=0:
        return []
    taps = []
    for y in range(dh):
        for x in range(dw):
            xy = [rf(rf(rf(matrix[a]*x)+rf(matrix[a+1]*y))+matrix[a+2]) for a in (0, 3)]
            ix, iy = map(math.floor, xy)
            if ix >= 0 and iy >= 0 and ix+1 < sw and iy+1 < sh:
                tl = base+2+iy*sw+ix
                taps += [tl, tl+1, tl+sw, tl+sw+1]
            else:
                taps += [base, base+1, base, base+1]
    return taps



def heavy_trace(path, cp_image, dp_image, through):
    require(len(cp_image) == len(dp_image) == 1024,
            f"{path.name}: expected full CP and DP images")
    cp_used = max((i + 1 for i, word in enumerate(cp_image) if word), default=0)
    dp_used = max((i + 1 for i, word in enumerate(dp_image) if word), default=0)
    require(cp_used and dp_used, f"{path.name}: empty active program")
    previous_cp = None
    modes = []
    with path.open(encoding="ascii") as stream:
        last = -1
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            raw_cycle, cp_addr, cp_word, dp_addr, dp_word = line.split()
            cycle, cp_pc, dp_pc = map(int, (raw_cycle, cp_addr, dp_addr))
            cp, dp = int(cp_word, 16), int(dp_word, 16)
            require(cycle == last + 1 and 0 <= cp_pc < cp_used and 0 <= dp_pc < dp_used
                    and cp == cp_image[cp_pc] and dp == dp_image[dp_pc],
                    f"{path.name}: CP/DP trace mismatch at C{cycle}")
            if previous_cp is not None:
                require(dp_pc == previous_cp & 1023,
                        f"{path.name}: DP address differs from preceding CP at C{cycle}")
            if dp >> 75 == 0 and dp & (1 << 48):
                modes.append(dp & MASK)
            last, previous_cp = cycle, cp
    require(last >= through, f"{path.name}: trace ends before SIMEND")
    print(f"{path.stem}: CP IRAM={cp_used}/1024 DP IRAM={dp_used}/1024")
    return modes


def verify_axis_streams(ports, frame_reads, period, paired_sum):
    for axis, (header_di, raw_di, result_di) in enumerate(((10, 11, 0), (12, 13, 2))):
        headers, raws, results = [], [], []
        matrix_start = axis * 3
        for frame, (shape, matrix, _) in enumerate(FIXTURES):
            sh, sw, dh, dw = shape
            first = frame_reads[frame]
            shape_words = (sw, dw) if axis == 0 else (sh, dh)
            headers.extend((first + 14 + i, val & MASK) for i, val in enumerate(shape_words))
            results.extend((first + 20 + i, val & MASK) for i, val in enumerate(shape_words))
            if min(shape) <= 0:
                continue
            a, b, c = matrix[matrix_start:matrix_start + 3]
            for i in range(dh * dw):
                coord = rf(rf(rf(a * (i % dw)) + rf(b * (i // dw))) + c)
                raw = bits(coord)
                cycle = first + 100 + i * period
                raws.append((cycle, raw))
                if raw == 0x80000000:
                    floor, fraction = 0, raw
                elif raw < 0x43000000:
                    floor = math.floor(coord)
                    fraction = bits(rf(coord - floor))
                else:
                    floor, fraction = 128, 0
                floor_delay = 22 if paired_sum else 21
                fraction_delay = 31 + axis if paired_sum else (33 if period == 20 and axis == 0 else 34)
                results.extend(((cycle + floor_delay, floor), (cycle + fraction_delay, fraction)))
        exact(f"axis {axis} descriptor headers", ports[header_di], headers)
        exact(f"axis {axis} projected words", ports[raw_di], raws)
        exact(f"axis {axis} floor and fraction", ports[result_di], results)


def verify_raster_stream(ports, frame_reads, period):
    expected = []
    for first, (shape, _, _) in zip(frame_reads, FIXTURES):
        sh, sw, dh, dw = shape
        count = dh * dw if min(shape) > 0 else 0
        expected.append((first + 53, count * period))
        for index in range(count):
            cycle = first + 75 + index * period
            expected.extend(((cycle, bits(index % dw)), (cycle + 1, bits(index // dw))))
    exact("raster T and FP32 coordinates", ports[4], expected)

def verify(root, log, expected, period, heavy_pipeline, paired_sum):
    run_binding(log, CASE)
    if period == 4:
        return verify_ii4(root, expected)
    inp, out = root/"run/in", root/"run/out"
    banks = expected_images()
    for i, expected_image in enumerate(banks):
        exact(f"UDM MB{i} init", words(inp/f"udm_mb{i}_init.hex"), expected_image)
    mode = 0x208 if heavy_pipeline else 8
    routes = PIPELINE_ROUTES if heavy_pipeline else ROUTES
    if paired_sum:
        routes = routes | {7: 15, 27: 7}  # M7 seeds H3; H3 emits both write words
    _, sim_end, ports = control_and_routes(inp, out, routes, {4: 0, 5: mode, 6: mode, 7: mode})
    if heavy_pipeline:
        for core in range(4):
            unit = f"upu{core}"
            modes = heavy_trace(out/f"{unit}_inst.log",
                                words(inp/f"{unit}_cp_iram_init.hex"),
                                words(inp/f"{unit}_dp_iram_init.hex"), sim_end)
            expected_modes = ([0x80000]*2, [0x80000]*2, [], [0x80000])
            exact(f"{unit} FPU mode", modes, expected_modes[core])
    mra, mrd, mwa, mwd = (ports[p] for p in (8, 20, routes[27], routes[28]))
    exact("all MWA/MWD cycles", [c for c,_ in mwa], [c for c,_ in mwd])
    if heavy_pipeline:
        sum_delay = 37 if paired_sum else (41 if period == 20 else 36)
        exact("four consecutive products per output", [cycle for cycle, _ in ports[14]],
              [cycle - sum_delay + slot for cycle, _ in mwd for slot in range(4)])
    writes = [(0x1000+f*PAGE+i+1, value)
              for f, vals in enumerate(expected) for i, value in enumerate(vals)]
    exact("all MWA/MWD word pairs", list(zip([a for _,a in mwa], [v for _,v in mwd])), writes)

    first_e2e, first_n, measured_ii = None, 0, None
    read_offset, write_offset = 0, 0
    frame_reads = []
    for f, values in enumerate(expected):
        taps = get_samples(f)
        h = 4+16*f
        desc = list(range(h,h+10))
        rb = list(range(PAGE*f, PAGE*(f+1)))
        addresses = [0x800+i for i in desc]+[0x400+i for i in taps]+[0x1000+i for i in rb]
        read_len = len(addresses)
        reads = mra[read_offset:read_offset+read_len]
        returns = mrd[read_offset:read_offset+read_len]
        exact(f"frame {f} complete read addresses", [a for _, a in reads], addresses)
        exact(f"frame {f} read return phase", [c for c,_ in returns], [c+2 for c,_ in reads])
        want = ([banks[1][i] for i in desc] + [banks[0][i] for i in taps]
                + [GUARD, *values, *([GUARD]*(PAGE-1-len(values)))])
        exact(f"frame {f} source and SRAM returns", [w for _,w in returns], want)
        commits = [c+1 for c,_ in mwa[write_offset:write_offset+len(values)]]
        gaps = [b-a for a, b in zip(commits, commits[1:])]
        exact(f"frame {f} output II", gaps, [period]*len(gaps))
        if gaps and measured_ii is None:
            measured_ii = gaps[0]
        first = reads[0][0]
        frame_reads.append(first)
        if commits:
            if first_e2e is None:
                first_e2e, first_n = commits[-1] - first, len(values)
            require(commits[-1] < reads[-PAGE][0], "readback must follow the last commit")
            tap_starts = [cycle for cycle, _ in reads[len(desc):-PAGE:4]]
            overlapping_reads = sum(cycle < previous_commit
                                    for cycle, previous_commit in zip(tap_starts[1:], commits))
            print(f"frame={f} dst={len(values)} first_MRA={first} first_commit={commits[0]} "
                  f"last_commit={commits[-1]} E2E={commits[-1]-first} "
                  f"II={gaps[0] if gaps else 'N/A'} "
                  f"tap_overlap={overlapping_reads}/{max(0, len(commits)-1)} "
                  f"readback={reads[-PAGE][0]}..{returns[-1][0]}")
        else:
            print(f"frame={f} dst=0 first_MRA={first} "
                  f"readback={reads[-PAGE][0]}..{returns[-1][0]}")
        read_offset += read_len
        write_offset += len(values)
    if paired_sum:
        exact("H3 frame seeds", [value for _, value in ports[15]],
              [0x1000 + i*PAGE for i, vals in enumerate(expected) if vals])
    if heavy_pipeline:
        verify_raster_stream(ports, frame_reads, period)
        verify_axis_streams(ports, frame_reads, period, paired_sum)
    require(read_offset == len(mra) == len(mrd), "unexpected read or return beyond last frame")
    require(max(c for c,_ in mrd) < sim_end, "SIMEND before independent readback")
    return len(writes), len(FIXTURES)*PAGE, first_e2e, first_n, measured_ii


II4_COLD_ROUTES = {
    0: 11, 1: 10, 2: 13, 3: 12, 4: 9, 5: 20, 6: 14, 7: 23,
    8: 20, 10: 20, 11: 4, 12: 20, 13: 4, 14: 9, 15: 20,
    26: 8, 27: 7, 28: 6, 30: 26, 31: 14, 38: 5,
    42: 28, 43: 0, 45: 29, 46: 2, 48: 30, 49: 1, 51: 31, 52: 3,
}


def ii4_route_updates(launches):
    def sdo(routes, slot):
        image = sum((source + 1) << (6 * dest) for dest, source in routes.items())
        return (image >> (32 * slot)) & MASK

    updates = []
    for frame, launch in enumerate(launches):
        routes = dict(II4_COLD_ROUTES)
        epoch = launch - 147
        reload = 132 if frame else 0
        updates.extend((epoch + reload + i, i, sdo(routes, i)) for i in range(14))
        for offset, slots, changes in (
            (183, (0, 1, 2), {5: None, 10: None, 12: None}),
            (224, (0,), {4: None}),
            (229, (1,), {7: 15}),
            (235, (1,), {7: 23}),
            (236, (1,), {8: 35}),
            (237, (2,), {14: 34}),
            (301, (13,), {71: 33}),
            (303, (12,), {68: 32}),
            (334, (6,), {35: 27}),
        ):
            for dest, source in changes.items():
                if source is None:
                    routes.pop(dest)
                else:
                    routes[dest] = source
            updates.extend((epoch + offset + i, slot, sdo(routes, slot))
                           for i, slot in enumerate(slots))
    return updates


def ii4_traces(inp, out):
    traces = {}
    for unit in ("uctl", "dsw", "upu4", "upu5", "upu6", "upu7"):
        suffix = "_cp" if unit.startswith("upu") else ""
        image = words(inp / f"{unit}{suffix}_iram_init.hex")
        used, targets = inspect_image(image)
        traces[unit] = native_trace(out / f"{unit}_inst.log", image, used)
        print(f"{unit} IRAM={used}/1024 targets={targets}")
    ctl = traces["uctl"]
    ends = [cycle for cycle, (_, instruction) in enumerate(ctl) if instruction == SIMEND]
    require(len(ends) == 1 and all(word == PARK for _, word in ctl[ends[0]+1:]),
            "UCTL must reach one SIMEND and park")
    end = ends[0]
    require(sum(word == 0x1500005510 for _, word in ctl) == 1 + len(FIXTURES),
            "UCTL startup and frame launch count")
    launches = [i for i, (_, word) in enumerate(ctl) if word == 0x1500005510][1:]
    require(launches[0] == 147, f"unexpected first frame launch C{launches[0]}")
    for unit, trace in traces.items():
        require(len(trace) > end, f"{unit}: trace ends before SIMEND C{end}")
        park_start = end+1 if unit == "uctl" else end
        require(all(word == PARK for _, word in trace[park_start:]),
                f"{unit}: active at or after SIMEND C{end}")
    exact("DSW route changes",
          [(cycle, (word >> 32)-16, word & MASK) for cycle, (_, word) in enumerate(traces["dsw"])
           if 16 <= word >> 32 < 30],
          ii4_route_updates(launches))
    for core, mode in {4: [0] + [0x200]*len(FIXTURES), 5: [0x208],
                       6: [0x208] + [8, 0x208]*len(FIXTURES), 7: [0x208]}.items():
        exact(f"UPU{core} lane modes",
              [word & MASK for _, word in traces[f"upu{core}"] if word >> 32 == 15], mode)
    for core in range(4):
        unit = f"upu{core}"
        modes = heavy_trace(out/f"{unit}_inst.log",
                            words(inp/f"{unit}_cp_iram_init.hex"),
                            words(inp/f"{unit}_dp_iram_init.hex"), end)
        expected_modes = ([0x80000]*2, [0x80000]*2, [], [0x80000])
        exact(f"{unit} FPU mode", modes, expected_modes[core])
    ports = {di: handshakes(out/f"dsw_di{di}.log", end)
             for di in (*range(16), 20, 21, 23, *range(26, 36))}
    for dest, source in ((26, 8), (27, 7), (28, 6), (38, 5)):
        exact(f"DSW DI{source}/DO{dest}", handshakes(out/f"dsw_do{dest}.log", end), ports[source])
    last_traffic = max(t for events in ports.values() for t, _ in events)
    require(end-last_traffic >= 16, "less than 16 quiet clocks before SIMEND")
    return launches, end, ports


def ii4_axis(first, axis, shape, matrix, pad, n):
    sh, sw, _, dw = shape
    width = sh if axis else (1 if sh == 1 else sw)
    a, b, c = map(rf, matrix[3*axis:3*axis+3])
    negzero = width > 1 and bits(c) == 0x80000000 and bits(a) >> 31 and bits(b) >> 31
    header = [(first+61, MASK if negzero else width & MASK)]
    header.append((first+62, pad & MASK))
    header.append((first+63, 4*n))
    raw, integers, factors = [], [], []
    pixels = []
    for i in range(n):
        x, y = i % dw, i // dw
        partial = rf(rf(a*x) + rf(b*y))
        coord = rf(partial+c)
        valid = 0 <= coord < width - 1
        integer = math.floor(coord) if valid else pad
        fraction = rf(coord - integer) if valid else f32(pad)
        complement = rf(1 - fraction)
        cycle = first + 100 + 2*axis + 4*i
        raw.extend(((cycle-7, bits(partial)), (cycle, bits(coord))))
        integers.append((cycle+13, integer))
        factors.extend(((cycle+25, bits(fraction)), (cycle+34, bits(complement))))
        pixels.append((valid, integer, fraction, complement))
    return header, sorted(raw), integers, sorted(factors), pixels


def verify_ii4(root, expected):
    inp, out = root/"run/in", root/"run/out"
    banks = expected_images()
    banks[2] = [0] * 1024
    for i, image in enumerate(banks):
        exact(f"UDM MB{i} init", words(inp/f"udm_mb{i}_init.hex"), image)
    launches, end, ports = ii4_traces(inp, out)
    raster_starts = []
    first_e2e, first_n, measured = None, 0, None
    frame_ends = launches[1:] + [end]
    last_commit = None
    for di, seq in ports.items():
        require(all(launches[0] <= t < end for t, _ in seq), f"DI{di} traffic outside frame windows")
    for frame, (launch, stop, values, fixture) in enumerate(zip(launches, frame_ends, expected, FIXTURES)):
        shape, matrix, _ = fixture
        _, sw, _, _ = shape
        first, n = launch+21, len(values)
        raster_starts.append(first)
        base, dest = PAGE*frame+2, 0x1000+PAGE*frame

        def stream(di):
            return [(t, v) for t, v in ports[di] if launch <= t < stop]

        x = ii4_axis(first, 0, shape, matrix, 896+sw-base, n)
        y = ii4_axis(first, 1, shape, matrix, (895-base)//max(sw,1), n)
        for axis, (header, raw, integers, factors, _) in enumerate((x, y)):
            for tag, di, events in (("header", 10+2*axis, header), ("raw", 11+2*axis, raw),
                                    ("int", 1+2*axis, integers), ("factor", 2*axis, factors)):
                exact(f"frame {frame} axis {axis} {tag}", stream(di), events)
        control = [(first+112+i, 0xcff0000 + i%24) for i in range(4*n+63)] if n else []
        exact(f"frame {frame} p4 MCAST2", stream(5), control)
        for bank in range(6, 14):
            table = words(inp/f"udm_mb{bank}_init.hex")
            exact(f"frame {frame} MB{bank} control returns", stream(20+bank),
                  [(t+2, table[i%24]) for i, (t, _) in enumerate(control)])
        desc_idx = 4+16*frame
        reads = [(first+i, 0x800+desc_idx+i) for i in range(10)]
        samples = [(first+i+2, banks[1][desc_idx+i]) for i in range(10)]
        products, factors, integers, late = [], [], [], []
        for i, ((xvalid, ix, dx, wx), (_, iy, dy, wy)) in enumerate(zip(x[4], y[4])):
            col = base+ix if xvalid else 896+sw
            addresses = [0x400+col+iy*sw+d for d in (0, 1, sw, sw+1)]
            for k, (address, weight) in enumerate(zip(addresses,
                    (rf(wx*wy), rf(dx*wy), rf(wx*dy), rf(dx*dy)))):
                t = first+144+4*i+k
                reads.append((t, address))
                value = banks[(address >> 10)-1][address & 1023]
                samples.append((t+2, value))
                product = bits(rf(weight*f32(value)))
                cycle = t+11
                products.append((cycle, product))
                if k >= 2:
                    late.append((first+169+4*i+8*(k-2)+i%3, product))
            factors.extend((first+138+4*i+k, bits(factor))
                           for k, factor in enumerate((dy, wx, dx, wy)))
            integers.extend(((first+136+4*i, iy), (first+138+4*i, ix)))
        exact(f"frame {frame} descriptor and samples", stream(8), reads)
        exact(f"frame {frame} p0 returns", stream(20), samples)
        exact(f"frame {frame} four FP32 products", stream(14), products)
        exact(f"frame {frame} factor replay", stream(34)[:4*n], factors)
        exact(f"frame {frame} integer replay", stream(35)[:2*n], integers)
        replay = dict(stream(23))
        exact(f"frame {frame} late products", [(t, replay.get(t)) for t, _ in sorted(late)], sorted(late))
        exact(f"frame {frame} H3 seeds", stream(15),
              [(first+64, dest), (first+65, 4*n-1)] if n else [])
        write_cycles = [first+195+4*i for i in range(n)]
        exact(f"frame {frame} MWD", stream(6), list(zip(write_cycles, values)))
        exact(f"frame {frame} MWA", stream(7), list(zip(write_cycles, range(dest+1, dest+n+1))))
        if write_cycles:
            require(all(t < write_cycles[-1] for t in replay), f"frame {frame}: H3 replay not drained")
            if first_e2e is None:
                first_e2e, first_n = write_cycles[-1]+1-first, n
            if n > 1:
                measured = write_cycles[1]-write_cycles[0]
        else:
            exact(f"frame {frame} empty temporary traffic", (stream(23), stream(34), stream(35)), ([], [], []))
        exact(f"frame {frame} T", stream(9), [(first+47, 4*n)])
        exact(f"frame {frame} p1 read returns", stream(21), [])
        if n:
            last_commit = write_cycles[-1]+1
            interval = stop-last_commit
            require(interval >= 16,
                    f"frame {frame}: only {interval} clocks after the last pixel")
            ii = 4 if n > 1 else "N/A"
            print(f"frame={frame} dst={n} first_MRA={first} "
                  f"last_commit={last_commit} E2E={last_commit-first} II={ii}")
        else:
            print(f"frame={frame} dst=0 first_MRA={first}")
    verify_raster_stream(ports, raster_starts, 4)
    if last_commit is not None:
        print(f"batch_e2e={last_commit-raster_starts[0]} "
              f"last_commit=C{last_commit} SIMEND=C{end}")
    return sum(map(len, expected)), 0, first_e2e, first_n, measured


def main():
    try:
        root, source, log, host_only, period_override = locations()
        expected = model_results(source)
        if host_only:
            return 0
        period = expected_period(source, period_override)
        v_path = source / (CASE + ".v")
        source_text = v_path.read_text(encoding="utf-8") if v_path.is_file() else ""
        heavy_pipeline = bool(re.search(r"\bHEAVY_PIPELINE\s*=\s*1\s*;", source_text))
        paired_sum = bool(re.search(r"\bPAIRED_SUM\s*=\s*1\s*;", source_text))
        output, readback, e2e, n_pts, measured_ii = verify(
            root, log, expected, period, heavy_pipeline, paired_sum)
        repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
        sys.path.insert(0, str(repo / "run/scripts/utilities"))
        from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
        cu = detect_used_compute_units(root)
        print("=== PERFORMANCE (UPT0) ===")
        print("dtype          : fp32")
        print("core           : Mixed/UPT0")
        print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
        print(f"input num      : {n_pts}")
        throughput = f"{measured_ii} cyc/result" if measured_ii is not None else "N/A"
        per_alu = (format_per_alu_ii(measured_ii, cu['alu_count'], 'cyc/result')
                   if measured_ii is not None else "N/A")
        print(f"net throughput : {throughput}")
        print(f"per-alu ii     : {per_alu}")
        print(f"e2e delay      : {f'{e2e} cyc' if e2e is not None else 'N/A'}")
        print(f"e2e throughput : {f'{e2e / n_pts:.4g} cyc/input' if (e2e is not None and n_pts > 0) else 'N/A'}")
        print("=== SUMMARY ===")
        print(f"bit_match      : {output}")
        print("bit_mismatch   : 0")
        evidence = f", {readback} independent SRAM reads" if readback else ""
        print(f"detail         : {output} output words{evidence}")
        print("RESULT         : PASS")
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"RESULT : FAIL ({error})")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
