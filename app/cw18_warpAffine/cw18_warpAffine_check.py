
#!/usr/bin/env python3
"""Verify the warpAffine UASM entry, transactions, and independent SRAM contents."""
# 修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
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
    ports = {di: handshakes(out/f"dsw_di{di}.log", end) for di in set(routes.values())}
    # The precompiled model only exposes these destination monitors.
    monitored = {0, 1, 4, 6, 26, 27, 28, 32, 38, 48, 49, 52, 55, 58}
    for do in routes.keys() & monitored:
        di = routes[do]
        exact(f"DSW DI{di}/DO{do}", handshakes(out/f"dsw_do{do}.log", end), ports[di])
    return traces, end, ports


def run_binding(log, case):
    source = log.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*"+case+r"\s*$", source, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", source, re.M),
            "case or upc_noVCD.vrl run identity mismatch")
    body = source.split("======== [4/5] run_sim ========", 1)[-1].split("======== [5/5]", 1)[0]
    require(">> Simulation Start" in body and ">> Simulation End" in body
            and not re.search(r"%Er" r"ror|%Warning|FATAL|Assertion failed|Reached max sim time|not found",
                              body, re.I), "incomplete simulation or model diagnostic")


def locations():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    parser.add_argument("--host-only", action="store_true", help="compare the two C models")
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
    return root, source, log, args.host_only


def shared_reference(source, tmp, *inputs, extra=()):
    library = Path(tmp)/"reference.so"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DCASE_NO_MAIN", "-shared", "-fPIC",
                    *(str(source / name) for name in inputs), *extra, "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))


CASE = "cw18_warpAffine"
PERIOD = 89
PAGE = 128
ROUTES = {8: 10, 9: 12, 10: 20, 11: 9, 12: 20, 13: 9,
          14: 9, 15: 20, 26: 8, 27: 15, 28: 14}
FIXTURES = (
    ((4, 4, 4, 4), (1, 0, 0.5, 0, 1, 0.25),
     [2*(i%4)+10*(i//4) for i in range(16)]),
)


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
    bank = [[0]*1024 for _ in range(3)]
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


def verify(root, log, expected):
    run_binding(log, CASE)
    inp, out = root/"run/in", root/"run/out"
    banks = expected_images()
    for i, expected_image in enumerate(banks):
        exact(f"UDM MB{i} init", words(inp/f"udm_mb{i}_init.hex"), expected_image)
    traces, sim_end, ports = control_and_routes(inp, out, ROUTES, {4: 0, 5: 8, 6: 8, 7: 8})
    mra, mrd, mwa, mwd = (ports[p] for p in (8, 20, 15, 14))
    exact("all MWA/MWD cycles", [c for c,_ in mwa], [c for c,_ in mwd])
    writes = [(0x1000+f*PAGE+i+1, value)
              for f, vals in enumerate(expected) for i, value in enumerate(vals)]
    exact("all MWA/MWD word pairs", list(zip([a for _,a in mwa], [v for _,v in mwd])), writes)

    read_offset, write_offset = 0, 0
    first_e2e, first_n = None, 0
    for f, values in enumerate(expected):
        taps = get_samples(f)
        h = 4+16*f
        desc = list(range(h,h+10))
        addresses = [0x800+i for i in desc]+[0x400+i for i in taps]
        read_len = len(addresses)
        reads = mra[read_offset:read_offset+read_len]
        returns = mrd[read_offset:read_offset+read_len]
        exact(f"frame {f} complete read addresses", [a for _, a in reads], addresses)
        exact(f"frame {f} read return phase", [c for c,_ in returns], [c+2 for c,_ in reads])
        want = [banks[1][i] for i in desc]+[banks[0][i] for i in taps]
        exact(f"frame {f} source MRD", [w for _,w in returns], want)
        commits = [c+1 for c,_ in mwa[write_offset:write_offset+len(values)]]
        exact(f"frame {f} output II", [b-a for a,b in zip(commits, commits[1:])],
              [PERIOD]*max(0,len(values)-1))
        first = reads[0][0]
        if commits:
            if first_e2e is None:
                first_e2e, first_n = commits[-1] - first, len(values)
            print(f"frame={f} dst={len(values)} first_MRA={first} first_commit={commits[0]} "
                  f"last_commit={commits[-1]} E2E={commits[-1]-first} II={PERIOD}")
        else:
            print(f"frame={f} dst=0 first_MRA={first}")
        read_offset += read_len
        write_offset += len(values)
    require(read_offset == len(mra) == len(mrd), "unexpected read or return beyond last frame")
    last_commit = mwa[-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[f"upu{core}"]) if word != PARK)
                    for core in (4, 5, 6, 7))
    require(16 <= sim_end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    return len(writes), first_e2e, first_n


def main():
    try:
        root, source, log, host_only = locations()
        expected = model_results(source)
        if host_only:
            return 0
        output, e2e, n_pts = verify(root, log, expected)
        repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
        sys.path.insert(0, str(repo / "run/scripts/utilities"))
        from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
        cu = detect_used_compute_units(root)
        print("=== PERFORMANCE (UPT0) ===")
        print("dtype          : fp32")
        print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
        print(f"input num      : {n_pts}")
        print(f"net throughput : {PERIOD} cyc/result")
        print(f"per-alu ii     : {format_per_alu_ii(PERIOD, cu['alu_count'], 'cyc/result')}")
        print(f"e2e delay      : {f'{e2e} cyc' if e2e is not None else 'N/A'}")
        print(f"e2e throughput : {f'{e2e / n_pts:.4g} cyc/input' if (e2e is not None and n_pts > 0) else 'N/A'}")
        print("=== SUMMARY ===")
        print(f"bit_match      : {output}")
        print("bit_mismatch   : 0")
        print("RESULT         : PASS")
        print(f"DETAIL         : ({output} output words, extra_beats=0 missing_beats=0)")
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"DETAIL         : {error}")
        print("RESULT         : FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
