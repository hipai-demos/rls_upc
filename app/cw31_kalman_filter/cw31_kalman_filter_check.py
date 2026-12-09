
#!/usr/bin/env python3
"""Verify ordered FP32 Kalman updates, divide guard, and both SRAM destinations."""
# 修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
import argparse
import ctypes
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


CASE = "cw31_kalman_filter"
PERIOD, PAGE = 60, 128
ROUTES = {8: 20, 10: 20, 11: 9, 12: 20, 13: 10, 14: 9,
          26: 8, 27: 14, 28: 12, 30: 15, 31: 13}
FIXTURES = (
    (8, 0.05, 0.25, [4, 4.6, 4.9, 5.1, 4.8, 5.2, 5.05, 4.95]),
)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def model_results(source):
    result = []
    with tempfile.TemporaryDirectory(prefix="cw31_reference_") as tmp:
        lib = shared_reference(source, tmp, CASE+".c", CASE+"_cmodel.c",
                               extra=("-ffp-contract=off", "-fno-fast-math"))
        fptr = ctypes.POINTER(ctypes.c_float)
        u32ptr = ctypes.POINTER(ctypes.c_uint32)
        argtypes = [fptr, ctypes.c_int, ctypes.c_float, ctypes.c_float, fptr, fptr]
        lib.kalman_filter.argtypes = argtypes
        lib.cw31_kalman_filter_model.argtypes = [*argtypes, fptr, u32ptr]
        lib.kalman_filter.restype = lib.cw31_kalman_filter_model.restype = None
        for n, q, r, observations in FIXTURES:
            words_n = max(0, n)
            z = (ctypes.c_float*words_n)(*observations)
            arrays = [(ctypes.c_uint32*PAGE)(*[GUARD]*PAGE) for _ in range(5)]
            ref_x, ref_p, model_x, model_p, gain = arrays
            guards = (ctypes.c_uint32*PAGE)()
            xref, pref, xmod, pmod, kgain = (ctypes.cast(v, fptr) for v in arrays)
            lib.kalman_filter(z, n, q, r, xref, pref)
            lib.cw31_kalman_filter_model(z, n, q, r, xmod, pmod, kgain, guards)
            exact("clean C vs FP32 model x", list(ref_x), list(model_x))
            exact("clean C vs FP32 model p", list(ref_p), list(model_p))
            for label, values in (("x", ref_x), ("p", ref_p), ("gain", gain)):
                exact(f"{label} C guard", values[words_n:], [GUARD]*(PAGE-words_n))
            result.append((ref_x[:words_n], ref_p[:words_n], gain[:words_n], guards[:words_n]))
    print(f"clean C / FP32 model: {2*sum(len(row[0]) for row in result)} result words, max 0 ULP")
    return result


def expected_images():
    bank = [[0]*1024, [0]*1024, [0]*1024, [0]*1024]
    for i, (n, q, r, obs) in enumerate(FIXTURES):
        z = i*PAGE+1
        bank[0][z:z+len(obs)] = [bits(value) for value in obs]
        bank[1][8*i:8*i+3] = [n & MASK, bits(q), bits(r)]
    return bank


def write_pairs(label, address, data, expected, base):
    exact(f"{label} address/data cycles", [c for c,_ in address], [c for c,_ in data])
    target = [(base+f*PAGE+i+1, value)
              for f, vals in enumerate(expected) for i,value in enumerate(vals)]
    exact(f"{label} complete write pairs", list(zip([a for _,a in address], [v for _,v in data])), target)


def verify(root, log, reference):
    run_binding(log, CASE)
    inp, out = root/"run/in", root/"run/out"
    banks = expected_images()
    for i, expected in enumerate(banks):
        exact(f"UDM MB{i} init", words(inp/f"udm_mb{i}_init.hex"), expected)
    traces, sim_end, ports = control_and_routes(inp, out, ROUTES, {4: 0, 5: 8, 6: 8, 7: 0})
    mra, mrd, transfer = ports[8], ports[20], dict(ports[10])
    xwa, xwd, pwa, pwd = (ports[p] for p in (14, 12, 15, 13))
    write_pairs("x", xwa, xwd, [x for x,_,_,_ in reference], 0x1000)
    write_pairs("p", pwa, pwd, [p for _,p,_,_ in reference], 0x2000)
    exact("matched x and p commit cycles", [cycle for cycle,_ in xwa], [cycle for cycle,_ in pwa])
    sample_offset, read_offset, guard_count = 0, 0, 0
    first_e2e, first_n = None, 0
    for f, (x, p, gain, guarded) in enumerate(reference):
        n = len(x)
        b = f*PAGE
        z_offsets = [b+1, *range(b+1, b+1+n)] if n else []
        ds = list(range(8*f, 8*f+3))
        addresses = [0x800+i for i in ds]+[0x400+i for i in z_offsets]
        reads = mra[read_offset:read_offset+len(addresses)]
        returns = mrd[read_offset:read_offset+len(addresses)]
        exact(f"frame {f}: complete read addresses", [a for _,a in reads], addresses)
        exact(f"frame {f}: read return phase", [c for c,_ in returns], [c+2 for c,_ in reads])
        expected = [banks[1][i] for i in ds] + [banks[0][i] for i in z_offsets]
        exact(f"frame {f}: source MRD words", [value for _,value in returns], expected)
        first = reads[0][0]
        if n:
            observations = [c for c,_ in reads[4:4+n]]
            valid_write_cycles = [c for c,_ in xwa[sample_offset:sample_offset+n]]
            commits = [c+1 for c in valid_write_cycles]
            exact(f"frame {f}: II intervals", [b-a for a,b in zip(commits, commits[1:])],
                  [PERIOD]*(n-1))
            exact(f"frame {f}: synchronized write skew", [c+60 for c in observations], valid_write_cycles)
            exact(f"frame {f}: all gains", [transfer.get(c+43) for c in observations], gain)
            exact(f"frame {f}: forwarded variance", [transfer.get(c+54) for c in observations], p)
            division = [(traces["upu5"][c+20][1] >> 36 & 63) == 0x24 for c in observations]
            exact(f"frame {f}: FDIV issue versus zero guard", division, [not guard for guard in guarded])
            if first_e2e is None:
                first_e2e, first_n = commits[-1] - first, n
            print(f"frame={f} samples={n} first_MRA={first} first_commit={commits[0]} "
                  f"last_commit={commits[-1]} E2E={commits[-1]-first} II={PERIOD} "
                  f"zero_den={sum(guarded)}")
        else:
            print(f"frame={f} samples=0 first_MRA={first}")
        guard_count += sum(guarded)
        sample_offset += n
        read_offset += len(addresses)
    require(read_offset == len(mra) == len(mrd), "unexpected reads beyond final frame")
    last_commit = xwa[-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[f"upu{core}"]) if word != PARK)
                    for core in (4, 5, 6, 7))
    require(16 <= sim_end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    return sample_offset, guard_count, first_e2e, first_n


def main():
    try:
        root, source, log, host_only = locations()
        reference = model_results(source)
        if host_only:
            return 0
        samples, guards, e2e, n_samples = verify(root, log, reference)
        repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
        sys.path.insert(0, str(repo / "run/scripts/utilities"))
        from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
        cu = detect_used_compute_units(root)
        print("=== PERFORMANCE (UPT0) ===")
        print("dtype          : fp32")
        print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
        print(f"input num      : {n_samples}")
        print(f"net throughput : {PERIOD} cyc/result")
        print(f"per-alu ii     : {format_per_alu_ii(PERIOD, cu['alu_count'], 'cyc/result')}")
        print(f"e2e delay      : {f'{e2e} cyc' if e2e is not None else 'N/A'}")
        print(f"e2e throughput : {f'{e2e / n_samples:.4g} cyc/input' if (e2e is not None and n_samples > 0) else 'N/A'}")
        print("=== SUMMARY ===")
        print(f"bit_match      : {2 * samples}")
        print("bit_mismatch   : 0")
        print("RESULT         : PASS")
        print(f"DETAIL         : ({2*samples} output words, {samples} gains, "
              f"{guards} zero-den guards, extra_beats=0 missing_beats=0)")
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"DETAIL         : {error}")
        print("RESULT         : FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
