
#!/usr/bin/env python3
"""Verify real point reads, signed top-k selection, and writes."""
# 修订 2026-11-30，Codex：性能段输出本实现的 int32 主精度。
import argparse
import ctypes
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


CASE = "cw37_NearestNeigh"
PAGE, DIST_II, SCAN_II, PASS_PAD = 128, 4, 5, 76
USED = 0x7FFFFFFF
POINTS = 0x0C000C00
ROUTES = {8: 20, 10: 20, 11: 21, 12: 10, 13: 11, 14: 20, 15: 9,
          26: 8, 27: 13, 28: 12, 30: 15, 31: 14}
FIXTURES = (
    (19, 5, 0, 0, [10, 3, 1, 7, 2, 5, 0, 8, 4, 9, 6, 11, 12, 13, 14, 15, 16, 17, 18],
     [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
)


def expected_images():
    banks = [[0]*1024, [0]*1024, [0]*1024, [0]*1024, [0]*1024]
    for f, (n, k, qx, qy, x, y) in enumerate(FIXTURES):
        start = f*PAGE+1
        for i, vector in enumerate((x, y)):
            banks[i][start:start+len(vector)] = [v & MASK for v in vector]
        banks[4][8*f:8*f+4] = [v & MASK for v in (n, k, qx, qy)]
    return banks


def references(source):
    result = []
    with tempfile.TemporaryDirectory(prefix="cw37_reference_") as tmp:
        lib = shared_reference(source, tmp, CASE+".c")
        fn = lib.nn_topk
        iptr = ctypes.POINTER(ctypes.c_int32)
        fn.argtypes = [iptr, iptr, ctypes.c_int32, ctypes.c_int32,
                       ctypes.c_int32, ctypes.c_int32, iptr]
        fn.restype = ctypes.c_int32
        for n, k, qx, qy, x, y in FIXTURES:
            px = (ctypes.c_int32*len(x))(*x)
            py = (ctypes.c_int32*len(y))(*y)
            out = (ctypes.c_int32*PAGE)(*[GUARD]*PAGE)
            count = fn(px, py, n, qx, qy, k, out)
            size = min(n, 64) if n > 0 and k > 0 else 0
            require(count == max(0, min(k,size)), "invalid reference count")
            ds = [((x[i]-qx)**2 + (y[i]-qy)**2) & MASK for i in range(size)]
            require(all((v & 3) != 3 and v != USED for v in ds), "invalid distance sentinel")
            order = sorted(range(size), key=lambda i: (ds[i] ^ 0x80000000, i))[:count]
            exact("clean C vs sorted signed-distance reference", out[:count], order)
            exact("C preservation of guard words", out[count:], [GUARD]*(PAGE-count))
            result.append((ds, order))
    print(f"clean C: {sum(len(v) for _,v in result)} selected indices, {len(result)} count words")
    return result


def paired(address, data, label):
    exact(f"{label}: pair cycles", [c for c,_ in address], [c for c,_ in data])
    return [(c,a,v) for (c,a),(_,v) in zip(address,data)]


def verify(root, log, refs):
    run_binding(log, CASE)
    inp, out = root/"run/in", root/"run/out"
    images = expected_images()
    for i, expected in enumerate(images):
        exact(f"UDM MB{i} init", words(inp/f"udm_mb{i}_init.hex"), expected)
    traces, sim_end, ports = control_and_routes(inp, out, ROUTES, {x: 0 for x in range(4,8)})
    mra, mrd0, mrd1 = (ports[x] for x in (8,20,21))
    distance_writes = paired(ports[13], ports[12], "distance scratch")
    output_writes = paired(ports[15], ports[14], "count/index/marker")
    readoff = yoff = doff = woff = 0
    first_e2e, first_n = None, 0
    for f, (distances, order) in enumerate(refs):
        n, k = len(distances), len(order)
        base = f*PAGE
        points = list(range(base+1, base+1+n))
        desc = list(range(8*f, 8*f+4))
        want_ra = [0x4000+i for i in desc] + [POINTS+i for i in points]
        want_rd = [images[4][i] for i in desc] + [images[0][i] for i in points]
        active = distances.copy()
        want_output = [(0x2000+base+1,k)]
        for rank, index in enumerate(order):
            want_ra.extend(0x1000+i for i in points)
            want_rd.extend(active)
            want_output.extend(((0x2000+base+2+rank,index), (0x1000+base+1+index,USED)))
            active[index] = USED
        count_reads = len(want_ra)
        addresses = mra[readoff:readoff+count_reads]
        data = mrd0[readoff:readoff+count_reads]
        ydata = mrd1[yoff:yoff+n]
        exact(f"frame {f}: all addresses", [a for _,a in addresses], want_ra)
        exact(f"frame {f}: all business reads of MB0/2/4", [v for _,v in data], want_rd)
        exact(f"frame {f}: point y words", [v for _,v in ydata], [images[1][i] for i in points])
        exact(f"frame {f}: read return timing", [c for c,_ in data], [c+2 for c,_ in addresses])
        real_read_cycles = [c for c,_ in addresses[4:4+n]]
        exact(f"frame {f}: point y timing", [c for c,_ in ydata], [c+2 for c in real_read_cycles])
        end_dist = doff+n
        active_distance_writes = distance_writes[doff:end_dist]
        exact(f"frame {f}: complete distance writes", [(a,v) for _,a,v in active_distance_writes],
              [(0x1000+addr,val) for addr,val in zip(points,distances)])
        dtime = [c for c,_,_ in active_distance_writes]
        exact(f"frame {f}: distance write skew", dtime, [c+14 for c in real_read_cycles])
        exact(f"frame {f}: distance II", [b-a for a,b in zip(dtime,dtime[1:])], [DIST_II]*max(0,n-1))

        current_writes = output_writes[woff:woff+len(want_output)]
        exact(f"frame {f}: all output and marker writes", [(a,v) for _,a,v in current_writes], want_output)
        index_commits = [c+1 for c,_,_ in current_writes[1::2]]
        mark_commits = [c+1 for c,_,_ in current_writes[2::2]]
        output_count_commit = current_writes[0][0]+1
        first = addresses[0][0]
        require(output_count_commit-first == 49, "count did not commit in its declared window")
        exact(f"frame {f}: marker commit skew", mark_commits, [c+3 for c in index_commits])
        exact(f"frame {f}: index output intervals",
              [b-a for a,b in zip(index_commits,index_commits[1:])],
              [SCAN_II*n+PASS_PAD]*max(0,k-1))
        for rank, commit in enumerate(index_commits):
            scan = addresses[4+n+rank*n:4+n+(rank+1)*n]
            scan_cycles = [c for c,_ in scan]
            exact(f"frame {f}, pass {rank}: scan II",
                  [b-a for a,b in zip(scan_cycles,scan_cycles[1:])], [SCAN_II]*(n-1))
            require(commit-scan_cycles[-1] == 26, "rank write does not follow scan phase")
            before = mark_commits[rank-1] if rank else dtime[-1]+1
            require(before < scan_cycles[0], "next scratch read overlaps pending previous write")
        final = index_commits[-1] if k else output_count_commit
        if n and first_e2e is None:
            first_e2e, first_n = final - first, n
        print(f"frame={f} n={n} k={k} first_MRA={first} count_commit={output_count_commit} "
              f"last_business_commit={final} E2E={final-first} "
              f"last_scratch_commit={mark_commits[-1] if k else 'none'} "
              f"rank_interval={n*SCAN_II+PASS_PAD if k>1 else 'none'}")
        readoff += count_reads
        yoff += n
        doff = end_dist
        woff += len(want_output)
    require(readoff == len(mra) == len(mrd0) and yoff == len(mrd1), "extra reads after last frame")
    require(doff == len(distance_writes) and woff == len(output_writes), "extra writes after last frame")
    last_commit = max(distance_writes[-1][0], output_writes[-1][0]) + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[f"upu{core}"]) if word != PARK)
                    for core in (4, 5, 6, 7))
    require(16 <= sim_end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    return doff, woff, first_e2e, first_n


def main():
    try:
        root, source, log, host_only = locations()
        refs = references(source)
        if host_only:
            return 0
        n, writes, e2e, n_pts = verify(root, log, refs)
        ranks = sum(len(order) for _,order in refs)
        repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
        sys.path.insert(0, str(repo / "run/scripts/utilities"))
        from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
        cu = detect_used_compute_units(root)
        print("=== PERFORMANCE (UPT0) ===")
        print("dtype          : int32")
        print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
        print(f"input num      : {n_pts}")
        print(f"net throughput : {DIST_II} cyc/result")
        print(f"per-alu ii     : {format_per_alu_ii(DIST_II, cu['alu_count'], 'cyc/result')}")
        print(f"e2e delay      : {f'{e2e} cyc' if e2e is not None else 'N/A'}")
        print(f"e2e throughput : {f'{e2e / n_pts:.4g} cyc/input' if (e2e is not None and n_pts > 0) else 'N/A'}")
        print("=== SUMMARY ===")
        print(f"bit_match      : {ranks + len(refs)}")
        print("bit_mismatch   : 0")
        print("RESULT         : PASS")
        print(f"DETAIL         : ({ranks+len(refs)} business words, {n+ranks} scratch writes, "
              f"{2*len(refs)*PAGE} independent SRAM reads, "
              f"distance II={DIST_II}, candidate II={SCAN_II}; {n+writes} total writes)")
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"DETAIL         : {error}")
        print("RESULT         : FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
