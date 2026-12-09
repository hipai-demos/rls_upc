
#!/usr/bin/env python3
"""Validate the complete TopK transactions and C outputs."""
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


CASE = "cw05_topk"
PAGE = 96
MODE_ADM = 0x04000000
ALL_POINTS = 0x0C001400
ROUTES = {8: 20, 10: 20, 11: 22, 12: 22, 13: 10, 14: 13, 15: 20, 26: 8, 30: 15, 31: 14, 32: 12}
FRAMES = (
    (10, 4, 0, [-10, 5, -2147483648, 12, 5, 0, 2147483647, -3, 12, 8]),
    (10, 4, 1, [-10, 5, -2147483648, 12, 5, 0, 2147483647, -3, 12, 8]),
)


def banks_for_frames():
    banks = [[0]*1024 for _ in range(6)]
    for f, (n,k,mode,src) in enumerate(FRAMES):
        banks[0][PAGE*f+1:PAGE*f+1+len(src)] = [x & MASK for x in src]
        banks[5][8*f:8*f+3] = [x & MASK for x in (n,k,mode)]
    return banks


def c_results(source):
    results = []
    with tempfile.TemporaryDirectory(prefix="codex_cw05_reference_") as tmp:
        lib = shared_reference(source, tmp, CASE+".c")
        fn = lib.topk
        pointer = ctypes.POINTER(ctypes.c_int32)
        fn.argtypes = (pointer, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, pointer, pointer)
        fn.restype = None
        for n,k,mode,src in FRAMES:
            length = max(0,min(n,k))
            x = (ctypes.c_int32*len(src))(*src)
            idx = (ctypes.c_int32*(length+4))(*[GUARD]*(length+4))
            val = (ctypes.c_int32*(length+4))(*[GUARD]*(length+4))
            fn(x,n,k,mode,idx,val)
            exact("C index guard", idx[length:], [GUARD]*4)
            exact("C value guard", val[length:], [GUARD]*4)
            ranks = list(zip(val[:length],idx[:length]))
            exact("C value and original index", [src[i] for _,i in ranks], val[:length])
            require(len(set(idx[:length]))==length, "clean C returned duplicate indices")
            results.append(ranks)
    print(f"clean C: {sum(len(x) for x in results)} index/value pairs, {len(FRAMES)} frames")
    return results


def heap_effects(base, src, k):
    """Independent move-to-hole trace for the approved heap tie and export rules."""
    nodes = [None]*k
    reads, tags, writes, ranks = [], [], [], [None]*k

    def read_node(j, role, item):
        a = 0x1000+base+1+2*j
        reads.extend((a,a+1))
        tags.extend(((role,item,0),(role,item,1)))
        return nodes[j]

    def put_node(j, node):
        nodes[j] = node
        value, index = node
        a = MODE_ADM+0x1000+base+1+2*j
        writes.extend(((a,value&MASK),(a+1,index)))

    def down(moving, size, item):
        h = 0
        while 2*h+1 < size:
            child = 2*h+1
            selected = read_node(child,"down",item)
            if child+1 < size:
                right = read_node(child+1,"down-b",item)
                if right[0] < selected[0]:
                    child += 1
                    selected = right
            if selected[0] >= moving[0]:
                break
            put_node(h,selected)
            h = child
        put_node(h,moving)

    for i,value in enumerate(src[:k]):
        if i % 2 == 0:
            for j in range(i,min(i+2,k)):
                reads.append(0x400+base+j+1)
                tags.append(("input",j,0))
        h = i
        while h:
            parent = (h-1)//2
            old = read_node(parent,"up",i)
            if old[0] <= value:
                break
            put_node(h,old)
            h = parent
        put_node(h,(value,i))

    i = k
    buffered = False
    while i < len(src):
        wave = i
        threshold = read_node(0,"root",i)[0]
        if buffered:
            buffered = False
            if threshold < src[i]:
                down((src[i],i),k,i)
                i += 1
                continue
            i += 1
        while i < len(src):
            extent = min(2,len(src)-i)
            for j in range(extent):
                reads.append(0x400+base+i+j+1)
                tags.append(("stream",wave,j))
            for j in range(extent):
                if threshold < src[i+j]:
                    down((src[i+j],i+j),k,i+j)
                    buffered = j == 0 and extent == 2
                    i += j+1
                    break
            else:
                i += extent
                continue
            break

    for j in range(k-1,-1,-1):
        v,i = read_node(0,"pop",j)
        ranks[j] = (v,i)
        writes.extend(((0x2000+base+j+1,i),(0x4000+base+j+1,v&MASK)))
        if j:
            down(read_node(j,"last",j),j,("pop",j))
    return reads,tags,writes,ranks


def parse_address(address):
    require(address >> 28 == 0, f"unexpected address bits {address:#x}")
    offset = address&1023
    mode = address>>26 & 3
    mask = address>>10 & 0xffff
    selected = [i for i in range(16) if (mask>>i)&1]
    return mode, selected, offset


def replay_banks(ports, initial):
    images = [row.copy() for row in initial]
    actual_mwa, actual_mwd = ports[15], ports[14]
    exact("whole write pair cycles", [c for c,_ in actual_mwa], [c for c,_ in actual_mwd])
    writes = [(c,a,v) for (c,a),(_,v) in zip(actual_mwa,actual_mwd)]
    events = {0:dict(ports[8]), 2:dict(ports[12])}
    wr = {c:(a,v) for c,a,v in writes}
    expected = {0: [], 2: []}
    for cycle in sorted(set(events[0])|set(events[2])|set(wr)):
        written = None
        if cycle in wr:
            addr,value = wr[cycle]
            mode,selected,index = parse_address(addr)
            require(len(selected)==1, f"write address at C{cycle}")
            b = selected[0]
            require((b==2 and mode==1) or (b in (3,4) and mode==0), f"illegal write {addr:#x}")
            written = b
            images[b][index] = value
        read_banks = set()
        for port,run in events.items():
            if cycle not in run:
                continue
            addr = run[cycle]
            mode,selected,index = parse_address(addr)
            require((mode==0 and len(selected)==1) or (port==0 and mode==3 and selected==[0,2]),
                    f"illegal read p{port} {addr:#x}")
            for b in selected:
                require(b not in read_banks and b!=written, f"bank {b} conflict at C{cycle}")
                read_banks.add(b)
                expected[b if mode==3 else port].append((cycle+2,images[b][index]))
    exact("p0 business returns", ports[20], expected[0])
    exact("p2 all returns including heap", ports[22], expected[2])
    return writes


def verify(root, log, refs):
    run_binding(log,CASE)
    inp,out = root/"run/in",root/"run/out"
    initial = banks_for_frames()
    for bank,want in enumerate(initial):
        exact(f"bound fixture MB{bank}", words(inp/f"udm_mb{bank}_init.hex"),want)
    traces, end, ports = control_and_routes(inp,out,ROUTES,{4:0,5:0,6:0,7:0})
    writes = replay_banks(ports,initial)
    p0,p2 = ports[8],ports[12]
    first = [c for c,a in p0 if a>=0x8000 and a<0x8050 and (a-0x8000)%8==0]
    require(len(first)==len(FRAMES),f"actual frame starts {len(first)} != {len(FRAMES)}")
    for stream in (p0,p2,writes):
        require(all(first[0]<=row[0]<end for row in stream),"events outside frame range")
    for f, ((n,k,mode,src),want,begin,stop) in enumerate(
            zip(FRAMES,refs,first,first[1:]+[end])):
        base=f*PAGE
        k = len(want)
        inputs = [(c,a) for c,a in p0 if begin<=c<stop]
        heap = [(c,a) for c,a in p2 if begin<=c<stop]
        wr = [(c,a,v) for c,a,v in writes if begin<=c<stop]
        header = [0x8000+8*f+i for i in range(3)]
        exact(f"frame {f} complete descriptor", [a for _,a in inputs[:3]],header)
        expected = []
        selector = inputs[3:]
        heap_info = ""
        if not k:
            exact(f"frame {f} empty candidate reads",selector,[])
            exact(f"frame {f} empty heap reads",heap,[])
        elif mode==0:
            exact(f"frame {f} scan path has no heap requests", heap, [])
            exact(f"frame {f} exact score/mark addresses", [a for _,a in selector],
                  [ALL_POINTS+base+i+1 for _ in range(k) for i in range(n)])
            for j in range(k):
                cyc = [c for c,_ in selector[j*n:(j+1)*n]]
                exact(f"frame {f} scan II pass {j}", [b-a for a,b in zip(cyc,cyc[1:])],[7]*(n-1))
            expected = [(MODE_ADM+0x1000+base+i+1,0) for i in range(n)]
            for j,(v,i) in enumerate(want):
                expected.extend(((MODE_ADM+0x1000+base+i+1,1),
                                 (0x2000+base+j+1,i),(0x4000+base+j+1,v&MASK)))
        else:
            exact(f"frame {f} heap path has no scan requests",selector,[])
            reads,tags,expected,rank = heap_effects(base,src[:n],k)
            exact(f"frame {f} independent heap vs C",rank,want)
            exact(f"frame {f} heap and raw input addresses",[a for _,a in heap],reads)
            at_role = {}
            intervals = {"up":[], "down":[], "root":[]}
            for (cycle,_),(role,item,field) in zip(heap,tags):
                if field or role not in intervals:
                    continue
                prev = at_role.get(role)
                if prev and (item==prev[0] or role=="root"):
                    intervals[role].append(cycle-prev[1])
                at_role[role]=(item,cycle)
            heap_info = " ".join(f"{role}_gap={min(v)}..{max(v)}" for role,v in intervals.items() if v)
            for role, bound in (("up",21),("down",24)):
                measured = max(intervals[role],default=0)
                require(measured<=2*bound,f"frame {f} {role} feedback II={measured} exceeds {2*bound}")
            stream = [(cycle, item, field) for (cycle,_),(role,item,field) in zip(heap,tags)
                      if role=="stream"]
            gaps = []
            for (c,w,j),(b,z,l) in zip(stream,stream[1:]):
                if w == z:
                    stride = 1 if (j,l)==(0,1) else 9
                    require(b-c==stride, f"frame {f} heap prefetch II at C{c}: {b-c} vs {stride}")
                    gaps.append(b-c)
            if gaps:
                heap_info += f" stream_gaps={min(gaps)}..{max(gaps)}"
        exact(f"frame {f} all scratch and output transactions",[(a,v) for _,a,v in wr],expected)
        business = [c+1 for c,a,_ in wr if ((a>>10)&0xffff) in (8,16)]
        print(f"frame={f} n={n} k={k} method={mode} first_MRA={begin} "
              f"last_business_commit={business[-1] if business else 'none'} "
              f"E2E={business[-1]-begin if business else 'none'} {heap_info}".rstrip())
        if f == 0 and business:
            first_perf = (n, business[-1] - begin, 7 if mode == 0 else 9)
    last_commit = writes[-1][0] + 1
    # M6 is in its quiet EXT0 frame wait after the final empty frame.
    quiet_words = {core: PARK for core in ("upu4", "upu5", "upu7")}
    quiet_words["upu6"] = 0xA800FFFFFFFFFFFF
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[core]) if word != quiet)
                    for core, quiet in quiet_words.items())
    require(16 <= end - max(last_commit, last_park) <= 32, "SIMEND drain after all workers are quiet")
    return sum(2*len(x) for x in refs), len(writes), first_perf


def main():
    try:
        root,source,log,host_only = locations()
        refs = c_results(source)
        if host_only:
            return 0
        outputs,writes,perf = verify(root,log,refs)
        repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
        sys.path.insert(0, str(repo / "run/scripts/utilities"))
        from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii
        cu = detect_used_compute_units(root)
        n_in, e2e, net_ii = perf
        print("=== PERFORMANCE (UPT0) ===")
        print("dtype          : int32")
        print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
        print(f"input num      : {n_in}")
        print(f"net throughput : {net_ii} cyc/result")
        print(f"per-alu ii     : {format_per_alu_ii(net_ii, cu['alu_count'], 'cyc/result')}")
        print(f"e2e delay      : {e2e} cyc")
        print(f"e2e throughput : {f'{e2e / n_in:.4g} cyc/input' if n_in > 0 else 'N/A'}")
        print("=== SUMMARY ===")
        print(f"bit_match      : {outputs}")
        print("bit_mismatch   : 0")
        print("RESULT         : PASS")
        print(f"DETAIL         : ({outputs} exact output words, {writes} total writes, "
              "extra_beats=0 missing_beats=0)")
        return 0
    except (ValueError,OSError,subprocess.CalledProcessError) as error:
        print(f"DETAIL         : {error}")
        print("RESULT         : FAIL")
        return 1


if __name__=="__main__":
    raise SystemExit(main())
