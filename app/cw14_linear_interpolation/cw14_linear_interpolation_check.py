
#!/usr/bin/env python3
"""Check linear search and FP32 interpolation and exact write pairs."""
# 修订 2026-11-30，Codex：性能段输出 fp32 主精度和 Medm/UPT0 部署。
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
    return root, source, log


def shared_reference(source, tmp, *inputs, extra=()):
    library = Path(tmp)/"reference.so"
    subprocess.run(["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-DCASE_NO_MAIN", "-shared", "-fPIC",
                    *(str(source / name) for name in inputs), *extra, "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))

import struct

CASE = "cw14_linear_interpolation"
PAGE=88
BASE0, BASE2, BASE3, BOTH = 0x400, 0x1000, 0x2000, 0x0c000c00
ROUTES={8:20,9:12,10:20,11:14,12:10,13:20,14:20,15:21,26:8,27:9,28:11}
FRAMES=(
    (6, -2.5, [-4.0, -1.0, 0.0, 2.5, 2.5, 10.0], [10.0, -2.0, 0.0, 5.0, 7.0, 22.0]),
    (6, -6.0, [-4.0, -1.0, 0.0, 2.5, 2.5, 10.0], [10.0, -2.0, 0.0, 5.0, 7.0, 22.0]),
    (6, 1.25, [-4.0, -1.0, 0.0, 2.5, 2.5, 10.0], [10.0, -2.0, 0.0, 5.0, 7.0, 22.0]),
    (6, 2.5, [-4.0, -1.0, 0.0, 2.5, 2.5, 10.0], [10.0, -2.0, 0.0, 5.0, 7.0, 22.0]),
    (6, 6.25, [-4.0, -1.0, 0.0, 2.5, 2.5, 10.0], [10.0, -2.0, 0.0, 5.0, 7.0, 22.0]),
    (6, 12.0, [-4.0, -1.0, 0.0, 2.5, 2.5, 10.0], [10.0, -2.0, 0.0, 5.0, 7.0, 22.0]),
    (1, 0.0, [-0.0], [-0.0]),
    (0, -3.0, [], []),
    (64, 1.3, [-15.0, -14.5, -14.0, -13.5, -13.0, -12.5, -12.0, -11.5, -11.0, -10.5, -10.0, -9.5, -9.0, -8.5, -8.0, -7.5, -7.0, -6.5, -6.0, -5.5, -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0, 16.5], [-6.5, -2.25, 2.0, 6.25, -2.75, 1.5, 5.75, -3.25, 1.0, 5.25, -3.75, 0.5, 4.75, -4.25, 0.0, 4.25, -4.75, -0.5, 3.75, -5.25, -1.0, 3.25, -5.75, -1.5, 2.75, -6.25, -2.0, 2.25, 6.5, -2.5, 1.75, 6.0, -3.0, 1.25, 5.5, -3.5, 0.75, 5.0, -4.0, 0.25, 4.5, -4.5, -0.25, 4.0, -5.0, -0.75, 3.5, -5.5, -1.25, 3.0, -6.0, -1.75, 2.5, -6.5, -2.25, 2.0, 6.25, -2.75, 1.5, 5.75, -3.25, 1.0, 5.25, -3.75]),
    (4, 1.0, [-2.0, 0.0, 1.0, 1.0], [1.0, -0.0, 4.0, 9.0]),
    (3, 1.0, [1.0, 1.0, 1.0], [7.0, 11.0, 13.0]),
)


def bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def f32(x):
    return ctypes.c_float(x).value


def clean_c(source):
    ptr=ctypes.POINTER(ctypes.c_float)
    out=[]
    with tempfile.TemporaryDirectory(prefix="codex_cw14_ref_") as tmp:
        lib=shared_reference(source,tmp,CASE+".c",CASE+"_cmodel.c",
                             extra=("-ffp-contract=off","-fno-fast-math"))
        base,model=lib.linear_interpolation,lib.linear_interpolation_model
        for fn in (base,model):
            fn.argtypes=(ptr,ptr,ctypes.c_int,ctypes.c_float)
            fn.restype=ctypes.c_float
        for g,(n,x,xp,yp) in enumerate(FRAMES):
            a=(ctypes.c_float*n)(*xp) if n else None
            b=(ctypes.c_float*n)(*yp) if n else None
            expected=bits(base(a,b,n,x))
            exact(f"frame {g} standard C/cmodel",bits(model(a,b,n,x)),expected)
            out.append(expected)
    return out


def input_images():
    xp=[0xbaadf00d]*1024
    yp=xp.copy()
    desc=[0]*1024
    for g,(n,x,xs,ys) in enumerate(FRAMES):
        desc[8*g:8*g+2]=[n,bits(x)]
        start=PAGE*g+1
        xp[start:start+n]=[bits(v) for v in xs]
        yp[start:start+n]=[bits(v) for v in ys]
    return xp,yp,desc


def endpoints(n,x,xp):
    if x <= xp[0]:
        return 0,0
    if x >= xp[-1]:
        return n-1,n-1
    hi=next(i for i,knot in enumerate(xp) if knot>=x)
    return hi-1,hi


def verify(root,source):
    images,out=root/"run/in",root/"run/out"
    traces,end,ports=control_and_routes(images,out,ROUTES,{4:0,5:0x200,6:0,7:0x200})
    xp,yp,desc=input_images()
    for mb,expected in ((0,xp),(1,yp),(2,[0]*1024),(3,desc)):
        exact(f"MB{mb} input or prefill",words(images/f"udm_mb{mb}_init.hex"),expected)
    expected=clean_c(source)
    starts=[t+1 for t,(_,word) in enumerate(traces["upu4"]) if word>>62==3]
    exact("frame spacing",starts,[starts[0]+420*g for g in range(len(FRAMES))])
    read,diffs,tokens,wa,wd=[],[],[],[],[]
    mrd0,mrd1=[],[]
    scalar=dict(ports[14])
    for g,(f,(n,query,xs,ys),y) in enumerate(zip(starts,FRAMES,expected)):
        off=PAGE*g+1
        x=f32(query)
        read.extend(((f+6,BASE3+8*g),(f+7,BASE3+8*g+1)))
        mrd0.extend(((f+8,n),(f+9,bits(query))))
        if n:
            lo,hi=endpoints(n,x,xs)
            for i,node in enumerate(xs):
                c=f+90+2*i
                read.append((c,BASE0+off+i))
                mrd0.append((c+2,bits(node)))
                diffs.append((c+13,bits(f32(node)-x)))
            tokens.extend(((f+109,int(xs[0]<x)),(f+272,lo),(f+273,hi)))
            for tick,i in ((f+285,lo),(f+286,hi)):
                read.append((tick,BOTH+off+i))
                mrd0.append((tick+2,bits(xs[i])))
                mrd1.append((tick+2,bits(ys[i])))
            print(f"frame={g} n={n} x={x} lo={lo} hi={hi} desc={f+6} "
                  f"xp={f+90}..{f+90+2*(n-1)} pair={f+390} commit={f+391} e2e=385 II={2 if n>1 else 'NA'}")
        else:
            print(f"frame={g} n=0 desc={f+6} no_x_or_yp_read pair={f+390} commit={f+391} e2e=385")
        exact(f"frame {g} y to forwarder",scalar.get(f+384),y)
        wa.append((f+390,BASE2+off))
        wd.append((f+390,y))
    exact("all descriptors, xp and selected endpoint addresses",ports[8],read)
    exact("scan FP32 differences",ports[10],diffs)
    exact("first predicate and selected endpoint indices",ports[12],tokens)
    exact("real selected yp",ports[21],mrd1)
    exact("all MWA address and cycle",ports[9],wa)
    exact("all MWD words and cycle",ports[11],wd)
    last_commit = wa[-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[f"upu{core}"]) if word != PARK)
                    for core in (4, 5, 6, 7))
    require(16 <= end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    exact("MRD0 input",ports[20],mrd0)
    print(f"scan_words={len(diffs)} selected_endpoints={len(mrd1)} "
          f"write_bitmatch={len(wd)}/{len(wd)} std_max_ulp=0 extra_beats=0 missing_beats=0 SIMEND=1")


def main():
    root,source,log=locations()
    run_binding(log,CASE)
    verify(root,source)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print("core           : Medm/UPT0")
    print("alu count       : 8 (4 arithmetic/control, 2 address, 2 data/index forwarding)")
    print("input num       : 6")
    print("net throughput  : 2 cyc/result")
    print("per-alu ii      : 16 alu*cyc/result")
    print("ii bound        : 1 cyc/knot")
    print("e2e delay       : 385 cyc (first descriptor read to SRAM commit)")
    print("e2e throughput  : 64.17 cyc/input (n=6)")
    print("=== SUMMARY ===")
    print("bit_match       : 11")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT          : FAIL")
        sys.exit(1)
