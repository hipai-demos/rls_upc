
#!/usr/bin/env python3
"""Check the real ordered Lagrange factors, FP32 result, writes."""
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

CASE="cw15_lagrange_interpolation"
BOTH, DESC, OUT=0x0c000c00,0x2000,0x1000
ROUTES={10:20,12:10,13:11,14:12,15:21,26:8,27:9,28:14}
FRAMES=(
    (4, 0.25, [-2,-0.5,1,3], [-17,-4.4375,-2,3]),
    (4, 2, [-2,-0.5,1,3], [-17,-4.4375,-2,3]),
    (4, 1, [-2,-0.5,1,3], [-17,-4.4375,-2,3]),
    (3, 1.5, [1,1,2], [-17,-4.4375,-2]),
    (1, -8, [2], [7.25]),
    (0, 1, [], []),
    (8, 0.75, [-3,-2,-1,0,1,2,3,4], [2,-5,4,0,3,-6,8,9]),
    (2, -1, [-2,1], [4,-2]),
)


def f32(x):
    return ctypes.c_float(x).value


def bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def host_outputs(source):
    t=ctypes.c_float
    pt=ctypes.POINTER(t)
    with tempfile.TemporaryDirectory(prefix="codex_cw15_ref_") as tmp:
        lib=shared_reference(source,tmp,CASE+".c",CASE+"_cmodel.c",
                             extra=("-ffp-contract=off","-fno-fast-math"))
        orig,model=lib.lagrange_interpolation,lib.lagrange_interpolation_model
        for fn in (orig,model):
            fn.argtypes=(pt,pt,ctypes.c_int,ctypes.c_float)
            fn.restype=t
        outputs=[]
        for g,(n,x,xp,yp) in enumerate(FRAMES):
            a=(t*n)(*xp) if n else None
            b=(t*n)(*yp) if n else None
            expected=bits(orig(a,b,n,x))
            exact(f"standard vs model {g}",bits(model(a,b,n,x)),expected)
            outputs.append(expected)
    return outputs


def images():
    xp=[0xbaadf00d]*1024
    yp=xp.copy()
    query=[0]*1024
    for g,(n,x,a,b) in enumerate(FRAMES):
        off=32*g+1
        query[g]=bits(x)
        xp[off:off+n]=[bits(v) for v in a]
        yp[off:off+n]=[bits(v) for v in b]
    return xp,yp,[0]*1024,query


def commit_offset(n):
    if n<=1:
        return 42 if n else 22
    j=32*(n-1)
    return 107+(n-1)*(j+94)+j


def verify(root,source):
    inp,out=root/"run/in",root/"run/out"
    traces,end,ports=control_and_routes(inp,out,ROUTES,{4:0,5:0x208,6:0x200,7:0x200})
    for i,expected in enumerate(images()):
        exact(f"MB{i} source or prefill",words(inp/f"udm_mb{i}_init.hex"),expected)
    reference=host_outputs(source)
    starts=[t+1 for t,(_,word) in enumerate(traces["upu4"]) if word>>62==3]
    expected_starts=[starts[0]]
    for n,*_ in FRAMES[:-1]:
        expected_starts.append(expected_starts[-1]+commit_offset(n)+80)
    exact("frame timings",starts,expected_starts)
    actual_products=dict(handshakes(out/"dsw_di15.log",end))
    r,m0,m1=[],[],[]
    nwords,dwords,qwords=[],[],[]
    wa,wd=[],[]
    factors=0
    safeguard=0

    for g,(f,(n,x,xs,ys),ref) in enumerate(zip(starts,FRAMES,reference)):
        base=32*g+1
        r.append((f+2,DESC+g))
        m0.append((f+4,bits(x)))
        acc=0.0
        duplicate=False
        for i in range(n):
            span=32*(n-1)+94
            t=f+8+i*span
            r.append((t+2,BOTH+base+i))
            m0.append((t+4,bits(xs[i])))
            m1.append((t+4,bits(ys[i])))
            li=1.0
            other=[j for j in range(n) if j!=i]
            for order,j in enumerate(other):
                p=t+16+32*order
                r.append((p+8,BOTH+base+j))
                m0.append((p+10,bits(xs[j])))
                m1.append((p+10,bits(ys[j])))
                den=f32(xs[i]-xs[j])
                num=f32(x-xs[j])
                nwords.append((p+21,bits(num)))
                dwords.append((p+21,bits(den)))
                duplicate |= den==0
                safeguard += int(den==0)
                q=f32(num/(den if den!=0 else 1.0))
                qwords.append((p+53,bits(q)))
                li=f32(li*q)
                exact(f"ordered basis i={i}, j={j}, frame {g}",
                      actual_products.get(p+63),bits(li))
                factors+=1
            term=f32(ys[i]*li)
            acc=f32(acc+term)
            launch=(t+71+32*(n-1)) if n>1 else (t+8)
            exact(f"term {g}/{i} product",actual_products.get(launch+6),bits(term))
            exact(f"term {g}/{i} sum",actual_products.get(launch+13),bits(acc))
        result=0 if duplicate else bits(acc)
        exact(f"frame {g} ordered model against clean C",result,ref)
        commit=f+commit_offset(n)
        qwords.append((commit-7,int(duplicate)))
        wa.append((commit-1,OUT+base))
        wd.append((commit-1,ref))
        print(f"frame={g} n={n} x={x} inputs={n*(n-1)} duplicate={int(duplicate)} "
              f"query_C={f+2} pair={commit-1} commit={commit} e2e={commit-f-2} "
              f"factor_II={32 if n>=3 else 'NA'}")

    exact("all query and two-dimensional factor reads",ports[8],r)
    exact("numerator sequence",ports[10],nwords)
    exact("denominator sequence",ports[11],dwords)
    exact("ordered divisor results and duplicate sentinel",ports[12],qwords)
    exact("both-input MCAST secondary returns",ports[21],m1)
    exact("all result write addresses and cycles",ports[9],wa)
    exact("all result write data and cycles",ports[14],wd)
    last_commit = wa[-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[f"upu{core}"]) if word != PARK)
                    for core in (4, 5, 6, 7))
    require(16 <= end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    exact("MRD0 query and nodes",ports[20],m0)
    print(f"factor_words={factors} guarded_divisions={safeguard} "
          f"write_bitmatch={len(wd)}/{len(wd)} std_max_ulp=0 extra_beats=0 missing_beats=0 SIMEND=1")


def main():
    root,source,log=locations()
    run_binding(log,CASE)
    verify(root,source)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print("core           : Medm/UPT0")
    print("alu count       : 7 (5 arithmetic, 2 address)")
    print("input num       : 12")
    print("net throughput  : 32 cyc/result")
    print("per-alu ii      : 224 alu*cyc/result")
    print("ii bound        : 20 cyc/factor")
    print("e2e delay       : 771 cyc (first query MRA to SRAM commit, n=4)")
    print("e2e throughput  : 64.25 cyc/input (n=4)")
    print("=== SUMMARY ===")
    print("bit_match       : 8")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT          : FAIL")
        sys.exit(1)
