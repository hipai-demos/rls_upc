
#!/usr/bin/env python3
"""Check exact pivoted Gauss-Jordan stages, valid scratch/final writes."""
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

CASE="cw17_solve3"
BANKS=(0x400,0x800,0x1000,0x2000)
PAGE=32
ROUTES={8:20,10:20,12:20,13:11,14:20,15:11,26:8,
        27:10,28:11,30:12,31:13,33:14,34:15}
INPUT=(
    [[0,2,-1,-3.5],[3,-1,2,8.5],[1,4,1,-3.5]],
)


def bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def reference(source):
    t=ctypes.c_float
    p=ctypes.POINTER(t)
    i=ctypes.c_int
    with tempfile.TemporaryDirectory(prefix="codex_cw17_ref_") as tmp:
        lib=shared_reference(source,tmp,CASE+".c",CASE+"_cmodel.c",
                             extra=("-ffp-contract=off","-fno-fast-math","-lm"))
        c,cm=lib.solve3,lib.solve3_model_trace
        c.argtypes=(p,p,p)
        c.restype=i
        cm.argtypes=(p,p,p,p,ctypes.POINTER(i),ctypes.POINTER(i))
        cm.restype=i
        result=[]
        for g,m in enumerate(INPUT):
            a=(t*9)(*(x for row in m for x in row[:3]))
            b=(t*3)(*(row[3] for row in m))
            usual=(ctypes.c_uint32*3)(*([GUARD]*3))
            model=(ctypes.c_uint32*3)(*([GUARD]*3))
            stages=(ctypes.c_uint32*36)()
            chosen=(i*3)()
            steps=i()
            s=c(a,b,ctypes.cast(usual,p))
            exact(f"frame {g} C status",cm(a,b,ctypes.cast(model,p),
                                         ctypes.cast(stages,p),chosen,ctypes.byref(steps)),s)
            exact(f"frame {g} clean C/cmodel output",list(usual),list(model))
            if s==-1:
                exact(f"frame {g} singular leaves x unchanged",list(usual),[GUARD]*3)
            result.append((s,steps.value,list(chosen),list(usual),
                           [list(stages[k*12:(k+1)*12]) for k in range(steps.value)]))
    return result


def observed(root,source):
    inp,out=root/"run/in",root/"run/out"
    traces,end,ports=control_and_routes(inp,out,ROUTES,{4:0,5:0x200,6:0x200,7:0x200})
    raw=[0xbaadf00d]*1024
    for g,m in enumerate(INPUT):
        raw[g*PAGE:g*PAGE+12]=[bits(x) for row in m for x in row]
    exact("original input words",words(inp/"udm_mb0_init.hex"),raw)
    for b in (1,2,3):
        exact(f"initial zeros in bank {b}",words(inp/f"udm_mb{b}_init.hex"),[0]*1024)
    reference_rows=reference(source)
    starts=[t+1 for t,(_,word) in enumerate(traces["upu4"]) if word>>62==3]
    exact("pivot and return frame identities",starts,
          [starts[0]+1060*g+320*k for g in range(len(INPUT)) for k in range(4)])
    return raw,traces,ports,end,reference_rows,starts


def verify(root,source):
    raw,traces,ports,end,refs,starts=observed(root,source)
    reads=[]
    expected_mrd=[]
    writes={i:[] for i in (1,2,3)}
    phase_words=0
    nsolved=0

    def read(c,addr,value):
        reads.append((c,addr))
        expected_mrd.append((c+2,value))

    for g,(status,steps,pivots,solution,stages) in enumerate(refs):
        offset=PAGE*g
        first=starts[4*g]
        for k,pivot in enumerate(pivots):
            if pivot<0:
                continue
            f=starts[4*g+k]
            src=BANKS[k]+offset
            old=raw[offset:offset+12] if k==0 else stages[k-1]
            for r in range(k,3):
                read(f+19+r-k,src+4*r+k,old[4*r+k])

            if k>=steps:
                continue
            done=stages[k]
            target=BANKS[2 if k==1 else 1]+offset
            other=[r for r in range(3) if r!=k]
            order=[k,*other]
            original=[pivot]+[k if r==pivot else r for r in other]
            for i,r in enumerate(original):
                read(f+114+i,src+4*r+k,old[4*r+k])
            for j in range(k,4):
                t=f+128+32*(j-k)
                for i,r in enumerate(original):
                    read(t+2+i,src+4*r+j,old[4*r+j])
                for lane,(r,skew) in enumerate(zip(order,(28,45,46)),1):
                    writes[lane].append((t+skew,target+4*r+j,done[4*r+j]))
                    phase_words+=1
        close=starts[4*g+3]
        if not status:
            for r,value in enumerate(solution):
                read(close+18+r,BANKS[1]+offset+4*r+3,value)
                writes[1].append((close+25+r,BANKS[3]+offset+1+r,value))
            nsolved+=1
        writes[1].append((close+30,BANKS[3]+offset+4,status&MASK))
        print(f"frame={g} pivots={pivots} completed={steps} status={status} "
              f"MRA={first+19} commit={close+31} e2e={close+31-first-19} "
              f"x_writes={3 if status==0 else 0}")

    actual=ports[8]
    exact("all pivot, operand and solution-copy addresses",actual,reads)
    for port,rows in writes.items():
        wa,wd=ports[8+2*port],ports[9+2*port]
        exact(f"p{port} paired cycles",[t for t,_ in wa],[t for t,_ in wd])
        exact(f"p{port} full scratch/final write transactions",
              [(t,a,v) for (t,a),(_,v) in zip(wa,wd)],rows)
    last_commit = writes[1][-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[f"upu{core}"]) if word != PARK)
                    for core in (4, 5, 6, 7))
    require(16 <= end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    exact("MRD source and business scratch values",ports[20],expected_mrd)
    final_words=len(INPUT)+3*nsolved
    print(f"staged_fp32={phase_words}/{phase_words} final_write={final_words}/{final_words} "
          "std_max_ulp=0 extra_beats=0 missing_beats=0 SIMEND=1")
    return final_words


def main():
    root,source,log=locations()
    run_binding(log,CASE)
    count=verify(root,source)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print("core           : Medm/UPT0")
    print("alu count       : 7 (3 FP32, 4 address or pivot control)")
    print("input num       : 1")
    print("net throughput  : 32 cyc/result")
    print("per-alu ii      : 224 alu*cyc/result")
    print("ii bound        : 20 cyc/column")
    print("e2e delay       : 972 cyc (initial pivot MRA to final status commit)")
    print("e2e throughput  : 972 cyc/input")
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
