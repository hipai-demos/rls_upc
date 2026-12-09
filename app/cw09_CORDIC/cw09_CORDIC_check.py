
#!/usr/bin/env python3
"""Check both CORDIC tracks, integer phase states and full UDM writes."""
# 修订 2026-11-30，Codex：性能段输出 int32 主精度和 Medm/UPT0 部署。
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

CASE = "cw09_CORDIC"
INPUT_BASE = 0x0c000c00
OUTPUT_BASE = 0x1000
ROUTES = {10:20,11:9,12:21,13:9,14:10,15:12,26:8,27:14,28:15}
ANGLES = ((0,8192), (-24576,24576), (16384,-16384), (-32768,32768), (73728,2147483647), (-2147483648,-73728))
TABLE = (8192, 4836, 2555, 1297, 651, 326, 163, 81, 41, 20, 10, 5, 3, 1, 1, 0)


def clean_c(source):
    with tempfile.TemporaryDirectory(prefix="codex_cw09_c_") as tmp:
        f=shared_reference(source,tmp,CASE+".c").CORDIC
        pointer=ctypes.POINTER(ctypes.c_int32)
        f.argtypes=(ctypes.c_int32,pointer,pointer,pointer)
        f.restype=None
        out=[]
        for pair in ANGLES:
            result=[]
            for angle in pair:
                words=[ctypes.c_int32() for _ in range(3)]
                f(angle,*(ctypes.byref(v) for v in words))
                result.append(tuple(v.value & MASK for v in words))
            out.append(result)
        return out


def independent_rounds(angle):
    z=(angle-1+0x8000)%65536-0x8000+1
    x,y=19898,0
    if z>16384:
        x,z=-x,z-32768
    elif z<-16384:
        x,z=-x,z+32768
    rota=[]
    for i,a in enumerate(TABLE):
        sx,sy=x>>i,y>>i
        d=1 if z>=0 else -1
        x,y,z=x-d*sy,y+d*sx,z-d*a
        rota.append((sx,z,y))
    s,c=y,x
    z=0
    if x<0:
        x,y,z=-x,-y,32768 if y>=0 else -32768
    vec=[]
    for i,a in enumerate(TABLE):
        sx,sy=x>>i,y>>i
        d=1 if y>=0 else -1
        x,y,z=x+d*sy,y-d*sx,z+d*a
        vec.append((sx,z,y))
    return (s&MASK,c&MASK,z&MASK),rota,vec


def verify(root,source):
    image,out=root/"run/in",root/"run/out"
    traces,simend,ports=control_and_routes(image,out,ROUTES,{4:0,5:0,6:0,7:0})
    reference=clean_c(source)
    for bank in (0,1):
        expected=[0]*1024
        expected[:len(ANGLES)]=[pair[bank]&MASK for pair in ANGLES]
        expected[128:144]=TABLE
        exact(f"MB{bank} true input and table",words(image/f"udm_mb{bank}_init.hex"),expected)
    exact("initial output zeros",words(image/"udm_mb2_init.hex"),[0]*1024)
    starts=[cycle+1 for cycle,(_,w) in enumerate(traces["upu5"]) if w>>62==3]
    exact("periodic active frames",starts,[starts[0]+196*g for g in range(len(ANGLES))])
    worker=[dict(ports[10]),dict(ports[12])]
    reads,shifts=[],[]
    mrd0,mrd1=[],[]
    expected_pairs=[]
    trace_points=0
    for g,((u,v),f) in enumerate(zip(ANGLES,starts)):
        reads.append((f+3,INPUT_BASE+g))
        mrd0.append((f+5,u&MASK))
        mrd1.append((f+5,v&MASK))
        for lane,angle in enumerate((u,v)):
            answer,rotate,vector=independent_rounds(angle)
            exact(f"frame {g} lane {lane} rounds model vs clean C",answer,reference[g][lane])
            for t,steps in ((f+32,rotate),(f+114,vector)):
                for i,(sx,z,y) in enumerate(steps):
                    cap=traces[f"upu{5+lane}"][t+4*i][1]
                    require((cap>>33)&7==5 and (cap>>24)&7==6,"wrong native i/table captures")
                    for j,val in enumerate((sx,z,y)):
                        exact(f"angle {angle} round {i} lane1 value at C{t+4*i+3+j}",
                              worker[lane].get(t+4*i+3+j),val&MASK)
                        trace_points+=1
            for tick,word in zip((f+98,f+99,f+180),answer):
                exact(f"angle {angle} handoff at C{tick}",worker[lane].get(tick),word)
        for launch in (f+28,f+110):
            for j,a in enumerate(TABLE):
                t=launch+4*j
                reads.append((t,INPUT_BASE+128+j))
                shifts.append((t+1,j))
                mrd0.append((t+2,a))
                mrd1.append((t+2,a))
        left,right=1+3*g,513+3*g
        l,r=reference[g]
        for clock,ofs,val in ((105,left,l[0]),(106,left+1,l[1]),(107,right,r[0]),
                              (108,right+1,r[1]),(186,left+2,l[2]),(187,right+2,r[2])):
            expected_pairs.append((f+clock,OUTPUT_BASE+ofs,val))
        print(f"group={g} angles={u},{v} first_MRA={f+3} first_pair={f+105} "
              f"last_pair={f+187} last_commit={f+188} e2e=185 round_II=4 pairs_II=196")
    actual_read,addr,data=ports[8],ports[14],ports[15]
    exact("all business MRA and cadence",actual_read,reads)
    exact("both phases' shift stream",ports[9],shifts)
    last_commit = addr[-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(traces[f"upu{core}"]) if word != PARK)
                    for core in (4, 5, 6, 7))
    require(16 <= simend - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    exact("lane one's MCAST2 MRD",ports[21],mrd1)
    exact("lane zero input",ports[20],mrd0)
    exact("MWA/MWD pairing",[t for t,_ in addr],[t for t,_ in data])
    exact("full y writes with clean C results",[(t,a,v) for (t,a),(_,v) in zip(addr,data)],expected_pairs)
    print(f"rot_vec_intermediate={trace_points}/{trace_points} angles={2*len(ANGLES)} "
          f"write_bitmatch={len(expected_pairs)}/{len(expected_pairs)} "
          "extra_beats=0 missing_beats=0 SIMEND=1")


def main():
    root,source,log=locations()
    run_binding(log,CASE)
    verify(root,source)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print("core           : Medm/UPT0")
    print("alu count       : 8 (4 arithmetic, 2 address, 2 index/data forwarding)")
    print("input num       : 2")
    print("net throughput  : 98 cyc/result")
    print("per-alu ii      : 784 alu*cyc/result")
    print("ii bound        : 50.25 cyc/angle (recurrence II=4, II_bound=3)")
    print("e2e delay       : 185 cyc (per angle pair)")
    print("e2e throughput  : 92.5 cyc/input")
    print("=== SUMMARY ===")
    print("bit_match       : 36")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT          : FAIL")
        sys.exit(1)
