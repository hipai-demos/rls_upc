#!/usr/bin/env python3
"""cw16_least_square_linear: formal traffic, independent numerical reference, timing."""
# 修订 2026-11-30，Codex：性能段输出 fp32 主精度和 Medm/UPT0 部署。
import argparse
import ctypes
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

CASE_ID="cw16_least_square_linear"
GUARD=0x5aa55aa5
PARK=0x8a00ffffffffffff
SIMEND=0x1ef00000000
OBSERVE={15}
PITCH = 128
SHAPES = (8,8,4,0,1,64,33)
CORES = (4,5,6,7)
MODES = {4:[0], 5:[0x208], 6:[0x208], 7:[8]+[0,8]*len(SHAPES)}
ROUTES = {26:8,27:9,28:14,10:20,11:21,12:10,13:11,14:12,15:13}
DATA_DI = 14
ALUS = 8
BRANCHES = {32:(39,[n-4 for n in SHAPES if n>=5])}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{label}[{index}]: got {got!r}, expected {want!r}; "
                             f"counts {len(actual)}/{len(expected)}")
    raise ValueError(f"{label}: got {len(actual)} entries, expected {len(expected)}")


def words(path):
    return [int(word, 16) for word in path.read_text(encoding="ascii").split()]


def handshakes(path, last_control_cycle):
    """Read every row, including the quiet tail after the last business write."""
    events = []
    last = -1
    header = None
    with path.open(encoding="ascii") as handle:
        for line in handle:
            if not line.strip():
                continue
            if line.startswith("#"):
                cols = line.lstrip("# ").lower().split()
                if cols in (["cyc", "vld", "data", "rdy"], ["cyc", "data", "vld", "rdy"]):
                    header = cols
                continue
            fields = line.split()
            require(header and len(fields) == 4, f"invalid port format in {path.name}")
            row = dict(zip(header, fields))
            cycle = int(row["cyc"])
            require(cycle == last+1 and row["vld"] in ("0", "1") and row["rdy"] in ("0", "1"),
                    f"incomplete trace or invalid handshake in {path.name} at C{cycle}")
            last = cycle
            if row["vld"] == "1":
                require(row["rdy"] == "1", f"backpressure in {path.name} at C{cycle}")
                events.append((cycle, int(row["data"], 16)))
    require(last >= last_control_cycle, f"{path.name} ends before UCTL")
    return events


def native_trace(path):
    trace = []
    for line in path.read_text(encoding="ascii").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cycle, pc, instruction = line.split()
        require(int(cycle) == len(trace), f"discontinuous {path.name}")
        trace.append((int(pc), int(instruction, 16)))
    require(trace, f"empty {path.name}")
    return trace


def check_targets(name, image):
    used = max((i+1 for i, word in enumerate(image) if word), default=0)
    require(0 < used <= 1024, f"{name}: invalid image extent {used}")
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not word >> 63:
            continue
        test = (word >> 61) & 1
        destination = (word >> 48) & 511
        if ((word >> 59) & 3) == 2:
            targets.add(pc + destination if test else destination)
        if test and ((word >> 57) & 3) == 2:
            targets.add(destination)
    require(all(0 <= address < used for address in targets), f"{name}: branch outside image")
    return used, sorted(targets)


def check_loops(trace):
    """Verify every taken CNT0 exit against its actual count/mask and both backedge forms."""
    completed = {pc: [] for pc in BRANCHES}
    pending = {pc: 0 for pc in BRANCHES}
    start = span = None
    mask = 0
    for cycle, (pc, word) in enumerate(trace):
        if word >> 63 == 0 and (word >> 37) & 31 == 0:
            reg, value = (word >> 32) & 31, word & 0xffffffff
            if reg == 0:
                span = (value >> 16) - (value & 65535)
            elif reg == 2 and value & 1:
                start = cycle
            elif reg == 3:
                mask = value
        if pc not in BRANCHES:
            continue
        exit_pc, _ = BRANCHES[pc]
        require(mask == 1 and (word >> 61) & 1 and start is not None and span is not None,
                f"wrong CNT0 predicate at PC{pc}, C{cycle}")
        pending[pc] += 1
        next_pc = trace[cycle+1][0]
        carry = start + span + 3
        if next_pc == exit_pc:
            require(cycle == carry, f"PC{pc}: exit C{cycle}, expected carry C{carry}")
            completed[pc].append(pending[pc])
            pending[pc] = 0
        elif ((word >> 59) & 3) == 1:
            require(next_pc == pc and cycle < carry, f"PC{pc}: invalid single-word loop")
        else:
            period = exit_pc - pc
            path = [location for location,_ in trace[cycle+1:cycle+period+1]]
            exact(f"PC{pc}: full periodic body and backedge",path,list(range(pc+1,exit_pc))+[pc])
            back = trace[cycle+period-1][1]
            require(cycle < carry and ((back >> 61) & 1) == 0 and
                    ((back >> 59) & 3) == 2 and ((back >> 48) & 511) == pc,
                    f"PC{pc}: invalid carry phase or unconditional backedge")
    for pc, (_, counts) in BRANCHES.items():
        exact(f"CNT0 at PC{pc}", completed[pc], counts)
        require(not pending[pc], f"PC{pc}: not drained at end of trace")
    return completed


def checked_programs(images, out):
    traces = {}
    ctl = None
    count = 0
    for upt in range(4):
        prefix = "" if upt == 0 else f"upt{upt}_"
        for unit in ("uctl", "dsw", "tpu", *(f"upu{c}_cp" for c in range(8)),
                     *(f"upu{c}_dp" for c in range(8))):
            name = prefix + unit
            image = words(images / f"{name}_iram_init.hex")
            require(len(image) == 1024, f"{name}: IRAM image must contain 1024 words")
            count += 1
            if unit == "tpu" or unit.endswith("_dp"):
                require(not any(image), f"{name}: unused IRAM has active instructions")
                continue
            engine = unit.removesuffix("_cp")
            active = upt == 0 and (engine in ("dsw", "uctl") or
                                   engine in {f"upu{c}" for c in CORES})
            if not active:
                parked = 0x81c00000 if engine in ("upu0", "upu1", "upu2", "upu3") else PARK
                require(image[0] == parked and not any(image[1:]), f"{name}: not parked")
                continue
            used, targets = check_targets(name, image)
            trace = native_trace(out / f"{engine}_inst.log")
            require(all(0 <= pc < used and word == image[pc] for pc, word in trace),
                    f"{name}: executed image differs from the assembled image")
            if unit == "uctl":
                ends = [i for i, (_, w) in enumerate(trace) if w == SIMEND]
                require(len(ends) == 1 and all(w == PARK for _, w in trace[ends[0]+1:]),
                        "UCTL must execute one SIMEND followed by quiet park")
                ctl = len(trace)-1, ends[0]
                print(f"UCTL IRAM={used}/1024 SIMEND=C{ends[0]}")
            elif unit == "dsw":
                packed = sum((word & 0xffffffff) << (32*i) for i, word in enumerate(image[:14]))
                want = sum((di+1) << (6*do) for do, di in ROUTES.items())
                require(packed == want and all(w >> 32 == 0x10+i for i,w in enumerate(image[:14]))
                        and image[14] == PARK and all(pc == 14 for pc,_ in trace[14:]),
                        "unexpected or changing DSW route")
                print(f"DSW IRAM={used}/1024 static_routes={ROUTES}")
            else:
                core = int(engine[3:])
                modes = [w & 0xffffffff for _, w in trace if w >> 32 == 15]
                exact(f"M{core} lane modes", modes, MODES[core])
                traces[core] = trace
                groups = check_loops(trace)
                print(f"M{core} IRAM={used}/1024 direct_targets={targets} CNT0={groups}")
    require(count == 76 and ctl is not None, "incomplete IRAM or missing control trace")
    return traces, ctl



def fpword(v):
    return struct.unpack("<I",struct.pack("<f",v))[0]


def fixture_banks():
    x0 = [-3.25,-2,-1.25,0,0.5,1.75,3,4.25]
    y0 = [6.125,4.25,3.125,1.25,0.5,-1.375,-3.25,-5.125]
    x1 = [-2.1,-1.6,-0.35,0.2,1.4,1.9,3.2,4.1]
    y1 = [1.7,1.0,-0.2,-0.8,-2.6,-2.1,-4.4,-5.05]
    x,y = [0]*1024,[0]*1024
    for g,n in enumerate(SHAPES):
        for i in range(n):
            if g==0: a,b=x0[i],y0[i]
            elif g==1: a,b=x1[i],y1[i]
            elif g==2: a,b=1,(-2,3,1,6)[i]
            elif g==4: a,b=-2.125,4.5
            else: a,b=((37*i+11*g)%83-41)/13.0,((29*i+7*g)%101-50)/19.0
            x[PITCH*g+1+i],y[PITCH*g+1+i]=fpword(a),fpword(b)
    return x,y

def reference(source_dir,banks):
    """Return independently computed C coefficients and ordered per-sample golden words."""
    u32=ctypes.c_uint32
    ptr=ctypes.POINTER(ctypes.c_float)
    x,y=[(u32*1024)(*v) for v in banks]
    refs,all_steps=[],[]
    with tempfile.TemporaryDirectory(prefix="codex_cw16_ref_") as tmp:
        so=Path(tmp)/"reference.so"
        subprocess.run(["/usr/bin/gcc","-std=c11","-O2","-ffp-contract=off","-fno-fast-math",
            "-Wall","-Wextra","-Werror","-DCASE_NO_MAIN","-fPIC","-shared",
            str(source_dir/(CASE_ID+".c")),str(source_dir/(CASE_ID+"_cmodel.c")),"-o",str(so)],check=True)
        api=ctypes.CDLL(str(so))
        standard=api.least_square_linear
        standard.argtypes=[ptr,ptr,ctypes.c_int,ptr,ptr]; standard.restype=None
        model=api.cw16_least_square_linear_cmodel
        model.argtypes=standard.argtypes+[ptr]; model.restype=None
        for g,n in enumerate(SHAPES):
            b=g*PITCH+1
            args=[ctypes.cast(ctypes.byref(image,b*4),ptr) for image in (x,y)]+[n]
            out=(u32*2)(GUARD,GUARD); cmp=(u32*2)(GUARD,GUARD)
            target=lambda arr:[ctypes.cast(ctypes.byref(arr,4*j),ptr) for j in (0,1)]
            steps=(u32*max(1,6*n))()
            standard(*args,*target(out))
            model(*args,*target(cmp),ctypes.cast(steps,ptr))
            exact(f"cmodel vs standard C group {g}",list(cmp),list(out))
            if g in (2,3,4): exact("degenerate coefficients",list(out),[0,0])
            refs.extend((b+j,out[j]) for j in (0,1))
            all_steps.append([tuple(steps[6*i:6*i+6]) for i in range(n)])
    return refs,all_steps

def addresses(groups):
    frames=[]
    for g,n in enumerate(SHAPES):
        b=PITCH*g
        frames.append([0x0c000c00+b+1+i for i in range(n)])
    return frames


def as_float(u):
    return struct.unpack("<f",u.to_bytes(4,"little"))[0]


def tail_events(start,sums,n):
    """Independent binary32 replay of the fixed tail. Final golden still comes from clean C."""
    sx,sy,sxx,sxy=map(as_float,sums)
    rounded=lambda v:as_float(fpword(v))
    p,q=rounded(n*sxx),rounded(sx*sx)
    r,u=rounded(n*sxy),rounded(sx*sy)
    den,num=rounded(p-q),rounded(r-u)
    pred=fpword(den)&0x7fffffff
    safe_den=den if pred else 1.0
    safe_n=float(n) if pred else 1.0
    a=rounded(num/safe_den)
    ax=rounded(a*sx); residual=rounded(sy-ax); b=rounded(residual/safe_n)
    data=[(6,fpword(p)),(7,fpword(q)),(8,fpword(r)),(9,fpword(u)),
          (16,fpword(den)),(17,fpword(num)),(26,pred),(30,fpword(safe_den)),
          (31,fpword(safe_n)),(51,fpword(a)),(56,fpword(ax)),(63,fpword(residual)),
          (83,fpword(b)),(91,fpword(a if pred else 0.0)),(92,fpword(b if pred else 0.0))]
    return [(start+offset,word) for offset,word in data]


def verify_pipeline(traces,ports,banks,refs,steps_by_frame,per_frame,reads,wa):
    observed={di:[] for di in (10,11,12,13,15)}
    div_cycles=[]; representative=None; rp=0
    for g,(n,steps) in enumerate(zip(SHAPES,steps_by_frame)):
        rs=reads[rp:rp+n]; rp+=n
        a_write,b_write=wa[2*g:2*g+2]
        require(b_write[0]==a_write[0]+1,"a,b write pairing/order")
        solve=a_write[0]-93
        div_cycles.extend([solve+30,solve+62])
        sums=steps[-1][2:] if n else (0,0,0,0)
        tail=tail_events(solve,sums,n)
        exact("tail vs independent golden",[tail[-2][1],tail[-1][1]],[v for _,v in refs[2*g:2*g+2]])
        observed[15].extend(tail)
        for (t,addr),w in zip(rs,steps):
            xx,xy,sx,sy,sxx,sxy=w
            observed[10].extend([(t+7,banks[0][addr&1023]),(t+12,xx)])
            observed[11].extend([(t+7,banks[1][addr&1023]),(t+12,xy)])
            observed[12].extend([(t+19,sx),(t+24,sxx)])
            observed[13].extend([(t+19,sy),(t+24,sxy)])
        if not n:
            print(f"group={g} n=0 reads=0 coefficients=+0,+0 a_pair={a_write[0]} b_commit={b_write[0]+1}")
            continue
        gaps=[b[0]-a[0] for a,b in zip(rs,rs[1:])]
        exact("sample read intervals",gaps,[7]*(n-1))
        t0=rs[0][0]-2; last=rs[-1][0]-2
        for core,tr in traces.items():
            flight=tr[t0:last+30]
            require(len(flight)==7*(n-1)+30 and all(w>>63 for pc,w in flight),
                    f"M{core}: missing flight slots or REG in sample loop")
        for (t,_),w in zip(rs,steps):
            t-=2
            # Register capture for four independent ordered FADDS streams.
            for shift,d0,d1 in [(19,0,1),(24,2,3)]:
                ins=traces[6][t+shift][1]
                require((ins>>18)&7==d0 and (ins>>27)&7==d1,"FADD retirement destination")
        elapsed=b_write[0]+1-rs[0][0]
        require(elapsed==7*(n-1)+(133 if n>=5 else 131),"fit latency or reduction-tail barrier")
        print(f"group={g} n={n} first={rs[0][0]} last_read={rs[-1][0]} solve={solve} "
              f"a_pair={a_write[0]} b_commit={b_write[0]+1} e2e={elapsed} sample_gaps={sorted(set(gaps))} "
              f"intervals={len(gaps)} coeff_gap=1")
        if g==0: representative=elapsed,gaps[0]
    for port,expected in observed.items():
        exact(f"DI{port} full intermediate values and timing",ports[port],expected)
    real_div=[cycle for cycle,(_,w) in enumerate(traces[7])
              if w>>63 and ((w>>36)&63)==36 and (w&7)!=7]
    exact("two actual FDIV issues per fit",real_div,div_cycles)
    print(f"sample_products={2*rp} ordered_prefixes={4*rp} FDIV_issues={len(real_div)} "
          f"FP32_C_vs_cmodel={len(refs)}/{len(refs)} max_ulp=0 max_abs=0")
    return representative

def run_binding(console):
    text=console.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*"+CASE_ID+r"\s*$",text,re.M),
            f"{console}: not a run of {CASE_ID}")
    require(re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$",text,re.M)
            and ">> Simulation Start" in text and ">> Simulation End" in text,
            "missing model or simulation completion")
    execution=text.split("======== [4/5] run_sim ========",1)[-1].split("======== [5/5]",1)[0]
    require(not re.search(r"%Error|%Warning|FATAL|Assertion failed|Reached max sim time|not found",
                          execution,re.I),"simulation diagnostic")


def verify(work,source_dir):
    images,out=work/"run/in",work/"run/out"
    traces,(last,end)=checked_programs(images,out)
    banks=fixture_banks()
    for bank,expected in enumerate(banks):
        exact(f"MB{bank} original input",words(images/f"udm_mb{bank}_init.hex"),expected)
    exact("output prefill",words(images/"udm_mb2_init.hex"),[0]*1024)
    refs,groups=reference(source_dir,banks)
    ports={di:handshakes(out/f"dsw_di{di}.log",last) for di in set(ROUTES.values()) | OBSERVE}
    for do in (26,27,28):
        exact(f"DI{ROUTES[do]} to UDM DO{do}",handshakes(out/f"dsw_do{do}.log",last),ports[ROUTES[do]])
    req,wa,wd=ports[8],ports[9],ports[DATA_DI]
    exact("all business write addresses",[a for t,a in wa],[0x1000+offset for offset,v in refs])
    exact("paired write cycles",[t for t,v in wd],[t for t,a in wa])
    exact("all business write words",[v for t,v in wd],[v for offset,v in refs])
    per_frame=addresses(groups)
    business=[a for frame in per_frame for a in frame]
    exact("all input MRA",[a for t,a in req],business)
    reads = req
    last_commit = wa[-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(trace) if word != PARK)
                    for trace in traces.values())
    require(16 <= end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    samples=[(t+2,banks[0][a&1023]) for t,a in reads]
    exact("MRD0 raw input",ports[20],samples)
    if len(banks)==2:
        exact("MRD1 raw y",ports[21],[(t+2,banks[1][a&1023]) for t,a in reads])
    result=verify_pipeline(traces,ports,banks,refs,groups,per_frame,reads,wa)
    print(f"whole first_MRA={reads[0][0]} last_commit={wa[-1][0]+1} e2e={wa[-1][0]+1-reads[0][0]}")
    print(f"write_bitmatch={len(refs)}/{len(refs)} "
          "extra_beats=0 missing_beats=0 stalled_business_beats=0 SIMEND=1")
    return len(refs),result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,help="optional archive directory")
    parser.add_argument("--run-dir",type=Path,help="archive containing run/in and run/out")
    args=parser.parse_args()
    if args.directory and args.run_dir: parser.error("choose one run directory")
    source=Path(__file__).resolve().parent
    selected=args.run_dir or args.directory
    if selected:
        work=selected.resolve()
        if (work/(CASE_ID+".c")).is_file(): source=work
        console=work/"run/out/run_sim.log"
    else:
        work=next(p for p in source.parents if (p/"run_all.py").is_file())
        console=Path(os.environ.get("PUT_CASE_LOG",work/"run/out/run_sim.log"))
    run_binding(console)
    count,(delay,ii)=verify(work,source)
    print("=== PERFORMANCE (8 sample pairs / UPT0) ===")
    print("dtype          : fp32")
    print("core           : Medm/UPT0")
    print("alu count       : 8 (M4 address; M5 products; M6 sums; M7 solve/forward)")
    print("input num       : 8")
    print(f"net throughput  : {ii} cyc/result (representative)")
    print(f"per-alu ii      : {ii * 8:.4g} alu*cyc/result")
    print(f"e2e delay       : {delay} cyc (first MRA to final b commit)")
    print(f"e2e throughput  : {delay/8:.4g} cyc/input")
    print("=== SUMMARY ===")
    print(f"bit_match       : {count}")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,IndexError,subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT          : FAIL")
        sys.exit(1)
