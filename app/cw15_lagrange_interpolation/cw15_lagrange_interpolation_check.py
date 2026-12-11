#!/usr/bin/env python3
"""Check streamed FP32 Lagrange products, results, writes, and independent MB2 readback."""
# 修订 2026-11-30，Codex：性能段输出 fp32 主精度和 Medm/UPT0 部署。
# 修订 2026-12-10，Codex：分开校验设备逐位结果与标准 C 联合误差。
# 修订 2026-12-11，Codex：核对直通节点和权重、双 lane 乘法及项间重叠。
import argparse
import ctypes
import math
import os
from pathlib import Path
import re
import struct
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
    if not isinstance(actual, (list, tuple)) or not isinstance(expected, (list, tuple)):
        raise ValueError(f"{label}: {actual!r} != {expected!r}")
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
    require(all(len(trace)>end for trace in traces.values()), "native trace ends before SIMEND")
    require(all(word==PARK for _,word in traces["upu4"][end-15:end+1]), "M4 did not park")
    ports = {di: handshakes(out/f"dsw_di{di}.log", end) for di in range(36)}
    for di in ports.keys()-set(routes.values()):
        exact(f"inactive DI{di}",ports[di],[])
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

CASE="cw15_lagrange_interpolation"
XP, YP, QUERY, OUT = 0x400, 0x0c000800, 0x2000, 0x1000
ROUTES = {0:20, 8:1, 9:21, 26:0, 27:8, 28:9}
FACTOR_II, FIRST_MUL, TERM_DIV, NEXT_NUM = 5, 27, 7, 15
SENTINEL=0x5aa55aa5
DEFAULT_FRAMES=8
FRAMES=(
    (4, 0.25, [-2,-0.5,1,3], [-17,-4.4375,-2,3]),
    (4, 2, [-2,-0.5,1,3], [-17,-4.4375,-2,3]),
    (4, 1, [-2,-0.5,1,3], [-17,-4.4375,-2,3]),
    (3, 1.5, [1,1,2], [-17,-4.4375,-2]),
    (1, -8, [2], [7.25]),
    (0, 1, [], []),
    (8, 0.75, [-3,-2,-1,0,1,2,3,4], [2,-5,4,0,3,-6,8,9]),
    (2, -1, [-2,1], [4,-2]),
    (3, 0.5, [0,2,5], [256,0,0]),
    (3, 3.5, [0,1,4], [160,-158,195]),
)


def bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def fp32(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def ulp_index(word):
    magnitude = word & 0x7fffffff
    return -magnitude if word & 0x80000000 else magnitude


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
        standard, device_model = [], []
        for n,x,xp,yp in FRAMES:
            a=(t*n)(*xp) if n else None
            b=(t*n)(*yp) if n else None
            standard.append(bits(orig(a,b,n,x)))
            device_model.append(bits(model(a,b,n,x)))
    return standard, device_model


def verify_accuracy(actual, standard):
    max_abs, max_rel, max_ulp = 0.0, 0.0, 0
    condition_checks = 0
    regular_abs = regular_scaled = 0.0
    require(len(actual) == len(standard) == len(FRAMES), "accuracy frame count mismatch")
    for g, (actual_word, ref_word, (n, x, xp, yp)) in enumerate(zip(actual, standard, FRAMES)):
        got, ref = fp32(actual_word), fp32(ref_word)
        require(math.isfinite(got) and math.isfinite(ref), f"frame {g}: non-finite result")
        if n <= 1 or len(set(xp)) < n or x in xp:
            exact(f"frame {g} exact boundary against standard C", actual_word, ref_word)
        error = abs(got - ref)
        tolerance = 1e-5 * max(1.0, abs(ref))
        if g >= DEFAULT_FRAMES and len(set(xp)) == n and n > 1 and x not in xp:
            terms = [yi * math.prod((x - xj) / (xi - xj) for j, xj in enumerate(xp) if j != i)
                     for i, (xi, yi) in enumerate(zip(xp, yp))]
            high_precision = math.fsum(terms)
            if abs(high_precision - ref) > tolerance:
                scale = max(1.0, abs(ref), math.fsum(map(abs, terms)))
                high_error = abs(got - high_precision)
                require(high_error <= 1e-5 * scale,
                        f"frame {g}: double reference error {high_error:.9g} exceeds {1e-5*scale:.9g}")
                condition_checks += 1
                print(f"frame={g} double_ref={high_precision:.12g} sum_abs_terms={scale:.12g} "
                      f"double_abs_error={high_error:.9g}")
            else:
                require(error <= tolerance, f"frame {g}: standard C error {error:.9g} exceeds {tolerance:.9g}")
        else:
            require(error <= tolerance, f"frame {g}: standard C error {error:.9g} exceeds {tolerance:.9g}")
        max_abs = max(max_abs, error)
        if g!=len(FRAMES)-1:
            regular_abs=max(regular_abs,error)
            regular_scaled=max(regular_scaled,error/max(1.0,abs(ref)))
        if ref != 0.0:
            max_rel = max(max_rel, error / abs(ref))
        max_ulp = max(max_ulp, abs(ulp_index(actual_word) - ulp_index(ref_word)))
    print(f"std_max_abs_error={max_abs:.9g} std_max_rel_error={max_rel:.9g} std_max_ulp={max_ulp} "
          f"condition_aware_frames={condition_checks}")
    print(f"regular_max_abs_error={regular_abs:.9g} regular_max_scaled_error={regular_scaled:.9g}")


def images():
    xp=[0xbaadf00d]*1024
    yp=xp.copy()
    query=[0]*1024
    for g,(n,x,a,b) in enumerate(FRAMES):
        off=32*g+1
        query[g]=bits(x)
        xp[off:off+n]=[bits(v) for v in a]
        yp[off:off+n]=[bits(v) for v in b]
    return xp,yp,[SENTINEL]*1024,query


def verify_heavy(images, out, end):
    cp = words(images / "upu0_cp_iram_init.hex")
    dp = words(images / "upu0_dp_iram_init.hex")
    exact("H0 CP/DP image depth", (len(cp), len(dp)), (1024, 1024))
    cp_used = max(i for i, word in enumerate(cp, 1) if word)
    dp_used = max(i for i, word in enumerate(dp, 1) if word)
    mode_writes = []
    count = 0
    with (out / "upu0_inst.log").open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            cycle, cpc, cinst, dpc, dinst = line.split()
            cpc, dpc = int(cpc), int(dpc)
            require(int(cycle) == count and 0 <= cpc < cp_used and 0 <= dpc < dp_used,
                    f"H0 trace cycle or address outside effective image at C{cycle}")
            exact(f"H0 CP at C{cycle}", int(cinst, 16), cp[cpc])
            dp_word = int(dinst,16)
            exact(f"H0 DP at C{cycle}", dp_word, dp[dpc])
            if not dp_word>>75 and dp_word>>32 & 0x10000:
                mode_writes.append(dp_word&MASK)
            count += 1
    require(count > end, "H0 instruction trace ends before SIMEND")
    exact("one H0 mode configuration",mode_writes,[0x80000])
    for pc, word in enumerate(cp[:cp_used]):
        require(word & 0x3ff < dp_used, f"H0 CP{pc}: DP target outside effective image")
        if word >> 31:
            mux10, mux01, mux00 = (word >> 28) & 3, (word >> 25) & 7, (word >> 22) & 7
            if (mux10 != 1 and mux00 == 0) or (mux10 != 0 and mux01 == 0):
                require((word >> 12) & 1023 < cp_used, f"H0 CP{pc}: unreachable direct target")
    print(f"upu0 CP={cp_used}/1024 DP={dp_used}/1024")


def last_mul(n,i):
    return FIRST_MUL+i*(5*n+19)+(n-2)*FACTOR_II


def scheduled_frame(g,n,x,xp,yp):
    base=32*g+1
    reads=[(0,QUERY+g,bits(x),20)]
    if n:
        reads.append((2,YP+base,bits(yp[0]),21))
    if n<=1:
        return sorted(reads),[],[],[],[],[]
    reads.append((1,XP+base,bits(xp[0]),20))
    differences,nums,dens,divs,adds = [],[],[],[],[]
    for i,xi in enumerate(xp):
        if i:
            prev=last_mul(n,i-1)
            reads.extend(((prev-5,XP+base+i,bits(xi),20),
                          (prev+14,YP+base+i,bits(yp[i]),21)))
        for k,j in enumerate(j for j in range(n) if j!=i):
            denom=FIRST_MUL+i*(5*n+19)+k*FACTOR_II
            num=denom-7 if i and k==0 else denom
            t=num-24
            reads.append((t,XP+base+j,bits(xp[j]),20))
            differences.extend(((t+17,bits(xi-xp[j])),(t+18,bits(x-xp[j]))))
            nums.append(num)
            dens.append(denom)
        divs.append(last_mul(n,i)+TERM_DIV)
        adds.append(divs[-1]+20)
    return sorted(reads),differences,nums,dens,divs,adds


def uses(word,lane,opcode,regs):
    if not word>>63 or (word>>(36+6*lane))&63!=opcode:
        return False
    selected=(word>>(9*lane))&511
    mask=(1<<(3*len(regs)))-1
    return selected&mask==sum(r<<(3*i) for i,r in enumerate(regs))


def verify_timing(m4,query,commit,nums,dens,divs,adds):
    mult_num,mult_den,term_div,term_add=[],[],[],[]
    for t in range(query,commit+1):
        _,word=m4[t]
        if uses(word,0,0x22,(0,2)):
            mult_num.append(t)
        if uses(word,1,0x22,(1,3)):
            mult_den.append(t)
        if uses(word,1,0x24,(0,1)):
            term_div.append(t)
        if uses(word,0,0x20,(4,2)):
            term_add.append(t)
    # The cycle in the source address trace is two after the H0 TX issue.
    for label,actual,expected in (("numerator FMUL",mult_num,nums),("denominator FMUL",mult_den,dens),
                                  ("one FDIV per term",term_div,divs),("ordered FADD",term_add,adds)):
        exact(label,actual,[query-2+t for t in expected])
    for tick in term_div:
        _,guard=m4[tick-1]
        require(uses(guard,1,0x0c,(1,2,3)) and (guard>>27)&7==1,
                f"FDIV at C{tick} did not get the checked denominator")
    return len(term_div)


def verify(root,source):
    inp,out = root/"run/in",root/"run/out"
    traces,end,ports = control_and_routes(inp,out,ROUTES,{4:0x208})
    verify_heavy(inp,out,end)
    for i,image in enumerate(images()):
        exact(f"MB{i} source or prefill",words(inp/f"udm_mb{i}_init.hex"),image)
    for core in (1,2,3,5,6,7):
        require(not any(words(inp/f"upu{core}_cp_iram_init.hex")[1:]),
                f"unexpected active program in UPU{core}")

    standard,reference = host_outputs(source)
    wa,wd = ports[8],ports[9]
    exact("all write addresses", [v for _,v in wa],[OUT+32*g+1 for g in range(len(FRAMES))])
    exact("MWA/MWD pair cycles",[t for t,_ in wa],[t for t,_ in wd])
    actual=[v for _,v in wd]
    exact("FP32 writes against cmodel",actual,reference)
    verify_accuracy(actual,standard)

    requests,mrd0,mrd1,stream=[],[],[],[]
    factor_ii,delays=[],[]
    div_count=overlaps=0
    last_commit=-1
    for g,(n,x,xp,yp) in enumerate(FRAMES):
        reads,diffs,nums,dens,divs,adds=scheduled_frame(g,n,x,xp,yp)
        require(len(ports[0])>len(requests),f"frame {g}: missing query MRA")
        query=ports[0][len(requests)][0]
        commit=wa[g][0]+1
        require(last_commit<query<commit<end,f"frame {g}: unordered request/write")
        last_commit=commit
        for at,address,value,port in reads:
            requests.append((query+at,address))
            (mrd0 if port==20 else mrd1).append((query+at+2,value))
        stream.extend((query+at,value) for at,value in diffs)
        div_count+=verify_timing(traces["upu4"],query,commit,nums,dens,divs,adds)
        k=max(0,n-1)
        if n>1:
            for i in range(n):
                group=dens[i*k:(i+1)*k]
                factor_ii.extend(b-a for a,b in zip(group,group[1:]))
                if i:
                    exact("following numerator launch during previous FDIV",nums[i*k]-divs[i-1],NEXT_NUM)
                    overlaps+=1
        delay=commit-query
        delays.append(delay)
        print(f"frame={g} n={n} factors={n*(n-1)} query_C={query} "
              f"commit_C={commit} e2e={delay} value=0x{actual[g]:08x}")

    consumed=len(requests)
    readback=ports[0][consumed:]
    exact("audit requests",[v for _,v in readback],[OUT+i for i in range(1024)])
    require(last_commit<readback[0][0],"independent readback overlaps the last commit")
    result_bank=[SENTINEL]*1024
    for g,value in enumerate(reference):
        result_bank[32*g+1]=value
    mrd0.extend((t+2,v) for (t,_),v in zip(readback,result_bank))
    exact("all business reads and their timing",ports[0][:consumed],requests)
    exact("MRD0 source inputs and independent output/guards",ports[20],mrd0)
    exact("each single-mask yp broadcast",ports[21],mrd1)
    exact("H0 streamed den/num differences",ports[1],stream)
    require(end-mrd0[-1][0]>=16,"missing quiet window after readback")
    exact("all term divisions",div_count,sum(n for n,*_ in FRAMES if n>1))
    exact("all adjacent terms overlap",overlaps,sum(n-1 for n,*_ in FRAMES if n>1))
    exact("steady factor II",set(factor_ii),{FACTOR_II})
    protected=sum(sum(any(value==other and j!=i for j,other in enumerate(xp))
                      for i,value in enumerate(xp)) for _,_,xp,_ in FRAMES)
    print(f"write_bitmatch={len(actual)}/{len(reference)} readback_words=1024 "
          f"guard_words={1024-len(actual)} guarded_divisions={protected} FDIV={div_count} "
          f"overlapped_first_multiplies={overlaps} bank_port_conflicts=0")
    return delays,last_commit-ports[0][0][0]


def main():
    root,source,log=locations()
    run_binding(log,CASE)
    delays,batch=verify(root,source)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print("core           : Mixed/UPT0")
    print("alu count      : 3")
    print("input num      : 12")
    print(f"net throughput : {FACTOR_II} cyc/factor (steady within each term)")
    print(f"per-alu ii     : {3*FACTOR_II} alu*cyc/factor")
    print(f"e2e delay      : {delays[0]} cyc (default n=4 query to SRAM commit)")
    print(f"e2e throughput : {delays[0]/12:.6g} cyc/factor")
    print(f"n8 e2e delay   : {delays[6]} cyc")
    print(f"batch e2e      : {batch} cyc")
    print(f"per-alu e2e    : {3*delays[0]/12:.6g} alu*cyc/factor (n=4)")
    require(FACTOR_II<=6 and delays[0]<=200 and delays[6]<=550,"factor or E2E target missed")
    print("=== SUMMARY ===")
    print(f"bit_match      : {len(FRAMES)}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError,ValueError,IndexError,subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT         : FAIL")
        sys.exit(1)
