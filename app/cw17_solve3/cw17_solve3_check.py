
#!/usr/bin/env python3
"""Check on-chip Gauss-Jordan, writes, and independent MB3 readback."""
# 修订 2026-11-30，Codex：性能段输出 fp32 主精度和 Medm/UPT0 部署。
# 修订 2026-12-11，Codex：核对双 Medm 的阶段事务、融合位型及主元预取。
import argparse
import ctypes
from dataclasses import dataclass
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
GUARD = 0x5AA55AA5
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
    for unit in (f"upu{core}" for core in modes):
        require(all(word==PARK for _,word in traces[unit][end-15:end+1]),f"{unit}: missing park window")
    ports = {di: handshakes(out/f"dsw_di{di}.log", end) for di in range(36)}
    for di in ports.keys()-set(routes.values()):
        exact(f"unused source DI{di}", ports[di], [])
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


CASE = "cw17_solve3"
IN, OUT, PAGE = 0x400, 0x2000, 32
DESC_MASK = 0x0c700000
DESC_OUT = 0x0c100000
OUT_TABLE = 32
COLUMN_II = 6
ROUTES = {8:20, 10:20, 11:9, 26:8, 27:30, 28:9, 30:31, 31:10, 33:32, 34:11}

INPUT=(
    [[0,2,-1,-3.5],[3,-1,2,8.5],[1,4,1,-3.5]],
    [[1,2,3,-3.5],[2,4,6,8.5],[0,1,1,-3.5]],
    [[1,0,0,2],[0,1,0,-4],[0,0,1,1.5]],
    [[4,1,1,3],[-4,0,2,-5],[1,5,1,8]],
    [[0,1,2,1],[1e-9,3,4,2],[-2e-9,5,6,3]],
    [[2,1,0,1],[4,2,1,2],[0,0,1,3]],
    [[1e-8,0,0,2e-8],[0,2,0,-3],[0,0,3,6]],
)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def fp32(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]



@dataclass(frozen=True)
class Frame:
    status: int
    pivots: tuple
    stages: tuple
    clean: tuple
    fused: tuple


@dataclass(frozen=True)
class Access:
    address: int
    value: int = 0
    scratch_stage: int = -1
    kind: str = ""
    writes: tuple = ()


def input_frames(root):
    raw = root/"run/cw17_raw.hex"
    if raw.is_file():
        data = words(raw)
        exact("raw fixture length",len(data),12*len(INPUT))
        return [data[i:i+12] for i in range(0,len(data),12)]
    return [[bits(x) for row in matrix for x in row] for matrix in INPUT]


def reference(source, frames):
    f, i, u = ctypes.c_float, ctypes.c_int, ctypes.c_uint32
    p = ctypes.POINTER(f)
    with tempfile.TemporaryDirectory(prefix="codex_cw17_ref_") as tmp:
        lib = shared_reference(source,tmp,CASE+".c",CASE+"_cmodel.c",
                               extra=("-ffp-contract=off","-fno-fast-math","-lm"))
        standard, model = lib.solve3, lib.solve3_model_trace
        standard.argtypes, standard.restype = (p,p,p), i
        model.argtypes, model.restype = (p,p,p,p,ctypes.POINTER(i),ctypes.POINTER(i)), i
        outputs = []
        for g, words_in in enumerate(frames):
            a,b = (u*9)(*(w for j,w in enumerate(words_in) if j%4!=3)), (u*3)(*words_in[3::4])
            a,b = ctypes.cast(a,p),ctypes.cast(b,p)
            clean, fused, stages = (u*3)(*([GUARD]*3)), (u*3)(*([GUARD]*3)), (u*36)()
            pivots, steps = (i*3)(), i()
            status = standard(a,b,ctypes.cast(clean,p))
            model_status = model(a,b,ctypes.cast(fused,p),ctypes.cast(stages,p),pivots,ctypes.byref(steps))
            exact(f"frame {g} standard C / cmodel status",model_status,status)
            if status:
                exact(f"frame {g} C and cmodel preserve x",
                      (list(clean),list(fused)),([GUARD]*3,[GUARD]*3))
            outputs.append(Frame(status,tuple(p for p in pivots if p>=0),
                                 tuple(tuple(stages[12*k:12*k+12]) for k in range(steps.value)),
                                 tuple(clean),tuple(fused)))
        return outputs


def scratch(stage,row,col):
    rows = [stage]+[r for r in range(3) if r!=stage]
    bank = 4+3*(stage%2)+rows.index(row)
    return (IN<<bank)+col


def descriptor_start(stage):
    return sum(2*(3-k) for k in range(stage))


def expected_images(inp, frames):
    banks = {bank:[GUARD if 3<=bank<=9 else 0]*1024 for bank in range(13)}
    banks[0] = [0xbaadf00d]*1024
    for g, data in enumerate(frames):
        banks[0][g*PAGE:g*PAGE+12] = data
        for x in range(4):
            banks[10][OUT_TABLE+4*g+x] = OUT+PAGE*g+x+1
    for k in range(3):
        first = descriptor_start(k)
        for c in range(k+1,4):
            index = first+c-k-1
            banks[10][index] = scratch(k,k,c)
            for bank,r in zip((11,12),(r for r in range(3) if r!=k)):
                banks[bank][index+3-k] = scratch(k,r,c)
    for bank, data in banks.items():
        exact(f"MB{bank} init image",words(inp/f"udm_mb{bank}_init.hex"),data)
    for core in (0,1,2,3,6,7):
        require(not any(words(inp/f"upu{core}_cp_iram_init.hex")[1:]),f"unexpected UPU{core} program")
    return banks


def frame_accesses(g, raw, ref):
    requests = [Access(IN+PAGE*g+4*r,raw[4*r]) for r in range(3)]
    factors = []
    before = raw
    for k, after in enumerate(ref.stages):
        p = ref.pivots[k]
        others = [r for r in range(3) if r!=k]
        old_rows = [p,*[k if r==p else r for r in others]]
        factors.append([0,*[before[r*4+k]^0x80000000 for r in old_rows[1:]]])
        stage = []
        first = descriptor_start(k)
        active = 3-k
        for j, c in enumerate(range(k+1,4)):
            for at, old_row, kind in zip((-7,0,1),old_rows,("column","","")):
                addr = (IN+PAGE*g+4*old_row+c) if k==0 else scratch(k-1,old_row,c)
                stage.append((j*COLUMN_II+at, Access(addr,before[old_row*4+c],k-1,kind)))
            norm = (10,scratch(k,k,c),after[k*4+c])
            elim = tuple((bank,scratch(k,r,c),after[r*4+c])
                         for bank,r in zip((11,12),others))
            stage.append((j*COLUMN_II+3,Access(DESC_MASK+first+j,scratch_stage=k,writes=(norm,))))
            stage.append((j*COLUMN_II+16,Access(DESC_MASK+first+active+j,scratch_stage=k,writes=elim)))
        if k<2:
            last_address_slot = (active-1)*COLUMN_II+16
            for r in range(3):
                stage.append((last_address_slot-3+r, Access(scratch(k,r,k+1),after[r*4+k+1],k,"prefetch")))
        requests.extend(access for _,access in sorted(stage,key=lambda item:item[0]))
        before = after
    if ref.status==0:
        requests.extend(Access(scratch(2,r,3),ref.fused[r],2) for r in range(3))
    for offset in ((3,) if ref.status else range(4)):
        value = ref.fused[offset] if offset<3 else ref.status&MASK
        requests.append(Access(DESC_OUT+OUT_TABLE+g*4+offset,
                               writes=((10,OUT+PAGE*g+offset+1,value),)))
    return requests,factors


def fp_launch(word,lane,opcode,operands):
    if not word>>63:
        return False
    op = (word>>(36+6*lane))&63
    src = (word>>(9*lane))&511
    mask = (1<<(3*len(operands)))-1
    expect = sum(r<<(3*i) for i,r in enumerate(operands))
    return op==opcode and src&mask==expect


def audit_trace(traces,start,commit,ref,columns):
    m4,m5 = (traces[key] for key in ("upu4","upu5"))
    pivots,divs,muls,fused = [],[],[],[[],[]]
    for cycle in range(start,commit+1):
        _,w4 = m4[cycle]
        _,w5 = m5[cycle]
        marker = (w4>>48)&511
        if w4>>57==0x40 and 0x160<=marker<=0x16a:
            pivots.append(((marker-0x160)//4,marker&3))
        if fp_launch(w4,1,36,(3,5)):
            divs.append(cycle)
        if fp_launch(w4,1,34,(5,4)):
            muls.append(cycle)
        for lane, args in enumerate(((2,4,0),(3,4,1))):
            if fp_launch(w5,lane,35,args):
                fused[lane].append(cycle)
    exact("logical pivot choices",pivots,list(enumerate(ref.pivots)))
    exact("one divider launch per accepted phase",len(divs),len(ref.stages))
    exact("FMUL mapped to the first real read of each column",muls,[time+5 for time in columns])
    exact("paired FFMA launches",fused[0],fused[1])
    exact("two FFMA operations per active column",len(fused[0]),len(columns))
    exact("normalization to FFMA phase",fused[0],[time+11 for time in muls])
    for k, time in enumerate(divs):
        offset = sum(3-i for i in range(k))
        require(muls[offset]-time>=20,"FMUL starts before FDIV releases its lane")
    return divs,muls


def bank_id(address):
    mask = (address>>10)&0xffff
    require(mask.bit_count()==1, f"expected unicast bank at {address:08x}")
    return mask.bit_length()-1


def observe_access(access,time,g,banks,mrd,writes,stored,busy):
    def service(cycle,bank):
        require((cycle,bank) not in busy,f"bank {bank} conflict at C{cycle}")
        busy.add((cycle,bank))

    address = access.address
    if not access.writes:
        service(time,bank_id(address))
        if access.scratch_stage>=0:
            expected = (g,access.scratch_stage)
            require(address in stored and stored[address][0]<=time and stored[address][1:]==expected,
                    f"read of stale scratch at C{time}: {address:08x}")
        mrd[20].append((time+2,access.value))
        return
    select = (address>>10)&0xffff
    returns = time+2
    for bank in (10,11,12):
        if select & (1<<bank):
            service(time,bank)
            mrd[20+bank].append((returns,banks[bank][address&1023]))
    # MRD-sourced MWA is one source-monitor cycle ahead of an otherwise
    # same-numbered UPU MWD. The legal sampled pair was calibrated by readback.
    write_cycle = returns-1
    for desc, target, value in access.writes:
        exact("selected write address",banks[desc][address&1023],target)
        service(write_cycle,bank_id(target))
        writes[desc-1].append((write_cycle,value))
        if access.scratch_stage>=0:
            stored[target] = (write_cycle+1,g,access.scratch_stage)


def error_metrics(g,ref):
    absolute = 0.0
    relative = 0.0
    signed_zeros = []
    if ref.status==0:
        for standard, emitted in zip(ref.clean,ref.fused):
            x_c,x = fp32(standard),fp32(emitted)
            error = abs(x-x_c)
            scaled = error/max(1.0,abs(x_c))
            require(math.isfinite(x) and scaled<=1e-5,f"frame {g}: {x:.9g} vs C {x_c:.9g}")
            if x_c==0:
                exact(f"frame {g} signed zero against C",emitted,standard)
                signed_zeros.append(f"{emitted:08x}")
            absolute = max(absolute,error)
            relative = max(relative,scaled)
    return absolute,relative,signed_zeros


def verify(root,source):
    inp,out = root/"run/in",root/"run/out"
    traces,end,ports = control_and_routes(inp,out,ROUTES,{4:0x200,5:0x208})
    frames = input_frames(root)
    banks = expected_images(inp,frames)
    refs = reference(source,frames)
    observed = ports[8]
    mrd = {di:[] for di in (20,30,31,32)}
    writes = {di:[] for di in (9,10,11)}
    announcements, stored, busy = [],{},set()
    used = 0
    max_abs = max_scaled = 0.0
    readback = [GUARD]*1024
    default = None
    for g,(raw,ref) in enumerate(zip(frames,refs)):
        requests,factors = frame_accesses(g,raw,ref)
        events = observed[used:used+len(requests)]
        exact(f"frame {g} complete MRA sequence",[a for _,a in events],[a.address for a in requests])
        start = events[0][0]
        columns = []
        prefetch = {}
        last_write = {}
        for (cycle,_),request in zip(events,requests):
            observe_access(request,cycle,g,banks,mrd,writes,stored,busy)
            if request.kind=="column":
                columns.append(cycle)
            if request.kind=="prefetch":
                prefetch[request.scratch_stage] = cycle
            if request.writes:
                if request.scratch_stage>=0:
                    last_write[request.scratch_stage] = cycle+2
                else:
                    _,addr,value = request.writes[0]
                    readback[addr&1023] = value
        for k, cycle in prefetch.items():
            require(cycle<last_write[k], f"frame {g} phase {k} prefetch missed the tail write window")
        used += len(requests)
        commit = events[-1][0]+2
        require(commit<observed[used][0],"write or result audit crosses a frame boundary")
        divs,muls = audit_trace(traces,start,commit,ref,columns)
        for k, payload in enumerate(factors):
            first_mul = muls[sum(3-i for i in range(k))]
            # A leading zero and the two factors precede the divider and the
            # first column. They deliberately have no accompanying MWA.
            notify = first_mul-34
            announcements.extend(zip((notify,notify+5,notify+6),payload))
        abs_err,scaled,zeros = error_metrics(g,ref)
        max_abs,max_scaled = max(max_abs,abs_err),max(max_scaled,scaled)
        intervals = []
        for k in range(len(ref.stages)):
            start_index = sum(3-i for i in range(k))
            block = columns[start_index:start_index+3-k]
            intervals.extend(b-a for a,b in zip(block,block[1:]))
        require(all(interval==COLUMN_II for interval in intervals),f"frame {g}: live column schedule differs")
        ii = max(intervals,default=None)
        delay = commit-start
        if g==0:
            default = delay,ii
        print(f"frame={g} pivots={list(ref.pivots)} steps={len(ref.stages)} status={ref.status} "
              f"FDIV={len(divs)} FFMA={2*len(muls)} input_C={start} commit_C={commit} "
              f"e2e={delay} column_ii={ii} std_abs_error={abs_err:.9g}"
              + (f" signed_zero_words={zeros}" if zeros else ""))

    audit = observed[used:]
    exact("full MB3 audit addresses",[a for _,a in audit],[OUT+i for i in range(1024)])
    mrd[20].extend((t+2,value) for (t,_),value in zip(audit,readback))
    for di, data in mrd.items():
        exact(f"DI{di} exact reads/results/guards",ports[di],data)
    for di, data in writes.items():
        expected = sorted(data+announcements) if di==9 else data
        exact(f"DI{di} paired writes against cmodel and phase notifications",ports[di],expected)
    require(end-mrd[20][-1][0]>=16,"missing final quiet observation window")
    output_count = sum(1 if f.status else 4 for f in refs)
    total = sum(len(events) for events in writes.values())
    print(f"stage_write_bitmatch={total-output_count}/{total-output_count} "
          f"output_write_bitmatch={output_count}/{output_count} readback_words=1024 "
          f"guards={1024-output_count} std_max_abs_error={max_abs:.9g} "
          f"std_max_scaled_error={max_scaled:.9g} bank_port_conflicts=0")
    return default


def main():
    root,source,log=locations()
    run_binding(log,CASE)
    e2e,ii=verify(root,source)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print("core           : Medm/UPT0")
    print("alu count      : 4")
    print("input num      : 6")
    print(f"net throughput : {ii} cyc/column")
    print(f"per-alu ii     : {4*ii if ii is not None else 'n/a'} alu*cyc/column")
    print(f"e2e delay      : {e2e} cyc (first pivot MRA to status SRAM commit)")
    print(f"e2e throughput : {e2e/6:.6g} cyc/column")
    print(f"alu*e2e        : {4*e2e}")
    print(f"per-alu e2e    : {4*e2e/6:.6g} alu*cyc/algorithm column")
    if not (root/"run/cw17_raw.hex").is_file():
        require(ii is not None and ii<=6 and e2e<=320,"default performance target missed")
    print("=== SUMMARY ===")
    print(f"bit_match      : {len(INPUT)}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError,ValueError,IndexError,subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT         : FAIL")
        sys.exit(1)
