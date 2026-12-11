
#!/usr/bin/env python3
"""Check on-chip Gauss-Jordan, writes, and independent MB3 readback."""
# 修订 2026-12-11，Codex：核对复合读址、三行融合消元和主元预取。
import argparse
import ctypes
from dataclasses import dataclass, field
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


FIXTURES=(
    ("dense_swap", (0x00000000, 0x40000000, 0xc0800000, 0x3f800000, 0xc0400000, 0x40000000, 0x3f800000, 0x40000000, 0xbf800000, 0xc0000000, 0x3f800000, 0xbf800000, 0x00000000, 0x40000000, 0x41100000, 0x40400000, 0x3f000000, 0x40000000, 0x3f800000, 0x40c00000)),
    ("first_tie", (0xc0000000, 0x3f800000, 0x00000000, 0x00000000, 0xc0800000, 0x40000000, 0x40000000, 0x00000000, 0x00000000, 0xc0000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x3f000000, 0x00000000, 0x00000000, 0x00000000, 0xbf800000, 0xc0400000)),
    ("singular_k0", (0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0xc0000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x40400000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x40800000)),
    ("singular_k1", (0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0xc0000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x40400000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x40800000)),
    ("singular_k2", (0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0xc0000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x40400000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x40800000)),
    ("singular_k3", (0x3f800000, 0x00000000, 0x40000000, 0x3f800000, 0x3f800000, 0x40000000, 0x00000000, 0x40800000, 0x40000000, 0x40000000, 0x00000000, 0x3f800000, 0x3f800000, 0x00000000, 0x40400000, 0x3f800000, 0x3f800000, 0x00000000, 0x3f800000, 0x40800000)),
    ("threshold_below", (0x322bcc76, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0xc0000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x40400000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x40800000)),
    ("threshold_equal", (0x322bcc77, 0x00000000, 0x00000000, 0x00000000, 0x32abcc77, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0xc0000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x40400000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x40800000)),
    ("signed_zero", (0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x80000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x80000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x80000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x80000000)),
    ("random", (0x41000000, 0xbf800000, 0x40000000, 0x00000000, 0x00000000, 0x3f800000, 0x41300000, 0xbf800000, 0x3f800000, 0x00000000, 0x00000000, 0xc0000000, 0x41000000, 0xbf800000, 0xc0000000, 0xc0000000, 0x00000000, 0xc0000000, 0x41200000, 0xc0800000)),
)

CASE = "cw38_gaussian_elim"
IN, OUT, PAGE, OFFSET = 0x400, 0x2000, 32, 8
ROWS, COLS = 4, 5
COLUMN_II, READ_LEAD = 6, 8
TOKEN_TO_MUL = 35
DESC_MASK, DESC_OUT = 0x0fc00000, 0x0c400000
OUT_TABLE = 1024-COLS*len(FIXTURES)
ROUTES = {8:24, 9:20, 10:24, 11:9, 26:8, 27:32, 28:9, 30:33, 31:10,
          33:34, 34:11, 38:35}


def fp32(word):
    return struct.unpack("<f",struct.pack("<I",word))[0]


@dataclass(frozen=True)
class Frame:
    status: int
    pivots: tuple
    stages: tuple
    clean: tuple
    fused: tuple


@dataclass
class Slot:
    source: tuple | None = None
    prefetch: int | None = None
    writes: list = field(default_factory=list)


def reference(source):
    f,i,u=ctypes.c_float,ctypes.c_int,ctypes.c_uint32
    p=ctypes.POINTER(f)
    with tempfile.TemporaryDirectory(prefix="codex_cw38_ref_") as tmp:
        lib=shared_reference(source,tmp,CASE+".c",CASE+"_cmodel.c",
                             extra=("-ffp-contract=off","-fno-fast-math","-lm"))
        standard,model=lib.gaussian_elim4,lib.gaussian_elim4_model
        standard.argtypes,standard.restype=(p,p,p),i
        model.argtypes,model.restype=(p,p,p,p,ctypes.POINTER(i),ctypes.POINTER(i)),i
        outputs=[]
        for name,raw in FIXTURES:
            a=(u*(ROWS*ROWS))(*(word for j,word in enumerate(raw) if j%COLS!=ROWS))
            b=(u*ROWS)(*raw[ROWS::COLS])
            a,b=ctypes.cast(a,p),ctypes.cast(b,p)
            clean,fused,stages=(u*ROWS)(*([GUARD]*ROWS)),(u*ROWS)(*([GUARD]*ROWS)),(u*(ROWS*ROWS*COLS))()
            pivots,steps=(i*ROWS)(),i()
            status=standard(a,b,ctypes.cast(clean,p))
            model_status=model(a,b,ctypes.cast(fused,p),ctypes.cast(stages,p),pivots,ctypes.byref(steps))
            exact(f"{name} standard C / cmodel status",model_status,status)
            if status:
                exact(f"{name} C and cmodel preserve x",(list(clean),list(fused)),([GUARD]*ROWS,[GUARD]*ROWS))
            if name.startswith("singular_k"):
                exact(f"{name} first failing round",(steps.value,status),(int(name[-1]),-1))
            if name in ("threshold_below","threshold_equal"):
                want=(0,-1) if name.endswith("below") else (4,0)
                exact(f"{name} strict threshold",(steps.value,status),want)
            axes=tuple(r for r in pivots if r>=0)
            if name=="dense_swap":
                exact("default logical pivots",axes,(3,3,2,3))
            if name=="first_tie":
                exact("equal magnitude keeps the first candidate",axes[0],0)
            if name=="signed_zero":
                exact("signed-zero exact solutions",tuple(fused),tuple(clean))
            stride=ROWS*COLS
            outputs.append(Frame(status,axes,tuple(tuple(stages[stride*k:stride*(k+1)])
                                                   for k in range(steps.value)),tuple(clean),tuple(fused)))
        return outputs


def scratch(k,row,col):
    return (IN<<(4+4*(k%2)+row))+col


def old_rows(k,p):
    return [p,*[k if r==p else r for r in range(ROWS) if r!=k]]


def raw_address(g,k,row,col):
    return IN+PAGE*g+OFFSET+COLS*row+col if k==0 else scratch(k-1,row,col)


def stage_plan(k):
    slots={}
    roles=[r for r in range(ROWS) if r!=k]
    for j,c in enumerate(range(k+1,COLS)):
        t=j*COLUMN_II
        for role,offset in enumerate((-READ_LEAD,0,1,3)):
            slot=slots.setdefault(t+offset,Slot())
            slot.source=(role,c)
        slots[t+3].writes.append((12,k,c))
        slots.setdefault(t+15,Slot()).writes.extend(((13,roles[0],c),(14,roles[1],c)))
        slots.setdefault(t+16,Slot()).writes.append((13,roles[2],c))
    if k<ROWS-1:
        for r,t in enumerate(((16,22,28,27),(16,21,22,27),(16,22,15,21))[k]):
            slot=slots.setdefault(t,Slot())
            require(slot.source is None,"reference read schedule overlaps itself")
            slot.prefetch=r
    return sorted(slots.items())


def expected_images(inp):
    banks={b:[GUARD if 3<=b<12 else 0]*1024 for b in range(16)}
    banks[0]=[0xbaadf00d]*1024
    for g,(_,raw) in enumerate(FIXTURES):
        first=PAGE*g+OFFSET
        banks[0][first:first+ROWS*COLS]=raw
        for j in range(COLS):
            banks[12][OUT_TABLE+g*COLS+j]=OUT+first+j
    plans=[stage_plan(k) for k in range(ROWS)]
    starts={}
    cursor=0
    for k,plan in enumerate(plans):
        for g in (range(len(FIXTURES)) if k==0 else (0,)):
            for p in range(k,ROWS):
                starts[g,k,p]=cursor
                rows=old_rows(k,p)
                for _,slot in plan:
                    require(cursor<OUT_TABLE,"address descriptors overlap outputs")
                    if slot.source:
                        role,c=slot.source
                        banks[15][cursor]=raw_address(g,k,rows[role],c)
                    if slot.prefetch is not None:
                        banks[15][cursor]=scratch(k,slot.prefetch,k+1)
                    for b,r,c in slot.writes:
                        banks[b][cursor]=scratch(k,r,c)
                    cursor+=1
    print(f"work_descriptor_words={cursor} result_descriptor_words={COLS*len(FIXTURES)}")
    for bank,data in banks.items():
        exact(f"MB{bank} input image",words(inp/f"udm_mb{bank}_init.hex"),data)
    for core in (0,1,2,3,6,7):
        require(not any(words(inp/f"upu{core}_cp_iram_init.hex")[1:]),f"unexpected UPU{core} program")
    return banks,plans,starts


def fp_launch(word,lane,opcode,args):
    if not word>>63:
        return False
    src=(word>>(9*lane))&511
    mask=(1<<(3*len(args)))-1
    return (word>>(36+6*lane))&63==opcode and src&mask==sum(r<<(3*i) for i,r in enumerate(args))


def audit_instructions(traces,start,commit,ref,mul_expected):
    m4,m5=(traces[key] for key in ("upu4","upu5"))
    pivots,divs,muls,fused=[],[],[],[[],[],[]]
    for t in range(start,commit+1):
        _,w4=m4[t]
        _,w5=m5[t]
        marker=(w4>>48)&511
        if w4>>57==0x40 and 0x160<=marker<=0x16f:
            pivots.append(divmod(marker-0x160,ROWS))
        if fp_launch(w4,1,36,(6,5)):
            divs.append(t)
        if fp_launch(w4,1,34,(5,4)):
            muls.append(t)
        for group,lane,operands in ((0,0,(2,4,0)),(1,1,(3,4,1)),(2,0,(6,4,0))):
            if fp_launch(w5,lane,35,operands):
                fused[group].append(t)
    exact("selected logical pivots",pivots,list(enumerate(ref.pivots)))
    exact("one FDIV per accepted round",len(divs),len(ref.stages))
    exact("FMUL starts paired with each real main row read",muls,mul_expected)
    for group,latency in enumerate((10,10,11)):
        exact(f"row role {group+1}: actual FFMA slots",fused[group],[t+latency for t in muls])
    for k,t in enumerate(divs):
        offset=sum(ROWS-i for i in range(k))
        require(muls[offset]-t>=20,"FMUL starts before FDIV releases its lane")
    return len(divs),len(muls)


class Transactions:
    def __init__(self,ports,banks):
        self.upstream=ports[8]
        self.position=0
        self.banks=banks
        self.mrd={di:[] for di in (20,24,32,33,34,35)}
        self.writes={di:[] for di in (9,10,11)}
        self.notifications=[]
        self.busy=set()
        self.written={}

    def next_request(self,address):
        t,got=self.upstream[self.position]
        exact(f"p0 MRA address at C{t}",got,address)
        self.position+=1
        return t

    def service(self,t,address):
        bank=(address>>10)&0xffff
        require(bank.bit_count()==1,f"expected unicast bank at {address:08x}")
        require((t,bank) not in self.busy,f"bank conflict for {address:08x} at C{t}")
        self.busy.add((t,bank))

    def read(self,address,value,version=None):
        t=self.next_request(address)
        self.service(t,address)
        if version is not None:
            self.check_version(t,address,version)
        self.mrd[20].append((t+2,value))
        return t

    def check_version(self,t,address,version):
        require(address in self.written and self.written[address][0]<=t
                and self.written[address][1]==version,f"stale scratch read {address:08x} at C{t}")

    def lookup(self,command):
        t=self.next_request(command)
        index=command&1023
        for bank in range(12,16):
            if command&(IN<<bank):
                self.service(t,(IN<<bank)+index)
                self.mrd[20+bank].append((t+2,self.banks[bank][index]))
        return t

    def write(self,t,bank,address,data,version=None):
        self.service(t,address)
        self.writes[bank-3].append((t,data))
        if version is not None:
            self.written[address]=(t+1,version)

    def verify(self,ports,end):
        exact("all MRA requests including audit",self.position,len(self.upstream))
        for di,expected in self.mrd.items():
            exact(f"DI{di} exact address/data returns including readback",ports[di],expected)
        for di,expected in self.writes.items():
            if di==9:
                expected=sorted(expected+self.notifications)
            exact(f"DI{di} paired writes and notifications",ports[di],expected)
        require(end-self.mrd[20][-1][0]>=16,"missing quiet observation window")


def phase(g,k,p,old,new,plan,start,transactions):
    rows=old_rows(k,p)
    first_time=None
    last_commit=0
    prefetches,columns=[],[]
    for i,(slot_time,slot) in enumerate(plan):
        index=start+i
        t=transactions.lookup(DESC_MASK+index)
        if first_time is None:
            first_time=t
        exact(f"frame {g} phase {k} issue window",t-first_time,slot_time+READ_LEAD)
        # MRD-sourced addresses are observed one cycle after the matching
        # UPU source beat. Align at the actual UDM service event.
        service=t+1
        if slot.source:
            role,c=slot.source
            row=rows[role]
            addr=raw_address(g,k,row,c)
            value=old[row*COLS+c]
            expected_version=(g,k-1) if k else None
            if role==0:
                columns.append(t+READ_LEAD-2)
        elif slot.prefetch is not None:
            row=slot.prefetch
            addr=scratch(k,row,k+1)
            value=new[row*COLS+k+1]
            expected_version=(g,k)
            prefetches.append(service)
        else:
            addr=None
        if addr is not None:
            exact("matrix address descriptor",transactions.banks[15][index],addr)
            transactions.service(service,addr)
            if expected_version:
                transactions.check_version(service,addr,expected_version)
            transactions.mrd[24].append((service+2,value))
        for bank,row,c in slot.writes:
            target=scratch(k,row,c)
            exact("phase write address descriptor",transactions.banks[bank][index],target)
            transactions.write(service,bank,target,new[row*COLS+c],(g,k))
            last_commit=service+1
    if k<ROWS-1:
        exact("all next pivot/factor prefetches",len(prefetches),ROWS)
        require(max(prefetches)<last_commit,"next pivot prefetch missed the tail write window")
    exact("live column start intervals",[b-a for a,b in zip(columns,columns[1:])],
          [COLUMN_II]*(ROWS-k-1))
    notify=columns[0]-TOKEN_TO_MUL+2
    negated=[old[r*COLS+k]^0x80000000 for r in rows[1:]]
    transactions.notifications.extend(zip((notify,notify+5,notify+6,notify+7),[0,*negated]))
    return columns


def check_error(ref):
    absolute=relative=0.0
    zero_words=[]
    if ref.status==0:
        for standard,emitted in zip(ref.clean,ref.fused):
            x_c,x=fp32(standard),fp32(emitted)
            error=abs(x-x_c)
            scaled=error/max(1.0,abs(x_c))
            require(math.isfinite(x) and scaled<=1e-5,f"{x:.9g} vs standard C {x_c:.9g}")
            if x_c==0:
                exact("signed zero against standard C",emitted,standard)
                zero_words.append(f"{emitted:08x}")
            absolute=max(absolute,error)
            relative=max(relative,scaled)
    return absolute,relative,zero_words


def verify(root,source):
    inp,out=root/"run/in",root/"run/out"
    traces,end,ports=control_and_routes(inp,out,ROUTES,{4:0x200,5:0x208})
    banks,plans,starts=expected_images(inp)
    refs=reference(source)
    tx=Transactions(ports,banks)
    dest=[GUARD]*1024
    max_abs=max_scaled=0.0
    default=None
    for g,((name,raw),ref) in enumerate(zip(FIXTURES,refs)):
        begin=tx.upstream[tx.position][0]
        for row in range(ROWS):
            tx.read(raw_address(g,0,row,0),raw[row*COLS])
        muls=[]
        before=raw
        for k,after in enumerate(ref.stages):
            p=ref.pivots[k]
            at=starts[g if k==0 else 0,k,p]
            muls.extend(phase(g,k,p,before,after,plans[k],at,tx))
            before=after
        if not ref.status:
            for row,value in enumerate(ref.fused):
                tx.read(scratch(ROWS-1,row,ROWS),value,(g,ROWS-1))
        for j in ((ROWS,) if ref.status else range(COLS)):
            index=OUT_TABLE+g*COLS+j
            t=tx.lookup(DESC_OUT+index)
            value=ref.status&MASK if j==ROWS else ref.fused[j]
            addr=OUT+g*PAGE+OFFSET+j
            exact("MB3 write address descriptor",banks[12][index],addr)
            tx.write(t+1,12,addr,value)
            dest[addr&1023]=value
        commit=t+2
        require(commit<tx.upstream[tx.position][0],"result write crosses frame or audit boundary")
        divs,cols=audit_instructions(traces,begin,commit,ref,muls)
        abs_err,scaled,zeros=check_error(ref)
        max_abs,max_scaled=max(max_abs,abs_err),max(max_scaled,scaled)
        e2e=commit-begin
        if g==0:
            default=e2e
        print(f"frame={g} kind={name} pivots={list(ref.pivots)} steps={len(ref.stages)} status={ref.status} "
              f"FDIV={divs} FMUL={cols} FFMA={3*cols} input_C={begin} commit_C={commit} "
              f"e2e={e2e} column_ii={COLUMN_II if cols else None} std_abs_error={abs_err:.9g}"
              +(f" signed_zero_words={zeros}" if zeros else ""))

    for i,value in enumerate(dest):
        tx.read(OUT+i,value)
    tx.verify(ports,end)
    outputs=sum(1 if f.status else COLS for f in refs)
    stage_words=sum(len(w) for w in tx.writes.values())-outputs
    print(f"stage_write_bitmatch={stage_words}/{stage_words} output_write_bitmatch={outputs}/{outputs} "
          f"readback_words=1024 guards={1024-outputs} std_max_abs_error={max_abs:.9g} "
          f"std_max_scaled_error={max_scaled:.9g} bank_port_conflicts=0")
    return default


def main():
    root,source,log=locations()
    run_binding(log,CASE)
    e2e=verify(root,source)
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print("core           : Medm/UPT0")
    print("alu count      : 4")
    print("input num      : 10")
    print(f"net throughput : {COLUMN_II} cyc/column")
    print(f"per-alu ii     : {4*COLUMN_II} alu*cyc/column")
    print(f"e2e delay      : {e2e} cyc (first pivot MRA to status SRAM commit)")
    print(f"e2e throughput : {e2e/10:.6g} cyc/column")
    print(f"alu*e2e        : {4*e2e}")
    print(f"per-alu e2e    : {4*e2e/10:.6g} alu*cyc/algorithm column")
    require(COLUMN_II<=7 and e2e<=420,"default performance target missed")
    print("=== SUMMARY ===")
    print(f"bit_match      : {len(FIXTURES)}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,IndexError,subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT         : FAIL")
        sys.exit(1)
