#!/usr/bin/env python3
"""Check runtime CSR BFS against the independent C reference and full output readback."""
import argparse
import ctypes
from dataclasses import dataclass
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
    require(all(word==PARK for _,word in traces['upu4'][end-15:end+1]), "M4 did not park")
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



CASE = "cw06_BFS"
MAX_VERTICES = 1020
MB0,MB1,MB2,MB3,MB4 = (0x400<<i for i in range(5))
MCAST2 = 0x0c000000
QUEUE, BITMAP = MCAST2 | (0x400<<5), MCAST2 | (0x400<<6)
ROUTES = {8:20,9:21,26:8,27:25,28:9,30:26,31:9}


def check_fixture(root, inp):
    n,start,no,ne = map(int,(inp/"cw06_parameters.txt").read_text(encoding="ascii").split())
    fixture = root/"run/cw06_fixture.txt"
    if fixture.exists():
        records=fixture.read_text(encoding="ascii").split()
        exact("fixture descriptor",(n,start,no,ne),tuple(map(int,records[:4])))
        raw=[int(token,16) for token in records[4:]]
        exact("fixture word count",len(raw),no+ne)
        offs,edges=raw[:no],raw[no:]
    else:
        exact("default descriptor",(n,start,no,ne),(6,0,7,7))
        offs,edges=[0,2,4,5,7,7,7],[1,2,3,4,3,0,4]
    require(0<=no<=MAX_VERTICES+1 and 0<=ne<=1024,"fixture capacity")
    if 0<n<=MAX_VERTICES and 0<=start<n:
        require(no>=n+1 and offs[0]==0 and all(0<=a<=b<=ne for a,b in zip(offs,offs[1:])),
                "invalid CSR extent")
    inputs=[offs,edges,[n&MASK,start&MASK]]
    for b,records in enumerate(inputs):
        exact(f"raw MB{b} image",words(inp/f"udm_mb{b}_init.hex"),
              list(records)+[GUARD]*(1024-len(records)))
    for bank in (3,4):
        exact(f"initial MB{bank} guards",words(inp/f"udm_mb{bank}_init.hex"),[GUARD]*1024)
    exact("queue address table",words(inp/"udm_mb5_init.hex"),
          [MB4+i for i in range(MAX_VERTICES+1)]+[GUARD]*(1023-MAX_VERTICES))
    exact("bitmap address table",words(inp/"udm_mb6_init.hex"),
          [MB3+i for i in range(32)]+[GUARD]*992)
    return n,start,offs,edges


def independent_c(source,n,start,offsets,edges):
    with tempfile.TemporaryDirectory(prefix="codex_cw06_reference_") as scratch:
        ref=shared_reference(source,scratch,CASE+".c").BFS
        word=ctypes.c_int32
        ptr=ctypes.POINTER(word)
        ref.argtypes=(word,ptr,ptr,word,ptr,ptr)
        ref.restype=None
        result=(word*MAX_VERTICES)(*([GUARD]*MAX_VERTICES))
        count=word()
        ao=(word*len(offsets))(*offsets)
        ae=(word*len(edges))(*edges)
        ref(n,ao,ae,start,result,ctypes.byref(count))
        require(0<=count.value<=MAX_VERTICES,"C result exceeds fixture capacity")
        exact("untouched host result tail",list(result[count.value:]),[GUARD]*(MAX_VERTICES-count.value))
        return list(result[:count.value])



@dataclass(frozen=True)
class Access:
    address: int
    value: int
    kind: str = ""
    row: int | None = None
    target: int | None = None


def expected_visits(n,start,offsets,edges):
    ops = [Access(MB2,n&MASK),Access(MB2+1,start&MASK)]
    queue = []
    if not (0<n<=MAX_VERTICES and 0<=start<n):
        return ops,queue
    wide = n>32
    bitmap = [0]*((n+31)//32)
    if wide:
        ops.extend(Access(BITMAP+i,0,target=MB3+i) for i in range(len(bitmap)))

    def visit(node):
        word,bit = divmod(node,32)
        mask = 1<<bit
        if wide:
            ops.append(Access(MB3+word,bitmap[word],"bitmap"))
        if bitmap[word]&mask:
            return
        bitmap[word] |= mask
        if wide:
            ops.append(Access(BITMAP+word,bitmap[word],target=MB3+word))
        queue.append(node)
        ops.append(Access(QUEUE+len(queue),node,"enqueue",target=MB4+len(queue)))

    visit(start)
    head = 0
    while head<len(queue):
        node = queue[head]
        head += 1
        ops.append(Access(MB4+head,node,"dequeue"))
        first,last = offsets[node:node+2]
        ops.extend((Access(MB0+node,first,"csr_first",node),Access(MB0+node+1,last,"csr_second",node)))
        for edge in range(first,last,1 if wide else 2):
            chunk = range(edge,min(last,edge+(1 if wide else 2)))
            for i in chunk:
                mode = MCAST2 if i>edge else 0
                ops.append(Access(mode|(MB1+i),edges[i],"edge",node))
            for i in chunk:
                if 0<=edges[i]<n:
                    visit(edges[i])
    return ops,queue


def bank_of(address):
    mask = (address>>10)&0xffff
    require(mask.bit_count()==1,f"address {address:08x} selects multiple or zero banks")
    return mask.bit_length()-1


def paired_accesses(ports,expected,output):
    request = ports[8]
    exact("p0 exact parameter, CSR, queue, bitmap, and audit requests",
          [a for _,a in request],[entry.address for entry in expected])
    returned = {source:[] for source in (20,21,25,26)}
    data,enqueue_cycles = [],[]
    edge_cycles = {}
    offsets_active = {}
    committed = {}
    busy = set()

    def service(t,address):
        bank = bank_of(address)
        require((t,bank) not in busy,f"bank {bank} conflict at C{t}")
        busy.add((t,bank))

    for (t,addr),entry in zip(request,expected):
        service(t,addr)
        if entry.target is None:
            source = 21 if addr>>26 else 20
            returned[source].append((t+2,entry.value))
            if entry.kind in ("dequeue","bitmap","audit") and addr in committed:
                require(t>=committed[addr],f"read of uncommitted word {addr:08x} at C{t}")
            if entry.kind in ("dequeue","bitmap"):
                require(addr in committed,f"working state has no preceding write {addr:08x}")
            if entry.kind=="edge":
                edge_cycles.setdefault(entry.row,[]).append(t)
            if entry.kind=="csr_first":
                offsets_active[entry.row]=t
            elif entry.kind=="csr_second":
                exact(f"node {entry.row} paired offsets",t-offsets_active[entry.row],1)
        else:
            source = 25 if bank_of(addr)==5 else 26
            returned[source].append((t+2,entry.target))
            # The model samples MRD-fed MWA with the UPU MWD whose source
            # monitor is one cycle earlier. The following audit checks commits.
            service(t+1,entry.target)
            data.append((t+1,entry.value))
            committed[entry.target]=t+2
            if entry.kind=="enqueue":
                enqueue_cycles.append(t+1)
    for source,events in returned.items():
        exact(f"DI{source} UDM returns",ports[source],events)
    exact("all paired queue, bitmap and count MWD",ports[9],data)
    exact("each discovered vertex written once",len(enqueue_cycles),len(output))
    commit = committed[MB4]
    last_audit = returned[20][-1][0]
    audit_start = request[-1024][0]
    require(commit<audit_start,"audit overlaps count write")
    intervals=[b-a for segment in edge_cycles.values() for a,b in zip(segment,segment[1:])]
    vertex_ii=(enqueue_cycles[-1]-enqueue_cycles[0])/(len(output)-1) if len(output)>1 else None
    return commit,last_audit,vertex_ii,intervals,sum(map(len,edge_cycles.values()))


def verify(root,source):
    inp,out=root/"run/in",root/"run/out"
    _,end,ports=control_and_routes(inp,out,ROUTES,{4:0})
    for core in (0,1,2,3,5,6,7):
        require(not any(words(inp/f"upu{core}_cp_iram_init.hex")[1:]),f"unexpected UPU{core} program")
    n,start,offs,edges=check_fixture(root,inp)
    output=independent_c(source,n,start,offs,edges)
    expected,queue=expected_visits(n,start,offs,edges)
    exact("transaction reference agrees with original C",queue,output)
    count=len(output)
    expected.append(Access(QUEUE,count,target=MB4))
    audit=[count,*output,*([GUARD]*(1023-count))]
    expected.extend(Access(MB4+i,value,"audit") for i,value in enumerate(audit))
    commit,last_audit,vertex_ii,intervals,edges_seen=paired_accesses(ports,expected,output)
    require(end-last_audit>=16,"missing final quiet observation window")

    print(f"n={n} m={len(edges)} start={start} order_n={count} scanned_edges={edges_seen} "
          f"write_bitmatch={count+1}/{count+1} readback_words=1024 guard_words={1023-count} "
          "bank_port_conflicts=0")
    print(f"order={output}" if count<=32 else f"order_head={output[:8]} order_tail={output[-8:]}")
    print(f"bitmap_updates={len(ports[26])}")
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print("core           : Medm/UPT0")
    print("alu count      : 2")
    print(f"input num      : {count+edges_seen}")
    if vertex_ii is not None:
        print(f"net throughput : {vertex_ii:.6g} cyc/vertex")
        print(f"per-alu ii     : {2*vertex_ii:.6g} alu*cyc/vertex")
    if intervals:
        edge_ii=sum(intervals)/len(intervals)
        print(f"edge ii        : {edge_ii:.6g} cyc/adjacent edge (max {max(intervals)})")
        print(f"edge alu_ii    : {2*edge_ii:.6g} alu*cyc/edge")
    print(f"e2e delay      : {commit} cyc (first UCTL instruction C0 to count commit)")
    if count+edges_seen:
        print(f"e2e throughput : {commit/(count+edges_seen):.6g} cyc/input")
    print(f"alu*e2e        : {2*commit}")
    if not (root/"run/cw06_fixture.txt").is_file():
        require(commit<=560,"default E2E exceeds 560 cycles")
        require(vertex_ii is not None and 2*vertex_ii<=115,"default vertex alu_II exceeds 115")
        require(intervals and max(intervals)<=12,"default adjacent edge II exceeds 12 cycles")
    print("=== SUMMARY ===")
    print(f"bit_match      : {count+1}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")


def main():
    root,source,log=locations()
    run_binding(log,CASE)
    verify(root,source)


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,IndexError,subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT         : FAIL")
        sys.exit(1)
