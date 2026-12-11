#!/usr/bin/env python3
"""Check runtime Huffman decode against independent C and full output readback."""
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


def route_word(routes):
    return sum((source+1) << (6*dest) for dest, source in routes.items())


def control_and_routes(images, out):
    traces = {}
    for unit in ("uctl", "dsw", "upu4"):
        suffix = "_cp" if unit == "upu4" else ""
        image = words(images / f"{unit}{suffix}_iram_init.hex")
        used, targets = inspect_image(image)
        require(used <= 512, f"{unit}: code outside the low 512-word region")
        traces[unit] = native_trace(out / f"{unit}_inst.log", image, used)
        print(f"{unit} IRAM={used}/1024 targets={targets}")
    for unit in (0,1,2,3,5,6,7):
        require(not any(words(images / f"upu{unit}_cp_iram_init.hex")), f"unexpected UPU{unit} image")
    mode_writes = [word & MASK for _, word in traces["upu4"] if word >> 32 == 15]
    exact("M4 integer lane modes", mode_writes, [0])

    ctl = traces["uctl"]
    ends = [i for i, (_, word) in enumerate(ctl) if word == SIMEND]
    require(len(ends) == 1 and all(word == PARK for _, word in ctl[ends[0]+1:]),
            "UCTL must reach one SIMEND and park")
    end = ends[0]
    require(all(len(trace) > end for trace in traces.values()), "trace ends before SIMEND")
    for trace in (traces["dsw"], traces["upu4"]):
        require(all(word == PARK for _, word in trace[end-15:end+1]),
                "missing terminal park")
    ports = {di: handshakes(out/f"dsw_di{di}.log", end) for di in range(36)}
    for di in ports.keys() - {8,9,20,21}:
        exact(f"inactive source DI{di}", ports[di], [])

    base = route_word(BASE_ROUTES)
    live = route_word(LIVE_ROUTES)
    target_words = [base,live,base]
    # Follow precisely what the controller wrote. No traffic may overlap a partial route.
    address_cycles = {t for t,_ in ports[8]} | {t for t,_ in ports[9]}
    route, phase, state_by_cycle = 0, 0, []
    for cycle, (_, word) in enumerate(traces["dsw"]):
        state_by_cycle.append(route)
        if cycle in address_cycles:
            require(phase and route == target_words[phase-1], f"DSW transition at C{cycle}")
        if 16 <= word >> 32 <= 29:
            shift = 32*((word >> 32)-16)
            route = (route & ~(MASK << shift)) | ((word & MASK) << shift)
            if phase < len(target_words) and route == target_words[phase]:
                phase += 1
    exact("DSW route phases", phase, 3)
    for do,source in {26:8, 27:8, 28:9, 32:8, 38:8}.items():
        path = out/f"dsw_do{do}.log"
        exact(f"DSW destination DO{do}", handshakes(path,end),
              [(t,v) for t,v in ports[source]
               if ((state_by_cycle[t] >> (6*do))&63)==source+1])
    return traces["upu4"], end, ports, state_by_cycle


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
        source = root if (root/REFERENCE).is_file() else current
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


CASE = "cw33_Huffman_decode"
REFERENCE = "cw33_Huffman_decode.c"
ADMCAST = 0x04000000
OUT_BASE = ADMCAST | 0x4000
BASE_ROUTES = {8:20,26:8}
LIVE_ROUTES = {**BASE_ROUTES,9:21,29:8,36:8,37:9}


def inputs(root, inp):
    cfg = tuple(map(int,(inp/"cw33_parameters.txt").read_text().split()))
    bits,at,n,cap,nwords=cfg
    file=root/"run/cw33_fixture.txt"
    if file.is_file():
        fields=file.read_text().split()
        exact("fixture header",tuple(map(int,fields[:5])),cfg)
        raw=[int(s,16) for s in fields[5:]]
        exact("fixture word count",len(raw),nwords+4*n)
        stream,tree=raw[:nwords],raw[nwords:]
    else:
        exact("default header",cfg,(9,4,5,8,1))
        stream=[0x59000000]
        tree=[w&MASK for w in (65,5,-1,-1,66,2,-1,-1,67,1,-1,-1,-1,3,1,2,-1,8,0,3)]
    for bank, data in enumerate((stream,tree,[w&MASK for w in cfg[:4]])):
        exact(f"MB{bank} source and guards",words(inp/f"udm_mb{bank}_init.hex"),data+[GUARD]*(1024-len(data)))
    exact("MB4 guard initialization",words(inp/"udm_mb4_init.hex"),[GUARD]*1024)
    return cfg,stream,tree


def references(source,cfg,stream,tree):
    nbits,root,nnodes,cap,_=cfg
    buf=b"".join(w.to_bytes(4,"big") for w in stream)
    nodes=[tuple(ctypes.c_int32(v).value for v in tree[i:i+4]) for i in range(0,len(tree),4)]
    result,pos,deg=[],0,False
    transactions=[(0,0x1000+i,v&MASK) for i,v in enumerate(cfg[:4])]

    def read_node(node):
        offset = 4*node
        transactions.extend((1,ADMCAST+0x800+offset+j,tree[offset+j]) for j in (2,3,0))
    if nbits==0:
        status=0
    elif nbits<0 or root<0 or cap<=0:
        status=-1
    else:
        require(root<nnodes<=256 and cap<=256 and nbits<=2048 and nbits<=len(buf)*8,"invalid C fixture")
        deg=nodes[root][2]<0 and nodes[root][3]<0
        read_node(root)
        while pos<nbits and len(result)<cap:
            node=root
            if deg:
                pos+=1
            else:
                while nodes[node][2]>=0 or nodes[node][3]>=0:
                    if pos==nbits:
                        break
                    if pos%32==0:
                        transactions.append((0,ADMCAST+0x400+pos//32,stream[pos//32]))
                    bit=(buf[pos//8]>>(7-pos%8))&1
                    pos+=1
                    node=nodes[node][2+bit]
                    require(0<=node<nnodes,"undefined C child")
                    read_node(node)
                if nodes[node][2]>=0 or nodes[node][3]>=0:
                    break
            result.append(nodes[node][0]&255)
            transactions.append((4,OUT_BASE+len(result),result[-1]))
        status=-1 if not deg and pos==nbits and (nodes[node][2]>=0 or nodes[node][3]>=0) else len(result)
    with tempfile.TemporaryDirectory(prefix="codex_huff_decode_ref_") as tmp:
        f=shared_reference(source,tmp,REFERENCE).Huffman_decode
        f.argtypes=(ctypes.c_void_p,ctypes.c_int32,ctypes.c_void_p,ctypes.c_int32,ctypes.c_void_p,ctypes.c_int32)
        f.restype=ctypes.c_int32
        ib=(ctypes.c_uint8*len(buf))(*buf)
        it=(ctypes.c_uint32*len(tree))(*tree)
        out=(ctypes.c_uint8*256)(*([0xa5]*256))
        exact("standard C status",f(ib,nbits,it,root,out,cap),status)
        exact("standard C decoded prefix and tail",list(out),result+[0xa5]*(256-len(result)))
    transactions.append((4,OUT_BASE,status&MASK))
    return result,status,pos,deg,transactions


def verify(root,source):
    inp,out=root/"run/in",root/"run/out"
    trace,end,ports,routes=control_and_routes(inp,out)
    cfg,stream,tree=inputs(root,inp)
    result,status,position,deg,expected=references(source,cfg,stream,tree)
    nbits,at,nnodes,cap,_=cfg
    business=len(expected)
    readback=[status&MASK,*result,*([GUARD]*(1023-len(result)))]
    expected.extend((0,0x4000+i,value) for i,value in enumerate(readback))
    exact("all ordered read and write addresses",[v for _,v in ports[8]],[a for _,a,_ in expected])
    for port in (0,1):
        exact(f"p{port} read data and return timing",ports[20+port],
              [(t+2,value) for (t,_),(p,_,value) in zip(ports[8],expected) if p==port])
    writes=[(t,value) for (t,_),(p,_,value) in zip(ports[8],expected) if p==4]
    exact("same-cycle output pairs and data against C",ports[9],writes)
    for i, ((cycle,_),(port,addr,_)) in enumerate(zip(ports[8],expected)):
        live = 4<=i<business
        exact(f"C{cycle} DSW phase",routes[cycle],route_word(LIVE_ROUTES if live else BASE_ROUTES))
        if live:
            require((addr >> 26) == 1 and (addr >> 10) & 0xffff == 1 << port,
                    "ADMCAST address would hit the wrong port")
    commit=writes[-1][0]+1
    require(commit<ports[8][business][0] and end-ports[20][-1][0]>=16,
            "audit overlap or missing quiet window")
    shifts=[t for t,(_,w) in enumerate(trace)
            if w>>63 and ((w>>42)&63)==16 and ((w>>9)&63)==(6<<3) and ((w>>27)&7)==0]
    exact("one register shift for each general-tree bit",len(shifts),0 if deg else position)
    print(f"nbits={nbits} root={at} cap={cap} returned={status} decoded={len(result)} bits_consumed={position}")
    print(f"prefix={bytes(result)!r} write_bitmatch={len(result)+1}/{len(result)+1} "
          f"readback_words=1024 guard_words={1023-len(result)} bank_port_conflicts=0")
    print(f"node_reads={sum(p==1 for p,_,_ in expected)} raw_word_reads="
          f"{sum(p==0 and (a&0xfffffc00)==ADMCAST+0x400 for p,a,_ in expected)}")
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : uint8")
    print("core           : Medm/UPT0")
    print("alu count      : 2")
    print(f"input num      : {position}")
    if len(shifts)>1:
        ii=(shifts[-1]-shifts[0])/(len(shifts)-1)
        print(f"net throughput : {ii:.6g} cyc/bit (mean consecutive shifts)")
        print(f"per-alu ii     : {2*ii:.6g} alu*cyc/bit")
        if not (root/"run/cw33_fixture.txt").is_file():
            require(ii <= 25.1, f"default bit II {ii:g} exceeds 25.1")
    if deg and len(result)>1:
        exact("single-leaf write intervals", [b[0]-a[0] for a,b in zip(writes,writes[1:-1])],
              [1]*(len(result)-1))
        print("net throughput : 1 cyc/bit (consecutive single-leaf writes)")
        print("per-alu ii     : 2 alu*cyc/bit")
    print(f"e2e delay      : {commit} cyc (C0 to return commit)")
    if position:
        print(f"e2e throughput : {commit/position:.6g} cyc/bit")
    if not (root/"run/cw33_fixture.txt").is_file():
        require(commit <= 450, f"default E2E {commit} exceeds 450 cycles")
    if position:
        print(f"per-alu e2e    : {2*commit/position:.6g} alu*cyc/bit")
    print(f"bit_match      : {len(result)+1}")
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
