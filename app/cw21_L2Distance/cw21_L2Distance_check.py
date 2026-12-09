#!/usr/bin/env python3
"""Check the complete CaseWorld L2Distance simulation."""
# 修订 2026-11-30，Codex：性能段输出 fp32 主精度和 Medm/UPT0 部署。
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

CASE_ID = "cw21_L2Distance"
PARK = 0x8a00ffffffffffff
SIMEND = 0x1ef00000000
PITCH = 128
SHAPES = (32, 37, 32, 32, 1, 0, 251)
CORES = (4, 5, 6)
MODES = {4: [0], 5: [0x208], 6: [8]}
ROUTES = {26: 8, 27: 9, 28: 13, 10: 20, 11: 21, 12: 11}
BRANCHES = {32: (39, [n-4 for n in SHAPES if n>=5])}
MAX_ULP = 2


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


def fpword(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def as_float(word):
    return struct.unpack("<f", word.to_bytes(4, "little"))[0]


def fixture_banks():
    a, b = [0]*1024, [0]*1024
    x_scale, y_scale = as_float(0x3e2e147b), as_float(0x3db851ec)
    for group, n in enumerate(SHAPES):
        for i in range(n):
            x = ((47*i+5*group)%83-41)*x_scale
            y = ((13*i+11*group)%61-30)*y_scale
            if group == 2:
                y = x
            elif group == 3:
                x, y = (3.0, -4.0, 0.0)[min(i,2)], 0.0
            elif group == 4:
                x, y = 2.0**-10, 0.0
            offset = PITCH*group+1+i
            a[offset], b[offset] = fpword(x), fpword(y)
    return a, b


class Reference:
    """C reduction and explicit SFU-seed input to the independently rounded tail."""

    def __init__(self, source, sandbox):
        library = Path(sandbox)/"reference.so"
        subprocess.run(["/usr/bin/gcc","-std=c11","-O2","-ffp-contract=off","-fno-fast-math",
            "-Wall","-Wextra","-Werror","-DCASE_NO_MAIN","-fPIC","-shared",
            str(source/(CASE_ID+".c")),str(source/(CASE_ID+"_cmodel.c")),"-lm","-o",str(library)],
            check=True)
        self.api = ctypes.CDLL(str(library))
        fptr = ctypes.POINTER(ctypes.c_float)
        self.standard = self.api.L2Distance
        self.standard.argtypes = [fptr, fptr, ctypes.c_int]
        self.standard.restype = ctypes.c_float
        self.model = self.api.cw21_L2Distance_cmodel
        self.model.argtypes = self.standard.argtypes + [fptr, fptr]
        self.model.restype = ctypes.c_float
        self.newton = self.api.cw21_L2Distance_refine
        self.newton.argtypes = [ctypes.c_float, ctypes.c_float, fptr]
        self.newton.restype = None

    def reduce(self, banks):
        u32 = ctypes.c_uint32
        fptr = ctypes.POINTER(ctypes.c_float)
        inputs = [(u32*1024)(*words) for words in banks]
        result = []
        for group, n in enumerate(SHAPES):
            start = PITCH*group+1
            pair = [ctypes.cast(ctypes.byref(bank, 4*start),fptr) for bank in inputs]
            expected = fpword(self.standard(*pair,n))
            steps = (u32*max(1,3*n))()
            sum_word = u32()
            actual = self.model(*pair,n,ctypes.cast(steps,fptr),
                                ctypes.cast(ctypes.byref(sum_word),fptr))
            exact(f"frame {group} clean C vs ordered cmodel",fpword(actual),expected)
            result.append((expected,sum_word.value,[tuple(steps[3*i:3*i+3]) for i in range(n)]))
        return result

    def refine(self, sum_word, seed):
        tail = (ctypes.c_uint32*4)()
        self.newton(as_float(sum_word),as_float(seed),
                    ctypes.cast(tail,ctypes.POINTER(ctypes.c_float)))
        return list(tail)


def check_frames(ports,traces,reads,write_pairs,reference,banks):
    observed = {10: [], 11: [], 12: []}
    expected_roots, expected_divides, output = [], [], []
    seed_words = dict(ports[12])
    reduction = reference.reduce(banks)
    max_ulp = max_raw_ulp = 0
    max_absolute = max_raw_absolute = 0.0
    index = 0
    representative = None

    for group, (standard, total, steps) in enumerate(reduction):
        n = SHAPES[group]
        samples = reads[index:index+n]
        index += n
        pair_cycle, address = write_pairs[group]
        if n == 0:
            exact("empty frame clean C", standard, 0)
            output.append(0)
            print(f"group={group} n=0 reads=0 phase=empty write_pair={pair_cycle} commit={pair_cycle+1}")
            continue

        first, last = samples[0][0], samples[-1][0]
        gaps = [b[0]-a[0] for a,b in zip(samples,samples[1:])]
        exact(f"frame {group} input II",gaps,[7]*(n-1))
        root_cycle = last-2+33
        expected_roots.append(root_cycle)
        expected_divides.append(root_cycle+33)
        require(pair_cycle==root_cycle+67, f"frame {group}: wrong write phase after Newton")
        if group:
            require(first>write_pairs[group-1][0]+1, f"frame {group}: previous write not retired")
        for cycle, _ in samples:
            require(all(traces[core][t][1] >> 63 for core in CORES for t in range(cycle-2, cycle+29)),
                    f"frame {group}: non-OPR inside sample flight at C{cycle}")
            s_capture = traces[6][cycle+28][1]
            require((s_capture>>18)&7==2, f"frame {group}: wrong sum retirement target")

        for (cycle,_),(difference,square,prefix) in zip(samples,steps):
            observed[10].append((cycle+13,difference))
            observed[11].append((cycle+18,square))
            observed[12].append((cycle+30,prefix))

        seed_cycle = root_cycle+33
        require(seed_cycle in seed_words, f"frame {group}: missing SFU seed at C{seed_cycle}")
        seed = seed_words[seed_cycle]
        require(seed < 0x7f800000 and ((seed==0)==(total==0)),
                f"frame {group}: unexpected SFU seed {seed:08x} for sum {total:08x}")
        tail = reference.refine(total,seed)
        observed[12].extend(zip((root_cycle+d for d in (33,34,54,61,66)),[seed,*tail]))
        result = tail[-1]
        if total==0:
            exact("zero-distance refinement", result, 0)
        ulp = abs(result-standard)
        absolute = abs(as_float(result)-as_float(standard))
        raw_ulp = abs(seed-standard)
        raw_absolute = abs(as_float(seed)-as_float(standard))
        require(math.isfinite(as_float(result)) and ulp<=MAX_ULP,
                f"frame {group}: value {result:08x} differs from C {standard:08x} by {ulp} ULP")
        max_ulp, max_absolute = max(max_ulp,ulp), max(max_absolute,absolute)
        max_raw_ulp, max_raw_absolute = max(max_raw_ulp,raw_ulp),max(max_raw_absolute,raw_absolute)
        output.append(result)
        elapsed = pair_cycle+1-first
        print(f"group={group} n={n} first_MRA={first} last_MRA={last} root={root_cycle} "
              f"write_pair={pair_cycle} commit={pair_cycle+1} e2e={elapsed} "
              f"input_gaps={sorted(set(gaps))} intervals={len(gaps)}")
        print(f"  MB2[{address&1023}] sum={total:08x} standard={standard:08x} seed={seed:08x} "
              f"corrected={result:08x} raw_ULP={raw_ulp} final_ULP={ulp} abs_error={absolute:.12g}")
        if group==0:
            representative = elapsed,gaps[0]
    for di, expected in observed.items():
        exact(f"DI{di} full intermediate stream",ports[di],expected)
    for opcode, label, cycles in ((26,"SQRT",expected_roots),(36,"FDIV",expected_divides)):
        actual = [t for t,(_,w) in enumerate(traces[6])
                  if w>>63 and ((w>>36)&63)==opcode and (w&7)!=6]
        exact(f"on-chip {label} issue",actual,cycles)
    print(f"ordered_difference_square_prefix={3*index}/{3*index} "
          f"Newton_stages={4*len(expected_roots)}/{4*len(expected_roots)} "
          f"clean_C_vs_ordered_cmodel={len(SHAPES)}/{len(SHAPES)}")
    print(f"raw_SFU max_ULP={max_raw_ulp} max_abs={max_raw_absolute:.12g}; "
          f"corrected max_ULP={max_ulp} max_abs={max_absolute:.12g} allowed_ULP={MAX_ULP}")
    return output,representative


def verify(work,source):
    images,out = work/"run/in",work/"run/out"
    traces,(last,end) = checked_programs(images,out)
    banks = fixture_banks()
    for bank, expected in enumerate(banks):
        exact(f"MB{bank} raw input",words(images/f"udm_mb{bank}_init.hex"),expected)
    exact("MB2 prefill",words(images/"udm_mb2_init.hex"),[0]*1024)
    ports = {di:handshakes(out/f"dsw_di{di}.log",last) for di in set(ROUTES.values())|{10,12}}
    for do in (26,27,28):
        di = ROUTES[do]
        exact(f"DI{di} to DO{do}",handshakes(out/f"dsw_do{do}.log",last),ports[di])

    reads,wa,wd = ports[8],ports[9],ports[13]
    write_offsets = [PITCH*g+1 for g in range(len(SHAPES))]
    read_addresses = [0x0c000c00+PITCH*g+1+i for g,n in enumerate(SHAPES) for i in range(n)]
    exact("all input MRA",[address for _,address in reads],read_addresses)
    exact("all write addresses",[address for _,address in wa],[0x1000+offset for offset in write_offsets])
    exact("MWA/MWD pairing cycles",[t for t,_ in wd],[t for t,_ in wa])
    last_commit = wa[-1][0] + 1
    last_park = max(1 + max(t for t, (_, word) in enumerate(trace) if word != PARK)
                    for trace in traces.values())
    require(16 <= end - max(last_commit, last_park) <= 32,
            "SIMEND must follow the last commit and core park by 16-32 cycles")
    with tempfile.TemporaryDirectory(prefix="codex_cw21_ref_") as tmp:
        expected, representative = check_frames(ports,traces,reads,wa,Reference(source,tmp),banks)
    exact("all business write data",[word for _,word in wd],expected)

    mrd0 = [(t+2,banks[0][a&1023]) for t,a in reads]
    exact("MRD0 input",ports[20],mrd0)
    exact("MRD1 input",ports[21],[(t+2,banks[1][a&1023]) for t,a in reads])
    print(f"whole first_MRA={reads[0][0]} last_commit={wa[-1][0]+1} "
          f"e2e={wa[-1][0]+1-reads[0][0]}")
    print(f"UDM_write_bitmatch={len(expected)}/{len(expected)} "
          "extra_beats=0 missing_beats=0 SIMEND=1")
    return len(expected), representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archive containing run/in and run/out")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    if args.directory:
        work = args.directory.resolve()
        if (work/(CASE_ID+".c")).is_file():
            source = work
        console = work/"run/out/run_sim.log"
    else:
        work = next(p for p in source.parents if (p/"run_all.py").is_file())
        console = Path(os.environ.get("PUT_CASE_LOG",work/"run/out/run_sim.log"))
    run_binding(console)
    count,(delay,ii) = verify(work,source)
    print("=== PERFORMANCE (32 input pairs / UPT0) ===")
    print("dtype          : fp32")
    print("core           : Medm/UPT0")
    print("alu count       : 6 (2 for addresses, 3 FP32 lanes, 1 for publication)")
    print("input num       : 32")
    print(f"net throughput  : {ii} cyc/result")
    print(f"per-alu ii      : {ii * 6:.4g} alu*cyc/result")
    print("ii bound        : 7 cyc/pair")
    print(f"e2e delay       : {delay} cyc (first MRA to sole MB2 commit)")
    print(f"e2e throughput  : {delay/32:.4g} cyc/input")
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
