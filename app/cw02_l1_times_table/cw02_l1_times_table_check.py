#!/usr/bin/env python3
"""Check runtime n, the product counter, every product transaction and the final drain."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CASE_ID = "cw02_l1_times_table"
LENGTHS = (9, 16, 1, 0, -3)
PITCH = 192
FRAME_SPAN = 240
C_GUARD = 0x5aa55aa5
PARK = 0x8a00ffffffffffff
SIMEND = 0x1ef00000000
CORE = 4
READ_ROUTES = {8: 21, 28: 8, 29: 9}
WRITE_ROUTES = {8: 21, 28: 8, 27: 9}
PRODUCT_ENTRY_PC = 26
MAX_N = 19
FRAME_EXIT_PC = PRODUCT_ENTRY_PC + MAX_N * (MAX_N + 1) // 2
COUNT_LOAD_PC = 20
COUNT_RUN_PC = 23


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
            active = upt == 0 and engine in ("dsw", "uctl", f"upu{CORE}")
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
                traces["dsw"] = check_dsw(image, trace)
                print(f"DSW IRAM={used}/1024 routing_windows={len(traces['dsw'])}")
            else:
                exact(f"M{CORE} lane modes", [w & 0xffffffff for _, w in trace if w >> 32 == 15], [0])
                traces[CORE] = trace
                print(f"M{CORE} IRAM={used}/1024 direct_targets={targets}")
    require(count == 76 and ctl is not None, "incomplete IRAM or missing control trace")
    return traces, ctl



def check_dsw(image, trace):
    read_route = sum((di + 1) << (6 * do) for do, di in READ_ROUTES.items())
    write_route = sum((di + 1) << (6 * do) for do, di in WRITE_ROUTES.items())
    exact("initial DSW SDO registers", image[:14],
          [((0x10 + i) << 32) | ((read_route >> (32 * i)) & 0xffffffff) for i in range(14)])
    changes = [(t, word) for t, (_, word) in enumerate(trace[14:], 14)
               if 0x10 <= (word >> 32) <= 0x1d]
    alternation = [(0x15 << 32) | ((route >> (32 * 5)) & 0xffffffff)
                   for route in (write_route, read_route)]
    exact("DSW SDO5 write/read alternation", [word for _, word in changes], alternation * len(LENGTHS))
    require(all(word == PARK for _, word in trace[changes[-1][0]+1:]),
            "DSW must park after restoring the last read route")
    return [(on[0], off[0]) for on, off in zip(changes[::2], changes[1::2])]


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


def clean_c(source, lengths):
    word = ctypes.c_uint32
    pointer = ctypes.POINTER(ctypes.c_int32)
    outputs = []
    with tempfile.TemporaryDirectory(prefix="codex_cw02_ref_") as tmp:
        library = Path(tmp)/"reference.so"
        subprocess.run(["/usr/bin/gcc","-std=c11","-O2","-Wall","-Wextra","-Werror",
            "-DCASE_NO_MAIN","-shared","-fPIC",str(source/(CASE_ID+".c")),"-o",str(library)],
            check=True)
        api = ctypes.CDLL(str(library))
        times_table = api.times_table
        times_table.argtypes = [ctypes.c_int32,pointer]
        times_table.restype = None
        for n in lengths:
            length = n*(n+1)//2 if n>0 else 0
            image = (word*(length+2))(*([C_GUARD]*(length+2)))
            times_table(n,ctypes.cast(ctypes.byref(image,4),pointer))
            exact(f"clean C n={n} guards",[image[0],image[-1]],[C_GUARD,C_GUARD])
            outputs.append(list(image[1:-1]))
    return outputs


def dynamic_count(trace,cycle,register,source):
    pc,reg = trace[cycle]
    preceding = trace[cycle-1][1]
    require(reg>>63==0 and (reg>>37)&31==5 and (reg>>32)&31==register
            and preceding>>63 and (preceding>>6)&7==source,
            f"C{cycle} PC{pc}: timer does not use its on-chip GPR value")


def check_compute(trace, descriptors, lengths, outputs):
    expected_body, expected_runs = [], []
    want_wa, want_wd = [], []
    frame_delays = []
    for g, ((first, _), n, values) in enumerate(zip(descriptors, lengths, outputs)):
        t = first - 2
        capture, compare, guard = (trace[t+i] for i in (6, 7, 10))
        require(capture[0] == 11 and ((capture[1] >> 24) & 7) == 5, "runtime n capture window")
        require(compare[0] == 12 and ((compare[1] >> 36) & 63) == 4 and (compare[1] & 63) == 46,
                "runtime n signed comparison")
        require(guard[0] == 15 and (guard[1] >> 61) & 1, "phase before non-positive guard")
        require(trace[t+11][0] == (16 if n > 0 else FRAME_EXIT_PC), "positive/empty branch for n")
        if n <= 0:
            print(f"group={g} n={n} first_MRA={first} MRD={first+2} product_writes=0")
            continue

        require(n <= MAX_N, f"group {g}: n exceeds the {PITCH}-word output page")
        count_steps = [(26, 5, 5, 5), (17, 5, 4, 7), (1, 5, 4, 7)]
        for i, (op, a, b, c) in enumerate(count_steps):
            pc, instruction = trace[t+11+i]
            require(pc == 16+i and (instruction >> 36) & 63 == op
                    and instruction & 511 == a | (b << 3) | (c << 6)
                    and (instruction >> 18) & 7 == 5,
                    f"group {g}: triangular count instruction {i}")
        require(trace[t+15][0] == COUNT_LOAD_PC, "CNT0 runtime load PC")
        dynamic_count(trace, t+15, 0, 5)
        require(trace[t+16] == (21, 0x0000000300000001), "CNT0 carry status mask")
        run = t+18
        require(trace[run] == (COUNT_RUN_PC, 0x00000002000001e1), "CNT0 start")
        expected_runs.append(run)

        first_product = run+3
        commit = first_product+len(values)+2
        require(trace[commit-2][0] == FRAME_EXIT_PC, f"group {g}: CNT0 final product exit")
        for row in range(1, n+1):
            for column in range(row):
                index = row*(row-1)//2 + column
                cycle = first_product+index
                pc, instruction = trace[cycle]
                require(pc == PRODUCT_ENTRY_PC+index, f"C{cycle}: unexpected product PC {pc}")
                src0, src1, dest = ((1, 4, 1), (1, 1, 0), (0, 1, 0))[min(column, 2)]
                require((instruction >> 42) & 63 == 0 and (instruction >> 36) & 63 == 0
                        and (instruction >> 48) & 0x7fff == (0x2400 | FRAME_EXIT_PC)
                        and instruction & 0x3f == (src1 << 3) | src0
                        and (instruction >> 9) & 0x3f == 35 and (instruction >> 18) & 7 == dest
                        and (instruction >> 27) & 7 == 3,
                        f"C{cycle}: arithmetic, address feedback or carry exit differs")
                expected_body.append(cycle)
                want_wa.append((cycle+2, 0x1000+PITCH*g+1+index))
                want_wd.append((cycle+2, values[index]))
        delay = commit-first
        frame_delays.append((n, len(values), delay))
        print(f"group={g} n={n} products={len(values)} first_MRA={first} MRD={first+2} "
              f"first_pair={first_product+2} last_pair={commit-1} last_commit={commit} "
              f"e2e={delay} stream_II={1 if n > 1 else 'NA'}")

    exact("all actual product OPRs", [t for t, (pc, _) in enumerate(trace)
                                    if PRODUCT_ENTRY_PC <= pc < FRAME_EXIT_PC], expected_body)
    exact("all actual CNT0 starts", [t for t, (pc, _) in enumerate(trace) if pc == COUNT_RUN_PC],
          expected_runs)
    exact("write windows open once per positive frame",
          [t for t, (_, word) in enumerate(trace) if word == 0x0000000d0000fefe],
          [t-1 for t in expected_runs])
    return want_wa, want_wd, frame_delays


def verify(work,source,lengths):
    images,out = work/"run/in",work/"run/out"
    traces,(last,end) = checked_programs(images,out)
    inputs = [n&0xffffffff for n in lengths]
    exact("MB0 descriptor-only image",words(images/"udm_mb0_init.hex"),inputs+[0]*(1024-len(inputs)))
    exact("MB2 zero init",words(images/"udm_mb2_init.hex"),[0]*1024)
    tx0 = handshakes(out/"dsw_di8.log", last)
    tx1 = handshakes(out/"dsw_di9.log", last)
    mrd = handshakes(out/"dsw_di21.log", last)
    wa = handshakes(out/"dsw_do27.log", last)
    wd = handshakes(out/"dsw_do28.log", last)
    exact("M4.TX0 to UDM.MWD", tx0, wd)
    exact("all paired write cycles", [t for t, _ in wa], [t for t, _ in wd])
    tx1_beats = dict(tx1)
    for cycle, address in wa:
        require(tx1_beats.pop(cycle, None) == address, f"C{cycle}: M4.TX1 to UDM.MWA differs")
    # The model exposes TX1 but does not log DO29. Addresses left after matching
    # every DO27 write must be descriptor reads in the verified DSW read windows.
    desc = list(tx1_beats.items())
    exact("all descriptor read addresses", [a for _, a in desc],
          [0x400+g for g in range(len(inputs))])
    uctl = native_trace(out/"uctl_inst.log")
    pulses = [t for t, (_, word) in enumerate(uctl) if word == 0x0000001500000100]
    exact("UCTL bootstrap and per-frame pulse cadence", pulses,
          [20+i*FRAME_SPAN for i in range(len(inputs)+1)])
    exact("actual length MRA vs start pulse", [t for t, _ in desc], [t+5 for t in pulses[1:]])
    exact("all length MRD", mrd, [(t+2, value) for (t, _), value in zip(desc, inputs)])
    outputs = clean_c(source, lengths)
    trace = traces[CORE]
    expected_wa, expected_wd, frame_delays = check_compute(trace, desc, lengths, outputs)
    exact("all MWA address/phase", wa, expected_wa)
    exact("all MWD values/phase", wd, expected_wd)
    windows = traces["dsw"]
    exact("DSW write windows locked to the frame cadence", windows,
          [(t+14, t+28+MAX_N*(MAX_N+1)//2) for t, _ in desc])
    start = 0
    for group, ((descriptor, _), (write_on, write_off), values) in enumerate(zip(desc, windows, outputs)):
        stop = start + len(values)
        next_read = desc[group+1][0] if group+1 < len(desc) else end
        require(descriptor < write_on < write_off < next_read and
                all(write_on < t < write_off for t, _ in wa[start:stop]),
                f"group {group}: accesses outside DSW route window")
        start = stop
    last_commit = wa[-1][0]+1 if wa else None
    active = (trace, native_trace(out/"dsw_inst.log"))
    require(all(len(engine) > end for engine in active), "active trace ends before SIMEND")
    core_park, dsw_park = (1+max(t for t, (_, word) in enumerate(engine) if word != PARK)
                           for engine in active)
    drained = max(core_park, dsw_park, last_commit if last_commit is not None else 0)
    require(end == pulses[-1]+FRAME_SPAN and end-drained >= 16,
            f"SIMEND C{end} violates the last slot or the quiet window after C{drained}")
    count = len(expected_wa)
    print(f"last_commit={last_commit} M{CORE}_park=C{core_park} DSW_park=C{dsw_park} "
          f"SIMEND=C{end} quiet_cycles={end-drained}")
    print(f"write_bitmatch={count}/{count} descriptor_reads={len(desc)} "
          "extra_beats=0 missing_beats=0 SIMEND=1")
    return count,frame_delays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,help="archive containing run/in and run/out")
    parser.add_argument("--lengths", nargs=len(LENGTHS), type=int, default=LENGTHS,
                        help="expected MB0 lengths for a frozen-image replay")
    args = parser.parse_args()
    if any(not -(1 << 31) <= n <= MAX_N for n in args.lengths):
        parser.error(f"lengths must be signed 32-bit values no larger than {MAX_N}")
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
    count,frame_delays = verify(work,source,args.lengths)
    if frame_delays:
        n,products,delay = frame_delays[0]
        print(f"=== PERFORMANCE (n={n}, {products} products / UPT0) ===")
        print("dtype           : int32")
        print("core            : Medm/UPT0")
        print("alu count       : 2 (1 Medm core)")
        print(f"input num       : {products} (products)")
        print("net throughput  : 1 cyc/product (across rows)")
        print("per-alu ii      : 2 alu*cyc/product")
        print("ii bound        : 1 cyc/product")
        print(f"e2e delay       : {delay} cyc (first n MRA to last MB2 commit)")
        print(f"e2e throughput  : {delay/products:.4g} cyc/product")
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
        sys.exit(1)
