#!/usr/bin/env python3
"""Validate cw34_packet_proc against the independent int32 C reference."""
# 修订 2026-11-30，Codex：性能段输出 int32 主精度和 Heavy/UPT0 部署。
# 修订 2026-12-11，Codex：核对跨包读写交错、八拍候选和实际包启动间隔。

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
from itertools import pairwise
import os
from pathlib import Path
import re
import subprocess
import tempfile

BANK_DEPTH = 1024
GUARD = 0x5AA55AA5
MASK = 0xFFFFFFFF
ROUTE = {0: 20, 8: 1, 26: 0, 27: 8, 28: 9}
IMAGE_NAMES = ("H0 CP", "H0 DP", "H1 CP", "H1 DP", "H2 CP", "H2 DP", "M4", "DSW", "UCTL")
IMAGE_FILES = (
    "upu0_cp_iram_init.hex", "upu0_dp_iram_init.hex",
    "upu1_cp_iram_init.hex", "upu1_dp_iram_init.hex",
    "upu2_cp_iram_init.hex", "upu2_dp_iram_init.hex",
    "upu4_cp_iram_init.hex", "dsw_iram_init.hex", "uctl_iram_init.hex",
)
Beat = tuple[int, int]


@dataclass(frozen=True)
class Frame:
    raw_n: int
    raw_r: int
    has_buf: int
    has_rules: int
    n: int
    r: int
    image: list[list[int]]


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def word_file(path: Path, base: int = 16) -> list[int]:
    return [int(token, base) for token in path.read_text(encoding="utf-8").split()]


def u32(value: int) -> int:
    return value & 0xFFFFFFFF


def load_frame(in_dir: Path) -> Frame:
    raw_n, raw_r, has_buf, has_rules, packet_words, rule_words = word_file(
        in_dir / "cw34_parameters.txt", 10
    )
    require(has_buf in (0, 1) and has_rules in (0, 1), "invalid pointer flags")
    require(all(-(1 << 31) <= v < (1 << 31) for v in (raw_n, raw_r)), "length outside int32")
    n = max(0, raw_n) if has_buf else 0
    r = max(0, raw_r) if n and has_rules else 0
    require(8 * n <= packet_words <= 1016 and packet_words % 8 == 0, "invalid packet extent")
    require(4 * r <= rule_words <= 1020 and rule_words % 4 == 0, "invalid rule extent")
    image = [word_file(in_dir / f"udm_mb{b}_init.hex") for b in range(3)]
    for b, words in enumerate(image):
        require(len(words) == BANK_DEPTH and all(0 <= v <= 0xFFFFFFFF for v in words),
                f"Bank {b} input image size or value")
    for b, words_used in enumerate((packet_words, rule_words, 0)):
        require(image[b][0] == GUARD and all(v == GUARD for v in image[b][1 + words_used :]),
                f"Bank {b} unused words must keep the guard")
    for p in range(n):
        first = 1 + 8 * p
        require(image[0][first + 5 : first + 8] == [GUARD] * 3,
                f"packet {p}: initial status/port/hit words must be the guard")
    fixture = in_dir.parent / "cw34_fixture.txt"
    if fixture.is_file():
        records = fixture.read_text(encoding="ascii").split()
        require(list(map(int,records[:6])) == [raw_n,raw_r,has_buf,has_rules,packet_words,rule_words],
                "fixture header does not match this run")
        raw = [int(word,16) for word in records[6:]]
        require(len(raw)==packet_words+rule_words,"fixture has incorrect word count")
        packets = [word if i%8<5 else GUARD for i,word in enumerate(raw[:packet_words])]
        require(image[0][1:1+packet_words]==packets,"packet input does not match fixture")
        require(image[1][1:1+rule_words]==raw[packet_words:],"rule input does not match fixture")
    else:
        require((raw_n,raw_r,has_buf,has_rules,packet_words,rule_words)==(5,3,1,1,40,12),
                "unexpected default fixture header")
    return Frame(raw_n, raw_r, has_buf, has_rules, n, r, image)


def c_reference(frame: Frame, source: Path) -> tuple[list[list[int]], int]:
    with tempfile.TemporaryDirectory(prefix="codex_cw34_reference_") as scratch:
        library = Path(scratch) / "packet_proc.so"
        subprocess.run(
            ["/usr/bin/gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-DCASE_NO_MAIN", "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
        )
        reference = ctypes.CDLL(str(library)).packet_proc
        integer = ctypes.c_int32
        pointer = ctypes.POINTER(integer)
        reference.argtypes = (pointer, integer, pointer, integer)
        reference.restype = integer
        packet = (integer * BANK_DEPTH)(*frame.image[0])
        rules = (integer * BANK_DEPTH)(*frame.image[1])
        packet_ptr = ctypes.cast(ctypes.byref(packet, 4), pointer) if frame.has_buf else None
        rules_ptr = ctypes.cast(ctypes.byref(rules, 4), pointer) if frame.has_rules else None
        count = int(reference(packet_ptr, frame.raw_n, rules_ptr, frame.raw_r))
        final = [list(map(u32, packet)), list(map(u32, rules)), frame.image[2].copy()]
    require(final[1] == frame.image[1] and 0 <= count <= frame.n, "C reference mutated rules or count is out of range")
    final[2][1] = count
    return final, count


def instructions(path: Path):
    with path.open(encoding="utf-8") as trace:
        for row in trace:
            if row.startswith("#") or not row.strip():
                continue
            cycle, pc, word, *_ = row.split()
            yield int(cycle), int(pc), int(word, 16)


def read_start_and_end(out: Path) -> tuple[int, int]:
    console = Path(os.environ.get("PUT_CASE_LOG", out / "run_sim.log")).read_text(encoding="utf-8", errors="replace")
    require(re.search(r"^(?:-case\s*:|@ 1\. running case:)\s*cw34_packet_proc\s*$", console, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", console, re.M),
            "case or upc_noVCD.vrl run identity mismatch")
    require((console.count(">> Simulation Start") == 1 and console.count(">> Simulation End") == 1) or "upc_rls_nw.vrl" in console,
            "simulation start/end count does not match one frame")
    require(not re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
                          console, re.IGNORECASE), "simulation console reports a failure")
    start, end = [], []
    for upt in range(4):
        prefix = f"upt{upt}_" if upt else ""
        for cycle, _, word in instructions(out / f"{prefix}uctl_inst.log"):
            if word >> 63:
                continue
            if upt == 0 and (word & 0xFFFFFFFFFF) == 0x1500000101:
                start.append(cycle)
            if (word >> 37) & 31 == 15:
                end.append((upt, cycle))
    require(len(start) == 1 and len(end) == 1 and end[0][0] == 0, "incorrect UCTL launch or SIMEND count")
    require(all(word == 0x8A00FFFFFFFC0000 for t, _, word in instructions(out / "uctl_inst.log")
                if t > end[0][1]), "UCTL did not silently park after SIMEND")
    return start[0], end[0][1]


def verify_images(in_dir: Path, out: Path) -> list[tuple[int, int]]:
    counts = word_file(in_dir / "cw34_images.txt", 10)
    require(len(counts) == len(IMAGE_FILES), "image count metadata has wrong length")
    ledger = []
    for i, (name, filename, count) in enumerate(zip(IMAGE_NAMES, IMAGE_FILES, counts)):
        words = word_file(in_dir / filename)
        if count == 0:
            require(not any(words), f"{name}: inactive image must be zero")
            ledger.append((0,0))
            continue
        require(0 < count <= BANK_DEPTH == len(words) and not any(words[count:]),
                f"{name}: effective instruction count or padding")
        targets = []
        for pc, word in enumerate(words[:count]):
            if i < 6 and i % 2 == 0:
                require((word & 1023) < counts[i + 1], f"{name} pc={pc}: DP target outside image")
                if word >> 31:
                    mode = (word >> 28) & 3
                    options = ((word >> 22) & 7, (word >> 25) & 7)
                    if mode < 2:
                        options = (options[mode],)
                    for option in options:
                        if option == 0:
                            targets.append((word >> 12) & 1023)
                        elif option == 3:
                            targets.append(2)
                        elif option == 7:
                            targets.append(0)
                        else:
                            require(option in (4, 5, 6), f"{name}: unsupported branch mode {option}")
                    if word & (1 << 30):
                        require(pc + 1 < count, f"{name}: saved return PC outside image")
            elif i >= 6 and word >> 63:
                conditional = bool(word & (1 << 61))
                br0, br1 = (word >> 59) & 3, (word >> 57) & 3
                value = (word >> 48) & 511
                if (br1 if conditional else br0) == 2:
                    targets.append(value)
                if (br1 if conditional else br0) == 3:
                    targets.append(2)
                if conditional and br0 == 2:
                    require(pc + value < count, f"{name}: relative branch outside image")
                if word & (1 << 62):
                    require(pc + 1 < count, f"{name}: saved return PC outside image")
        require(all(0 <= target < count and (i < 6 or target <= 511) for target in targets),
                f"{name}: absolute branch outside image")
        ledger.append((count, max(targets, default=0)))

    route_words = [((sum((di + 1) << (6 * do) for do, di in ROUTE.items()) >> (32 * i)) & 0xFFFFFFFF)
                   for i in range(14)]
    writes = []
    for cycle, _, word in instructions(out / "dsw_inst.log"):
        dst = (word >> 32) & 31
        if word >> 63 == 0 and 16 <= dst < 30:
            writes.append((cycle, dst, u32(word)))
    require([(d, v) for _, d, v in writes] == list(zip(range(16, 30), route_words)),
            "DSW executed route configuration differs from the static route")
    return ledger


def read_port(path: Path, simend: int) -> list[Beat]:
    beats = []
    with path.open(encoding="utf-8") as trace:
        header = trace.readline().strip().removeprefix("#").split()
        require(len(header) == 4 and set(header) == {"cyc", "vld", "data", "rdy"},
                f"{path.name}: unrecognized column names")
        ic, iv, idata, ir = (header.index(k) for k in ("cyc", "vld", "data", "rdy"))
        previous = -1
        for row in trace:
            fields = row.split()
            require(len(fields) == 4, f"{path.name}: incomplete line after {previous}")
            cycle = int(fields[ic])
            valid, ready = fields[iv], fields[ir]
            require(cycle == previous + 1 and valid in ("0", "1") and ready in ("0", "1"),
                    f"{path.name}: bad cycle/handshake after {previous}")
            previous = cycle
            if valid == "1":
                require(ready == "1", f"{path.name}: blocked valid at {cycle}")
                beats.append((cycle, int(fields[idata], 16)))
    require(previous >= simend, f"{path.name}: trace ends before SIMEND, cycle {previous}")
    return beats


def compare_beats(name: str, actual: list[Beat], expected: list[Beat]) -> None:
    for i, (got, want) in enumerate(zip(actual, expected)):
        require(got == want, f"{name} beat {i}: got cyc={got[0]} {got[1]:08x}, "
                             f"expected cyc={want[0]} {want[1]:08x}")
    require(len(actual) == len(expected), f"{name}: {len(actual)} beats, expected {len(expected)}")


def check_trace(inp, out, end):
    control = []
    for core in (0, 4):
        name = f"upu{core}"
        cp = word_file(inp/f"{name}_cp_iram_init.hex")
        dp = word_file(inp/f"{name}_dp_iram_init.hex") if core == 0 else None
        ticks = 0
        for row in (out/f"{name}_inst.log").read_text(encoding="ascii").splitlines():
            if not row or row.startswith("#"):
                continue
            t,p,w,*tail = row.split()
            t,p,w = int(t),int(p),int(w,16)
            require(t == ticks and 0 <= p < len(cp) and cp[p] == w, f"{name}: CP mismatch at C{t}")
            if dp is not None:
                address,word = int(tail[0]),int(tail[1],16)
                require(0 <= address < len(dp) and dp[address] == word, f"{name}: DP mismatch at C{t}")
                control.append((t,w))
            ticks += 1
        require(ticks > end, f"{name}: trace ends before SIMEND")
    return control


def verify_business(frame, final, count, control, ports, end):
    expected_reads = [0x801+i for i in range(4*frame.r)]
    for p in range(frame.n):
        expected_reads.extend(0x401+8*p+j for j in (0,2,3))
    business = len(expected_reads)
    expected_reads.extend(0x400+i for i in range(1024))
    expected_reads.extend(0x1000+i for i in range(3))
    require([v for _,v in ports[0]] == expected_reads, "incorrect rule, packet or audit MRA")
    messages, writes, tries, packet_stops = [], [], [], []
    for p in range(frame.n):
        base = 1+8*p
        hit,ttl = final[0][base+7],frame.image[0][base+3]
        act,arg = frame.image[1][4*hit+3:4*hit+5] if hit != MASK else (0,0)
        messages.extend((ttl,hit,act,arg))
        tries.append((frame.r if hit == MASK else hit+1) if 0 < ttl < 0x80000000 else 0)
        slots = ([0] if act == 1 else []) + ([3] if act in (1,2) else []) + [5,6,7]
        writes.extend((0x400+base+j,final[0][base+j]) for j in slots)
        packet_stops.append(len(writes))
    packet_writes = len(writes)
    writes.append((0x1001,count))
    require([w for _,w in ports[1]] == messages, "incorrect TTL, hit, action or argument")
    require([w for _,w in ports[8]] == [addr for addr,_ in writes], "incorrect write mask/address")
    require([w for _,w in ports[9]] == [word for _,word in writes], "device write data differs from C")
    require([t for t,_ in ports[8]] == [t for t,_ in ports[9]], "MWA/MWD unpaired")
    a = {t for t,w in ports[0] if 0x400 <= w < 0x800}
    b = {t for t,w in ports[8] if 0x400 <= w < 0x800}
    require(not a & b, "same Bank read/write at one cycle")
    require(ports[8][-1][0]+1 < ports[0][business][0], "readback started before final commit")
    mrd0 = [(t+2,frame.image[1][addr-0x800] if addr>=0x800 else frame.image[0][addr-0x400])
            for t,addr in ports[0][:business]]
    mrd0.extend((t+2,v) for (t,_),v in zip(ports[0][business:],final[0]+final[2][:3]))
    compare_beats("original and independently read back words", ports[20], mrd0)
    require(end-ports[20][-1][0]>=16, "missing quiet window")

    header_intervals = []
    for p in range(1,frame.n):
        write_begin = packet_stops[p-2] if p>=2 else 0
        first_write = ports[8][write_begin][0]
        last_write = ports[8][packet_stops[p-1]-1][0]
        header_base = 4*frame.r+3*p
        reads = [t for t,_ in ports[0][header_base:header_base+3]]
        require(any(first_write<t<last_write for t in reads),
                f"packet {p}: next header did not overlap the previous write window")
        header_intervals.append(reads[0]-ports[0][header_base-3][0])

    candidates = [t for t,word in control if word>>10 == ((1<<16)|0x92)]
    require(len(candidates) == sum(tries), f"rule scans {len(candidates)} != {sum(tries)}")
    at, intervals = 0, []
    for p,n in enumerate(tries):
        lo,hi = ports[1][4*p][0],ports[1][4*p+1][0]
        picked = candidates[at:at+n]
        require(all(lo<t<hi for t in picked), f"packet {p}: candidate outside window")
        intervals.extend(b-a for a,b in pairwise(picked))
        at += n
    require(not intervals or set(intervals)=={8}, f"unexpected rule intervals {set(intervals)}")
    packet_ii = sum(header_intervals)/len(header_intervals) if header_intervals else None
    return packet_writes,len(candidates),max(intervals,default=None),packet_ii


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=Path.cwd(),help="runtime root or archive")
    work = parser.parse_args().run_dir.resolve()
    inp,out = work/"run/in",work/"run/out"
    source = work/"cw34_packet_proc.c"
    if not source.is_file():
        source = Path(__file__).resolve().with_name("cw34_packet_proc.c")
    try:
        frame=load_frame(inp)
        final,count=c_reference(frame,source)
        launch,end=read_start_and_end(out)
        ledger=verify_images(inp,out)
        control=check_trace(inp,out,end)
        ports={i:read_port(out/f"dsw_di{i}.log",end) for i in set(ROUTE.values())}
        for do in (0,26,27,28):
            compare_beats(f"DO{do}",read_port(out/f"dsw_do{do}.log",end),ports[ROUTE[do]])
        for do in (1,4,6,32,38,48,49,52,55,58):
            compare_beats(f"unused DO{do}",read_port(out/f"dsw_do{do}.log",end),[])
        writes,scans,ii,packet_ii=verify_business(frame,final,count,control,ports,end)
        first=ports[0][4*frame.r][0] if frame.n else launch
        last=ports[8][-1][0]+1
        if not (work/"run/cw34_fixture.txt").is_file():
            require(ii is not None and ii<=8 and last-first<=420,"default performance target missed")
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        print(f"RESULT: FAIL ({exc})")
        return 1
    print(f"cw34_packet_proc int32: {frame.n} packets, {frame.r} rules, n_fwd={count}")
    print(f"candidate scans={scans} packet writes={writes} + 1 return readback_words=1027 "
          "bank_port_conflicts=0 extra_beats=0 missing_beats=0")
    print("IRAM used/max target: "+", ".join(f"{name}={n}/{t}" for name,(n,t) in zip(IMAGE_NAMES,ledger) if n))
    print("=== PERFORMANCE (Packet MAT / UPT0) ===")
    print("dtype          : int32")
    print("core           : Mixed/UPT0")
    print("alu count      : 3")
    print(f"input num      : {frame.n}")
    print(f"net throughput : {ii} cyc/rule" if ii else "net throughput : N/A")
    print(f"per-alu ii     : {3*ii} alu*cyc/rule" if ii else "per-alu ii     : N/A")
    print(f"e2e delay      : {last-first} cyc (C{first} to return commit C{last})")
    print(f"alu*e2e        : {3*(last-first)}")
    if packet_ii is not None:
        print(f"packet ii      : {packet_ii:.6g} cyc/packet (adjacent header requests)")
        print(f"packet alu_ii  : {3*packet_ii:.6g} alu*cyc/packet")
    if frame.n:
        print(f"e2e throughput : {(last-first)/frame.n:.6g} cyc/packet")
        print(f"per-alu e2e    : {3*(last-first)/frame.n:.6g} alu*cyc/packet")
    print("=== SUMMARY ===")
    print(f"bit_match      : {frame.n+1}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
