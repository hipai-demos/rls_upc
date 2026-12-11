#!/usr/bin/env python3
"""Check the native runtime CSR DFS against clean C and UDM traffic."""

import argparse
import ctypes
from pathlib import Path
import subprocess
import tempfile


WORDS_PER_BANK = 1024
GUARD = 0x5AA55AA5
MB0, MB1, MB2, MB3, MB4 = (1 << (bank + 10) for bank in range(5))
TWO_CORE_ROUTES = {8: 20, 10: 9, 26: 8, 27: 10, 28: 11}
DIRECT_ROUTES = {8: 20, 26: 8, 27: 9, 28: 8}
SIMEND = 0x1EF00000000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    for i, (got, want) in enumerate(zip(actual, expected)):
        require(got == want, f"{label} at item {i}: got {got!r}, expected {want!r}")
    require(len(actual) == len(expected),
            f"{label}: got {len(actual)} items, expected {len(expected)}")


def words(path):
    result = [int(word, 16) for word in path.read_text(encoding="ascii").split()]
    require(len(result) == WORDS_PER_BANK, f"{path.name}: expected 1024 words")
    return result


def signed(word):
    return ctypes.c_int32(word).value


def input_graph(inp):
    descriptor = words(inp / "udm_mb0_init.hex")
    edge_bank = words(inp / "udm_mb1_init.hex")
    n, start, m = map(signed, descriptor[:3])
    require(n <= 1020 and 0 <= m <= WORDS_PER_BANK, f"descriptor out of range: n={n}, m={m}")
    offset_end = n + 4 if n > 0 else 3
    offsets = descriptor[3:offset_end]
    if n > 0:
        require(offsets[0] == 0 and offsets[-1] == m and offsets == sorted(offsets),
                "CSR offsets must start at zero, be nondecreasing, and end at m")
    require(all(word == GUARD for word in descriptor[offset_end:]), "MB0 guard init")
    require(all(word == GUARD for word in edge_bank[m:]), "MB1 guard init")
    for bank in (2, 3, 4):
        require(all(word == GUARD for word in words(inp / f"udm_mb{bank}_init.hex")),
                f"MB{bank} must initially contain guards")
    return n, start, offsets, list(map(signed, edge_bank[:m]))


def c_dfs(source, n, start, offsets, edges):
    order = (ctypes.c_int32 * max(n, 0))()
    c_offsets = (ctypes.c_int32 * len(offsets))(*offsets)
    c_edges = (ctypes.c_int32 * len(edges))(*edges)
    count = ctypes.c_int32()
    with tempfile.TemporaryDirectory(prefix="codex_cw07_dfs_ref_") as temp:
        library = Path(temp) / "reference.so"
        subprocess.run(["gcc", "-std=c11", "-O2", "-fPIC", "-shared", "-DCASE_NO_MAIN",
                        str(source), "-o", str(library)], check=True)
        dfs = ctypes.CDLL(str(library)).DFS
        ptr = ctypes.POINTER(ctypes.c_int32)
        dfs.argtypes = [ctypes.c_int32, ptr, ptr, ctypes.c_int32, ptr, ptr]
        dfs.restype = None
        dfs(n, c_offsets, c_edges, start, order, ctypes.byref(count))
    require(0 <= count.value <= max(n, 0), "C result count out of range")
    return list(order[:count.value])


def transaction_plan(n, start, offsets, edges, c_order, direct, tail_elision):
    """Reconstruct the ordered CSR, stack, bitmap, and result transactions."""
    expected = []
    order = []
    frames = []
    bitmap_bits = 1 if direct else 32
    tag = 0x03000000 if direct else 0
    visited = [0] * ((max(n, 0) + bitmap_bits - 1) // bitmap_bits)

    def read(address, value):
        expected.append(("MRA", address, value & 0xFFFFFFFF))

    def write(address, value):
        expected.append(("MWA/MWD", address, value & 0xFFFFFFFF))

    def mark(vertex):
        word, bit = divmod(vertex, bitmap_bits)
        before = visited[word]
        if n > 32:
            read(MB4 + word, before)
        mask = 1 << bit
        if before & mask:
            return False
        visited[word] = before | mask
        if n > 32:
            write(MB4 + word, visited[word])
        return True

    def enter(vertex):
        order.append(vertex)
        write(MB2 + len(order), vertex)
        first, last = offsets[vertex:vertex+2]
        read(MB0 + 3 + vertex, first)
        read(MB0 + 4 + vertex, last)
        return first, last

    def frame_word(first, last):
        return ((MB1 + last) << (12 if direct else 16)) | (MB1 + first) | tag

    read(MB0, n)
    if n > 0:
        read(MB0 + 1, start)
    if 0 <= start < n:
        if n > 32:
            for word in range(len(visited)):
                write(MB4 + word, 0)
        require(mark(start), "root unexpectedly marked")
        cursor, end = enter(start)
        while True:
            if cursor == end:
                if not frames:
                    break
                cursor, end = frames.pop()
                read(MB3 + len(frames), frame_word(cursor, end))
                continue
            vertex = edges[cursor]
            read(MB1 + cursor, vertex)
            cursor += 1
            if 0 <= vertex < n and mark(vertex):
                if not tail_elision or cursor < end:
                    write(MB3 + len(frames), frame_word(cursor, end))
                    frames.append((cursor, end))
                cursor, end = enter(vertex)

    exact("preorder traversal vs C", order, c_order)
    write(MB2, len(c_order))
    readback = len(expected)
    result = [len(c_order), *c_order, *([GUARD] * (max(n, 0) + 1 - len(c_order)))]
    for offset, value in enumerate(result):
        read(MB2 + offset, value)
    return expected, readback


def beats(path, until):
    result = []
    last = -1
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            cycle, valid, word, ready = line.split()
            tick = int(cycle)
            require(tick == last + 1 and valid in ("0", "1") and ready in ("0", "1"),
                    f"{path.name}: malformed cycle {tick}")
            last = tick
            if valid == "1":
                require(tick < until and ready == "1", f"{path.name}: blocked or post-SIMEND C{tick}")
                result.append((tick, int(word, 16)))
    require(last >= until, f"{path.name}: trace ends before SIMEND")
    return result


def check_native(inp, out, routes, direct):
    sizes = {}
    last_ticks = {}
    simends = []
    last_active = None
    units = ("uctl", "dsw", "upu4") if direct else ("uctl", "dsw", "upu4", "upu5")
    for unit in units:
        suffix = "_cp" if unit.startswith("upu") else ""
        image = words(inp / f"{unit}{suffix}_iram_init.hex")
        used = max((pc + 1 for pc, word in enumerate(image) if word), default=0)
        require(0 < used <= 1024, f"{unit}: IRAM words {used} outside 1..1024")
        for pc, word in enumerate(image[:used]):
            if not word >> 63:
                continue
            stat = (word >> 61) & 1
            no, yes = (word >> 59) & 3, (word >> 57) & 3
            branch = (word >> 48) & 511
            require(no != 2 or (pc + branch if stat else branch) < used,
                    f"{unit} PC{pc}: invalid false branch")
            require(not stat or yes != 2 or branch < used,
                    f"{unit} PC{pc}: invalid true branch")
        sizes[unit] = used
        if direct and unit == "upu4":
            park_pc = used - 1
            require(image[park_pc] == (0x9000ffffffffffff | park_pc << 48),
                    "M4 final instruction is not a self-loop")
        dsw_updates = []
        last = -1
        with (out / f"{unit}_inst.log").open(encoding="ascii") as stream:
            for line in stream:
                if not line.strip() or line.startswith("#"):
                    continue
                cycle, pc, word = line.split()
                tick, addr, instruction = int(cycle), int(pc), int(word, 16)
                require(tick == last + 1 and 0 <= addr < used and image[addr] == instruction,
                        f"{unit}: instruction image mismatch or incomplete trace at C{tick}")
                last = tick
                if direct and unit == "upu4" and addr != used - 1:
                    last_active = tick
                if unit == "uctl" and instruction == SIMEND:
                    simends.append(tick)
                if unit == "dsw" and 16 <= instruction >> 32 < 30:
                    dsw_updates.append((tick, addr))
        require(last >= 0, f"{unit}: empty trace")
        last_ticks[unit] = last
        if unit == "dsw":
            exact("DSW initial, static route writes", dsw_updates, [(i, i) for i in range(14)])
            require(all(word >> 32 == 16 + i for i, word in enumerate(image[:14])),
                    "DSW image does not contain fourteen sequential route writes")
            route_image = sum((word & 0xFFFFFFFF) << (32*i) for i, word in enumerate(image[:14]))
            expected = sum((di + 1) << (6*do) for do, di in routes.items())
            require(route_image == expected, "DSW unexpected connection")
    require(len(simends) == 1, f"expected exactly one SIMEND, got {len(simends)}")
    end = simends[0]
    for unit, last in last_ticks.items():
        require(last >= end, f"{unit}_inst.log: trace ends at C{last} before SIMEND C{end}")
    if direct:
        require(last_active is not None and end - last_active - 1 >= 16,
                "M4 did not park for 16 cycles before SIMEND")
    return end, sizes


def verify(root, source, direct, tail_elision):
    inp, out = root / "run/in", root / "run/out"
    n, start, offsets, edges = input_graph(inp)
    c_order = c_dfs(source, n, start, offsets, edges)
    expected, readback = transaction_plan(n, start, offsets, edges, c_order, direct, tail_elision)
    routes = DIRECT_ROUTES if direct else TWO_CORE_ROUTES
    end, sizes = check_native(inp, out, routes, direct)
    d0 = beats(out / "dsw_di8.log", end)
    d1 = beats(out / "dsw_di9.log", end)
    responses = beats(out / "dsw_di20.log", end)

    if direct:
        for do, signal in ((26, d0), (27, d1), (28, d0)):
            exact(f"DSW DO{do} direct route", beats(out / f"dsw_do{do}.log", end), signal)
        shared = dict(d0)
        write_ticks = {tick for tick, _ in d1}
        write_pairs = []
        for tick, address in d1:
            require(tick in shared, f"write address without data at C{tick}")
            data = shared[tick]
            require((data >> 26) & 3 == 0 and ((data >> 10) & 0xFFFF).bit_count() != 1,
                    f"write data decodes as a read at C{tick}")
            write_pairs.append((tick, address, data))
        reads = [(tick, address) for tick, address in d0 if tick not in write_ticks]
        for di in (10, 11):
            exact(f"idle DI{di}", beats(out / f"dsw_di{di}.log", end), [])
    else:
        addresses = beats(out / "dsw_di10.log", end)
        data = beats(out / "dsw_di11.log", end)
        for do, signal in ((26, d0), (27, addresses), (28, data)):
            exact(f"DSW DO{do} remote writer route", beats(out / f"dsw_do{do}.log", end), signal)
        exact("paired write cycles", [tick for tick, _ in addresses], [tick for tick, _ in data])
        write_pairs = [(tick, address, word)
                       for (tick, address), (_, word) in zip(addresses, data)]
        commands = [(tick + beat - 7, value)
                    for tick, address, word in write_pairs
                    for beat, value in enumerate((address, word))]
        exact("M4 write commands", d1, commands)
        reads = d0

    exact("MRD response cycles", [tick for tick, _ in responses], [tick + 2 for tick, _ in reads])
    traffic = [(tick, "MRA", address, word) for (tick, address), (_, word) in zip(reads, responses)]
    traffic.extend((tick, "MWA/MWD", address, data) for tick, address, data in write_pairs)
    traffic.sort()
    exact("runtime CSR, stack, bitmap, and independent readback",
          [item[1:] for item in traffic], expected)
    for prior, current in zip(traffic, traffic[1:]):
        require(prior[0] < current[0], f"serial controller conflicts at C{current[0]}")
    final_commit = traffic[readback - 1][0] + 1
    require(traffic[readback][0] > final_commit, "independent readback started before count commit")
    if direct:
        require(end - responses[-1][0] >= 16, "less than 16 quiet cycles after the final readback")

    alu = 2 if direct else 4
    stack_reads = sum(MB3 <= address < MB3 + WORDS_PER_BANK for _, address in reads)
    stack_writes = sum(MB3 <= address < MB3 + WORDS_PER_BANK for _, address, _ in write_pairs)
    order_ticks = [tick for tick, address, _ in write_pairs if MB2 < address < MB2 + WORDS_PER_BANK]
    intervals = [b - a for a, b in zip(order_ticks, order_ticks[1:])]
    average = sum(intervals) / len(intervals) if intervals else None
    throughput = f"{average:.6g} cyc/result" if average is not None else "N/A"
    efficiency = f"{alu * average:.6g} ALU*cyc/result" if average is not None else "N/A"
    segment = [q[0] - p[0] for p, q in zip(traffic, traffic[1:])
               if p[1] == q[1] == "MRA" and MB1 <= p[2] < MB1 + len(edges) and q[2] == p[2] + 1]
    delay = final_commit - reads[0][0]
    result_words = len(c_order) + 1
    independent = len(traffic) - readback

    print(f"DFS n={n} start={start} m={len(edges)} count={len(c_order)}")
    print(f"reads={len(reads)}, writes={len(write_pairs)}, independent readback={independent}")
    print(f"stack pushes={stack_writes}, pops={stack_reads}; adjacent uninterrupted edge gaps={sorted(set(segment))}")
    print(f"IRAM={sizes}, SIMEND C{end}, descriptor C{reads[0][0]}, count commit C{final_commit}")
    print(f"bitmatch PASS {result_words} count/order words; {independent - result_words} independent guards")
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print("core           : Medm/UPT0")
    print(f"alu count      : {alu} (0 Heavy + {alu // 2} Medm; {alu // 2} UPU cores)")
    print(f"input num      : {max(1, n)}")
    print(f"net throughput : {throughput}")
    print(f"per-alu ii     : {efficiency}")
    print(f"e2e delay      : {delay} cycles")
    print(f"e2e throughput : {delay / max(1, n):.6g} cyc/input")
    print("=== SUMMARY ===")
    print(f"bit_match      : {result_words}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path.cwd())
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--two-core", action="store_true", help="check the acknowledged-writer comparison")
    parser.add_argument("--full-stack", action="store_true", help="check the unpruned continuation comparison")
    args = parser.parse_args()
    reference = args.reference or next((p for p in (
        Path(__file__).resolve().with_name("cw07_DFS.c"),
        Path.cwd() / "app/cw07_DFS/cw07_DFS.c",
    ) if p.is_file()), None)
    try:
        require(reference is not None, "cannot locate cw07_DFS.c; pass --reference")
        verify(args.run_dir.resolve(), reference.resolve(), not args.two_core, not args.full_stack)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"cw07_DFS FAIL: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
