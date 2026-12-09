#!/usr/bin/env python3
"""Check the complete cw38 business UDM transaction trace.

r0p0: Check the original unit-matrix TX image.
r0p1: Verify partial pivoting, all FP32 stage writes, final status and readback.
      Codex, 2026/11/27.
r0p2: 性能段输出本实现的 fp32 主精度。 Codex, 2026/11/30.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


CASE = "cw38_gaussian_elim"
SOURCE = Path(__file__).resolve().parent
OFFSET = 8
DEPTH = 1024
SENTINEL = 0x5AA55AA5
ROWS = range(4)
WRITE_PORTS = {1: (10, 11), 2: (9, 13), 3: (14, 15)}
ROUTES = {8: 20, 10: 20, 12: 20, 14: 20, 13: 11, 15: 11, 26: 8,
          27: 10, 28: 11, 30: 9, 31: 13, 33: 14, 34: 15}
PHASE_STARTS = (0, 320, 608, 864)
FINAL = 1088
II_BOUND = 20
II_PLAN = 32

Beat = tuple[int, int]
Instruction = tuple[int, int, int]


@dataclass
class Reference:
    status: int
    solution: list[int]
    pivots: list[int]
    stages: list[list[int]]


def repo_root() -> Path:
    for parent in SOURCE.parents:
        if (parent / "run_all.py").is_file():
            return parent
    raise ValueError("use --run-dir to locate the archived run")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_hex(path: Path, bits: int) -> list[int]:
    words = [int(word, 16) for word in path.read_text(encoding="ascii").split()]
    require(len(words) == DEPTH and all(0 <= word < (1 << bits) for word in words),
            f"{path.name}: expected {DEPTH} {bits}-bit words")
    return words


def read_instructions(path: Path) -> list[Instruction]:
    instructions = []
    for line in path.read_text(encoding="ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        cycle, pc, word = line.split()
        require(int(cycle) == len(instructions), f"{path.name}: discontinuous cycle {cycle}")
        instructions.append((int(cycle), int(pc), int(word, 16)))
    require(bool(instructions), f"{path.name}: missing instruction trace")
    return instructions


def read_beats(path: Path, through_cycle: int) -> list[Beat]:
    lines = path.read_text(encoding="ascii").splitlines()
    require(bool(lines), f"{path.name}: empty port trace")
    header = lines[0].strip()
    require(header in ("# cyc vld data rdy", "# cyc data vld rdy"),
            f"{path.name}: unknown port trace header {header!r}")
    beats = []
    last = -1
    for line in lines[1:]:
        cycle, first, second, ready = line.split()
        tick = int(cycle)
        valid, data = (first, second) if header == "# cyc vld data rdy" else (second, first)
        require(tick == last + 1 and valid in ("0", "1") and ready in ("0", "1"),
                f"{path.name}: invalid sample {line!r}")
        if valid == "1":
            require(ready == "1", f"{path.name}: backpressure at {tick}")
            beats.append((tick, int(data, 16)))
        last = tick
    require(last >= through_cycle, f"{path.name}: trace stopped before SIMEND")
    return beats


def run_reference(bank: list[int]) -> Reference:
    a = (ctypes.c_uint32 * 16)(*(bank[OFFSET + 5*r + j] for r in ROWS for j in ROWS))
    b = (ctypes.c_uint32 * 4)(*(bank[OFFSET + 5*r + 4] for r in ROWS))
    standard_x = (ctypes.c_uint32 * 4)(*([SENTINEL] * 4))
    model_x = (ctypes.c_uint32 * 4)(*([SENTINEL] * 4))
    stages = (ctypes.c_uint32 * 80)()
    pivots = (ctypes.c_int * 4)()
    completed = ctypes.c_int()
    require(all((word & 0x7F800000) != 0x7F800000 for word in [*a, *b]),
            "fixture is outside the approved finite-input domain")

    with TemporaryDirectory(prefix="codex_cw38_ref_") as tmp:
        lib_path = Path(tmp) / "cw38_ref.so"
        subprocess.run(
            ["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC",
             "-DCASE_NO_MAIN", "-ffp-contract=off", "-fno-fast-math",
             str(SOURCE / f"{CASE}.c"), str(SOURCE / f"{CASE}_cmodel.c"), "-lm", "-o", str(lib_path)],
            check=True,
        )
        libc = ctypes.CDLL(None)
        require(libc.fegetround() == 0, "host reference requires round to nearest, ties to even")
        lib = ctypes.CDLL(str(lib_path))
        standard = lib.gaussian_elim4
        model = lib.gaussian_elim4_model
        standard.argtypes = [ctypes.c_void_p] * 3
        model.argtypes = [ctypes.c_void_p] * 6
        standard.restype = model.restype = ctypes.c_int
        std_status = standard(a, b, standard_x)
        mod_status = model(a, b, model_x, stages, pivots, ctypes.byref(completed))

    require(std_status == mod_status and std_status in (0, -1),
            f"clean C/model status differ: {std_status} / {mod_status}")
    require(list(standard_x) == list(model_x), "clean C/model differ at 0 ULP")
    require((mod_status == 0 and completed.value == 4) or
            (mod_status == -1 and 0 <= completed.value < 4 and list(model_x) == [SENTINEL] * 4),
            "invalid model stage count or singular reference write")
    snapshots = [list(stages[20*k:20*(k+1)]) for k in range(completed.value)]
    require(all((word & 0x7F800000) != 0x7F800000 for snapshot in snapshots for word in snapshot),
            "fixture leaves the approved finite arithmetic domain")
    return Reference(mod_status, list(model_x), list(pivots), snapshots)


def inspect_image(input_dir: Path, output_dir: Path, name: str) -> list[Instruction]:
    image = read_hex(input_dir / f"{name}_iram_init.hex", 64)
    absolute = []
    relative = []
    for pc, word in enumerate(image):
        if not word >> 63:
            continue
        stat = (word >> 61) & 1
        sel0, sel1 = (word >> 59) & 3, (word >> 57) & 3
        value = (word >> 48) & 0x1FF
        if (stat == 0 and sel0 == 2) or (stat == 1 and sel1 == 2):
            require(value <= 511 and bool(image[value]), f"{name} {pc}: bad absolute target {value}")
            absolute.append(value)
        if stat and sel0 == 2:
            require(pc + value < DEPTH and bool(image[pc + value]),
                    f"{name} {pc}: bad relative offset {value}")
            relative.append((pc, value, pc + value))
    trace_name = name.removesuffix("_cp") + "_inst.log"
    trace = read_instructions(output_dir / trace_name)
    for cycle, pc, word in trace:
        require(0 <= pc < DEPTH and image[pc] == word, f"{name}: image/trace mismatch @{cycle}, PC {pc}")
    span = max((pc + 1 for pc, word in enumerate(image) if word), default=0)
    print(f"image {name}: words={sum(bool(word) for word in image)} span={span} "
          f"max_absolute={max(absolute, default=0)} relative={relative}")
    return trace


def check_control(input_dir: Path, output_dir: Path, sim_log: Path) -> tuple[int, int]:
    console = sim_log.read_text(encoding="utf-8")
    require(re.search(r"^-case\s*:\s*" + CASE + r"\s*$", console, re.M)
            and re.search(r"^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", console, re.M)
            and console.count(">> Simulation Start") == 1 and console.count(">> Simulation End") == 1
            and not re.search(r"%Error|\bFATAL\b|assertion failed|Reached max sim time|readmem.*not found",
                              console, re.IGNORECASE),
            "simulation did not complete once without errors")
    uctl = inspect_image(input_dir, output_dir, "uctl")
    launches = [t for t, _, word in uctl if word == 0x0000001500005500]
    endings = [t for t, _, word in uctl if not word >> 63 and (word >> 37) & 0x1F == 0xF]
    require(len(launches) == len(endings) == 1, "expected one UCTL launch and one WS_SIMEND")
    f0 = launches[0] + 42
    simend = endings[0]
    require(simend == f0 + FINAL + 61, f"unexpected SIMEND at cycle {simend}")

    dsw = inspect_image(input_dir, output_dir, "dsw")
    writes = [(t, ((word >> 32) & 0x1F) - 0x10, word & 0xFFFFFFFF)
              for t, _, word in dsw if not word >> 63 and 0x10 <= (word >> 32) & 0x1F <= 0x1D]
    require([index for _, index, _ in writes] == list(range(14)) and writes[-1][0] < launches[0],
            "static DSW route must be configured once before launch")
    packed = sum(word << (32*index) for _, index, word in writes)
    for destination in range(74):
        require(((packed >> (6*destination)) & 63) == ROUTES.get(destination, -1) + 1,
                f"executed DSW route mismatch for DO{destination}")

    require(all(word == 0x8A00FFFFFFFFFFFF for _, _, word in uctl[simend+1:]),
            "UCTL did not quietly park after SIMEND")
    parks = []
    for core in range(4, 8):
        trace = inspect_image(input_dir, output_dir, f"upu{core}_cp")
        require(len(trace) > simend and
                all(trace[f0 + start][1] == 522 + 16*k for k, start in enumerate(PHASE_STARTS))
                and trace[f0 + FINAL][1] == 586,
                f"M{core} phase clock differs from planned schedule")
        parks.append(1 + max(t for t, _, word in trace if word != 0x8A00FFFFFFFFFFFF))
    require(16 <= simend - max(f0 + FINAL + 36, *parks) <= 32, "SIMEND drain after final commit and park")
    return f0, simend


def udm_address(bank: int, offset: int) -> int:
    return (1 << (10+bank)) | offset


def expected_ports(f0: int, banks: list[list[int]], ref: Reference) -> tuple[dict[int, list[Beat]], list[list[int]]]:
    ports: dict[int, list[Beat]] = {port: [] for port in range(38)}
    memory = [bank.copy() for bank in banks]
    columns: list[list[int]] = []

    def read(tick: int, bank: int, offset: int) -> None:
        ports[8].append((tick, udm_address(bank, offset)))
        ports[20].append((tick+2, memory[bank][offset]))

    def write(tick: int, port: int, bank: int, offset: int, data: int) -> None:
        address_di, data_di = WRITE_PORTS[port]
        ports[address_di].append((tick, udm_address(bank, offset)))
        ports[data_di].append((tick, data))
        memory[bank][offset] = data

    for k, start in enumerate(PHASE_STARTS):
        src, dst = (0 if k == 0 else 1+(k-1)%2), 1+k%2
        phase = f0 + start
        for row in range(k, 4):
            read(phase+20+row-k, src, OFFSET+5*row+k)
        if k == len(ref.stages):
            break
        pivot = ref.pivots[k]
        row_order = [k, *(row for row in ROWS if row != k)]
        source_row = list(ROWS)
        source_row[k], source_row[pivot] = pivot, k
        for slot, row in enumerate(row_order):
            read(phase+82+slot, src, OFFSET+5*source_row[row]+k)
        phase_columns = []
        for col in range(k, 5):
            first = phase+130+II_PLAN*(col-k)
            phase_columns.append(first)
            for slot, row in enumerate(row_order):
                read(first+slot, src, OFFSET+5*source_row[row]+col)
            for (delta, port), row in zip(((26, 1), (44, 2), (45, 2), (46, 3)), row_order):
                write(first+delta, port, dst, OFFSET+5*row+col, ref.stages[k][5*row+col])
        columns.append(phase_columns)

    final = f0 + FINAL
    if ref.status == 0:
        for row in ROWS:
            read(final+18+row, 2, OFFSET+5*row+4)
            write(final+25+row, 1, 3, OFFSET+row, ref.solution[row])
    write(final+35, 1, 3, OFFSET+4, ref.status & 0xFFFFFFFF)
    return ports, columns


def compare_beats(name: str, actual: list[Beat], expected: list[Beat]) -> None:
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(f"{name} beat {index}: got cyc {got[0]} 0x{got[1]:08x}, "
                             f"expected cyc {want[0]} 0x{want[1]:08x}")
    require(len(actual) == len(expected), f"{name}: got {len(actual)} beats, expected {len(expected)}")


def verify_ports(output_dir: Path, simend: int, expected: dict[int, list[Beat]]) -> dict[int, list[Beat]]:
    actual = {port: read_beats(output_dir / f"dsw_di{port}.log", simend) for port in expected}
    for port, beats in actual.items():
        compare_beats(f"DI{port}", beats, expected[port])
    for destination in (26, 27, 28, 30, 31, 33, 34):
        path = output_dir / f"dsw_do{destination}.log"
        if destination in (26, 27, 28) or path.is_file():
            compare_beats(f"DO{destination}", read_beats(path, simend), actual[ROUTES[destination]])
    for path in output_dir.glob("dsw_do*.log"):
        destination = int(path.stem.removeprefix("dsw_do"))
        if destination not in ROUTES:
            compare_beats(f"unrouted DO{destination}", read_beats(path, simend), [])

    commit_slots = set()
    for port, (address_di, data_di) in WRITE_PORTS.items():
        require([tick for tick, _ in actual[address_di]] == [tick for tick, _ in actual[data_di]],
                f"p{port}: MWA and MWD windows differ")
        for tick, address in actual[address_di]:
            bank = (address >> 10).bit_length() - 1
            slot = (tick+1, bank)
            require(slot not in commit_slots, f"p{port}: duplicate Bank {bank} service at {tick+1}")
            commit_slots.add(slot)
    for tick, address in actual[8]:
        bank = (address >> 10).bit_length() - 1
        require(all((tick+offset, bank) not in commit_slots for offset in range(3)),
                f"p0: same Bank {bank} read and write conflict at {tick}")
    return actual


def check(run_dir: Path, sim_log: Path) -> None:
    require(sim_log.is_relative_to(run_dir), "console log does not belong to selected run")
    input_dir, output_dir = run_dir / "run/in", run_dir / "run/out"
    banks = [read_hex(input_dir / f"udm_mb{bank}_init.hex", 32) for bank in ROWS]
    require(banks[0][:OFFSET] == [0]*OFFSET and banks[0][OFFSET+20:] == [0]*(DEPTH-OFFSET-20)
            and all(bank == [0]*DEPTH for bank in banks[1:]),
            "unused input words or destination bank not initialized to zero")
    ref = run_reference(banks[0])
    f0, simend = check_control(input_dir, output_dir, sim_log)
    expected, columns = expected_ports(f0, banks, ref)
    actual = verify_ports(output_dir, simend, expected)
    pairs = sum(len(actual[address]) for address, _ in WRITE_PORTS.values())
    expected_pairs = sum(4*(5-k) for k in range(len(ref.stages))) + (5 if ref.status == 0 else 1)
    require(pairs == expected_pairs, "write count does not match successful-stage and return contract")
    first = actual[8][0][0]
    final = actual[10][-1][0] + 1
    observed_reads = {tick for tick, _ in actual[8]}
    initiated = [[tick for tick in group if tick in observed_reads] for group in columns]
    gaps = [b-a for stage in initiated for a, b in zip(stage, stage[1:])]
    require(not gaps or max(gaps) <= 2*II_BOUND, "activity-column steady II exceeds the pipeline limit")
    solutions = 4 if ref.status == 0 else 0
    print(f"status={ref.status} pivots={','.join(map(str, ref.pivots))} stages={len(ref.stages)} "
          f"write_pairs={pairs} business_reads={len(actual[8])}")
    if solutions:
        print("x_hex: " + " ".join(f"{word:08x}" for word in ref.solution))
    print(f"origin={f0} first_mra={first} last_status_sram={final} "
          f"simend={simend}")
    print("=== PERFORMANCE (Medm / UPT0) ===")
    print("dtype          : fp32")
    print("alu count      : 7 (0 Heavy + 4 Medm; 7 active lanes)")
    print("input num      : 1")
    steady = max(gaps) if gaps else None
    print(f"net throughput : {f'{steady} cyc/result' if steady is not None else 'N/A'}")
    print(f"per-alu ii     : {f'{steady * 7:.4g} alu*cyc/result' if steady is not None else 'N/A'}")
    print(f"ii bound       : {II_BOUND} cyc/column")
    print(f"e2e delay      : {final-first} cyc")
    print(f"e2e throughput : {final-first} cyc/input")
    print("=== SUMMARY ===")
    print(f"bit_match     : {pairs}\nbit_mismatch  : 0\nextra_beats   : 0\nmissing_beats : 0\nRESULT        : PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--sim-log", type=Path)
    args = parser.parse_args()
    try:
        work = args.run_dir.resolve() if args.run_dir else repo_root()
        default_log = os.environ.get("PUT_CASE_LOG", "run/out/run_sim.log") if not args.run_dir else "run/out/run_sim.log"
        log = args.sim_log or Path(default_log)
        check(work, (work / log).resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"{CASE}: {exc}\nRESULT        : FAIL")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
