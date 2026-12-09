#!/usr/bin/env python3
"""Compare the device DBX stream with the independent clean C implementation."""

import argparse
import ctypes
import os
import re
from pathlib import Path
import subprocess
import tempfile


CASE = "cw35_bitplane_compression"
PAGE_WORDS = 40
FRAME_COUNT = 9
PLANES_PER_SCAN = 7
WS_DI0F = 0x0B
MB0_BASE = 0x400
SIMEND = 0x1EF00000000
PARK = 0x8A00FFFFFFFFFFFF
HEAVY_PARK = 0x81C00000
ROUTES = {26: 8, 8: 20, 10: 20, 12: 20, 14: 20, 9: 11, 11: 13, 13: 15}
SHAPES = ((4, 4), (32, 32), (1, 1), (7, 3), (3, 32), (0, 4), (33, 4), (4, 0), (4, 33))


def issues_read(word):
    if not word & (1 << 63):  # Native OPR
        return False
    # The full and regular scans use r5 as the step; the near collector uses r3.
    lanes = (((word >> 36) & 63, (word >> 18) & 7, word & 63),
             ((word >> 42) & 63, (word >> 27) & 7, (word >> 9) & 63))
    return any(op == 0 and dst == 0 and sources in (3 << 3, 5 << 3)
               for op, dst, sources in lanes)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual != expected:
        for index, (got, want) in enumerate(zip(actual, expected)):
            if got != want:
                raise ValueError(f"{label}[{index}]: got {got!r}, expected {want!r}")
        raise ValueError(f"{label}: {len(actual)} entries, expected {len(expected)}")


def hex_words(path):
    return [int(word, 16) for word in path.read_text(encoding="ascii").split()]


def trace(path, last_cycle):
    events = []
    cycle = -1
    with path.open(encoding="ascii") as handle:
        require(next(handle).strip() == "# cyc vld data rdy", f"{path.name}: unknown columns")
        for line in handle:
            tick, valid, data, ready = line.split()
            require(int(tick) == cycle + 1, f"{path.name}: missing sample after cycle {cycle}")
            cycle += 1
            if valid == "1":
                require(ready == "1", f"{path.name}: backpressure at cycle {cycle}")
                events.append((cycle, int(data, 16)))
            else:
                require(valid == "0", f"{path.name}: invalid valid bit at cycle {cycle}")
    require(cycle >= last_cycle, f"{path.name}: trace ends before SIMEND")
    return events


def native_trace(path):
    rows = []
    with path.open(encoding="ascii") as handle:
        next(handle)
        for line in handle:
            cycle, pc, instruction = line.split()
            require(int(cycle) == len(rows), f"{path.name}: incomplete Native trace")
            rows.append((int(pc), int(instruction, 16)))
    return rows


def reference(path, frames):
    with tempfile.TemporaryDirectory(prefix="cw35-c-") as temp:
        library = Path(temp) / "reference.so"
        subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", "-DCASE_NO_MAIN",
                        str(path), "-o", str(library)], check=True)
        function = ctypes.CDLL(str(library)).bpc_dbx_planes
        function.argtypes = (ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
                             ctypes.POINTER(ctypes.c_uint32))
        function.restype = None
        results = []
        for n, planes, payload in frames:
            x = (ctypes.c_int32 * 32)(*payload)
            sentinel = 0xA55A5AA5
            out = (ctypes.c_uint32 * 32)(*([sentinel] * 32))
            function(x, n, planes, out)
            count = planes if 1 <= n <= 32 and 1 <= planes <= 32 else 0
            exact("C reference guard", list(out[count:]), [sentinel] * (32 - count))
            results.append(list(reversed(out[:count])))
        return results


def check_medm_targets(name, image):
    extent = max((i + 1 for i, word in enumerate(image) if word), default=0)
    require(0 < extent <= 1024, f"{name}: invalid image extent {extent}")
    targets = set()
    for pc, word in enumerate(image[:extent]):
        if not (word >> 63):
            continue
        test = (word >> 61) & 1
        destination = (word >> 48) & 511
        if ((word >> 59) & 3) == 2:
            targets.add(pc + destination if test else destination)
        if test and ((word >> 57) & 3) == 2:
            targets.add(destination)
    # Absolute targets are bounded by the encoded 9-bit field. Relative
    # targets can reach the rest of the loaded 1024-word image.
    require(all(0 <= address < extent for address in targets),
            f"{name}: branch target outside valid image range")
    return extent


def check_all_irams(images, output):
    count = 0
    for upt in range(4):
        prefix = "" if upt == 0 else f"upt{upt}_"
        for unit in ("uctl", "dsw", "tpu", *(f"upu{c}_cp" for c in range(8)),
                     *(f"upu{c}_dp" for c in range(8))):
            name = prefix + unit
            image = hex_words(images / f"{name}_iram_init.hex")
            require(len(image) == 1024, f"{name}: expected 1024 IRAM words")
            count += 1
            if unit == "tpu" or unit.endswith("_dp"):
                require(not any(image), f"{name}: unused IRAM must be all zero")
                continue
            engine = unit.removesuffix("_cp")
            active = upt == 0 and engine in ("uctl", "dsw", "upu4", "upu5", "upu6", "upu7")
            if not active:
                parked = HEAVY_PARK if engine in ("upu0", "upu1", "upu2", "upu3") else PARK
                require(image[0] == parked and not any(image[1:]), f"{name}: unused engine not parked")
                continue
            used = check_medm_targets(name, image)
            if unit == "dsw":
                packed = sum((word & 0xFFFFFFFF) << (32 * i) for i, word in enumerate(image[:14]))
                want = sum((di + 1) << (6 * do) for do, di in ROUTES.items())
                require(packed == want and all((w >> 32) == 0x10 + i for i, w in enumerate(image[:14]))
                        and image[14] == PARK and used == 15,
                        "DSW: unexpected or non-static route configuration")
                dsw_log = output / "dsw_inst.log"
                if dsw_log.exists():
                    dsw_trace = native_trace(dsw_log)
                    require(all(0 <= pc < used and w == image[pc] for pc, w in dsw_trace)
                            and all(pc == 14 for pc, _ in dsw_trace[14:]),
                            "DSW: executed trace deviates from static route")
    require(count == 76, f"expected 76 IRAM images, checked {count}")


def check_native(images, output, last_cycle, core):
    native_image = hex_words(images / f"upu{core}_cp_iram_init.hex")
    require(len(native_image) == 1024, f"M{core}: expected a 1024-word padded image")
    extent = check_medm_targets(f"M{core}", native_image)
    instructions = native_trace(output / f"upu{core}_inst.log")
    require(len(instructions) > last_cycle, f"M{core}: trace ends before SIMEND")
    require(all(0 <= pc < extent and word == native_image[pc] for pc, word in instructions if word),
            f"M{core}: executed instruction does not match the image")
    require(all(word == PARK for _, word in instructions[last_cycle - 32:last_cycle + 1]),
            f"M{core}: did not park before SIMEND")
    return extent, instructions


def frames_from_image(mb, expected_shapes):
    require(len(mb) == 1024, "MB0: expected 1024 input words")
    frames = []
    for frame in range(FRAME_COUNT):
        offset = frame * PAGE_WORDS
        n, planes = (ctypes.c_int32(value).value for value in mb[offset:offset + 2])
        payload = mb[offset + 2:offset + 34]
        frames.append((n, planes, payload))
    exact("fixture dimensions", tuple((n, planes) for n, planes, _ in frames), expected_shapes)
    return frames


def completed_run(base):
    source = Path(__file__).with_name(f"{CASE}.c")
    images = base / "run" / "in"
    output = base / "run" / "out"
    ctl = native_trace(output / "uctl_inst.log")
    stop = [cycle for cycle, (_, instruction) in enumerate(ctl) if instruction == SIMEND]
    require(len(stop) == 1, f"expected one UCTL SIMEND, got {len(stop)}")
    console = Path(os.environ.get("PUT_CASE_LOG", output / "run_sim.log"))
    run = console.read_text(encoding="utf-8")
    require(re.search(rf"^\s*-case\s*:\s*{CASE}\s*$", run, re.M) and
            re.search(r"^(?:\+ )?.*upc_(?:noVCD|rls_nw|rls)\.vrl\s*$", run, re.M) and
            ">> Simulation End" in run, "expected completed cw35 run with upc_noVCD.vrl")
    return source, images, output, stop[0]


def gap_range(gaps):
    if not gaps:
        return "NA"
    low, high = min(gaps), max(gaps)
    return str(low) if low == high else f"{low}..{high}"


def measure(base, expected_shapes, no_perf):
    source, images, output, last_cycle = completed_run(base)
    check_all_irams(images, output)
    mb = hex_words(images / "udm_mb0_init.hex")
    frames = frames_from_image(mb, expected_shapes)
    expected = reference(source, frames)
    mra = trace(output / "dsw_di8.log", last_cycle)
    exact("MRA source to destination", trace(output / "dsw_do26.log", last_cycle), mra)
    for port in (10, 12, 14):
        exact(f"unused worker TX0 DI{port}", trace(output / f"dsw_di{port}.log", last_cycle), [])
    for port in (27, 28):
        exact(f"unused DO{port}", trace(output / f"dsw_do{port}.log", last_cycle), [])
    mrd = trace(output / "dsw_di20.log", last_cycle)
    tx = trace(output / "dsw_di9.log", last_cycle)
    extents = []
    for core in range(4, 8):
        extent, instructions = check_native(images, output, last_cycle, core)
        extents.append(extent)
        if core == 4:
            read_cycles = []
            last_opr_issued_read = False
            for cycle, (_, word) in enumerate(instructions):
                if word >> 63:
                    last_opr_issued_read = issues_read(word)
                    issued_read = last_opr_issued_read
                else:
                    # In the full-frame read burst, FIFO stores inherit the address UADD.
                    read_source = (word >> 37) & 31
                    issued_read = read_source == WS_DI0F and last_opr_issued_read
                if issued_read:
                    read_cycles.append(cycle + 2)
            exact("Native read issue to MRA", [cycle for cycle, _ in mra], read_cycles)

    payload_count = 0
    read_index = 0
    tx_index = 0
    performance = None
    full_starts = []
    for frame, ((n, planes, _), expected_words) in enumerate(zip(frames, expected)):
        offset = frame * PAGE_WORDS
        single_scan = (29 <= n <= 32 and 29 <= planes <= 32) or (n, planes) == (3, 32)
        full = n == 32 and planes == 32
        groups = 1 if single_scan else (len(expected_words) + PLANES_PER_SCAN - 1) // PLANES_PER_SCAN
        offsets = [offset, offset + 1] + list(range(offset + 2, offset + n + 2)) * groups
        requests = mra[read_index:read_index + len(offsets)]
        returned = mrd[read_index:read_index + len(offsets)]
        exact(f"frame {frame} read addresses", [word for _, word in requests],
              [MB0_BASE + address for address in offsets])
        exact(f"frame {frame} UDM returns", returned,
              [(cycle + 2, mb[address]) for (cycle, _), address in zip(requests, offsets)])
        start = requests[0][0]
        read_index += len(offsets)
        end = mra[read_index][0] if read_index < len(mra) else last_cycle
        frame_tx = []
        while tx_index < len(tx) and tx[tx_index][0] < end:
            frame_tx.append(tx[tx_index])
            tx_index += 1
        exact(f"frame {frame} DBX high-to-low", [word for _, word in frame_tx], expected_words)
        for plane, (cycle, _) in enumerate(frame_tx):
            group = 0 if single_scan else plane // PLANES_PER_SCAN
            final_read = returned[1 + (group + 1) * n][0]
            require(final_read < cycle, f"frame {frame} plane {planes - plane - 1}: output before last input")

        if frame_tx:
            payload_count += n * groups
            e2e = frame_tx[-1][0] - start
            plane_gaps = [b[0] - a[0] for a, b in zip(frame_tx, frame_tx[1:])]
            read_gaps = [requests[i + 1][0] - requests[i][0]
                         for group in range(groups)
                         for i in range(2 + group * n, 1 + (group + 1) * n)]
            period = sum(plane_gaps) / len(plane_gaps) if plane_gaps else None
            if performance is None or full:
                performance = (n, planes, e2e, period)
            full_starts.append(start if full else None)
            if not no_perf:
                print(f"frame={frame} n={n} planes={planes} first_MRA={start} "
                      f"last_TX={frame_tx[-1][0]} e2e={e2e} payload_reads={n * groups} "
                      f"payload_gap={gap_range(read_gaps)} plane_gap={gap_range(plane_gaps)}")
        else:
            full_starts.append(None)
            print(f"frame={frame} n={n} planes={planes} payload_reads=0 TX=0")
    exact("number of consumed MRA/MRD beats", (len(mra), len(mrd)), (read_index, read_index))
    exact("number of consumed TX beats", tx_index, len(tx))

    if not no_perf and performance:
        n, planes, e2e, plane_period = performance
        print(f"=== PERFORMANCE (UPT0, {n} words × {planes} planes) ===")
        print("dtype           : int32")
        print("core            : Medm/UPT0")
        print("alu count       : 8 (4 Medm)")
        print(f"input num       : {planes} requested planes")
        if plane_period is not None:
            print("throughput scope: within-frame TX interval")
            print(f"net throughput  : {plane_period:.3f} cyc/plane")
            print(f"per-alu ii      : {plane_period * 8:.3f} alu*cyc/plane")
        print(f"e2e delay       : {e2e} cyc (first descriptor MRA to last TX)")
        print(f"e2e throughput  : {e2e / planes:.3f} cyc/plane")
        print(f"per-alu e2e     : {8 * e2e / planes:.3f} alu*cyc/plane")
        full_intervals = [end - start for start, end in zip(full_starts, full_starts[1:])
                          if start is not None and end is not None]
        if full_intervals:
            mean_frame_interval = sum(full_intervals) / len(full_intervals)
            print(f"full frame II   : {gap_range(full_intervals)} cyc/frame")
            print(f"full stream II  : {mean_frame_interval / planes:.3f} cyc/plane")
            print(f"per-alu stream  : {8 * mean_frame_interval / planes:.3f} alu*cyc/plane")
        print(f"peak IRAM       : {max(extents)}/1024 words")
    print("=== SUMMARY ===")
    print(f"read_match      : {read_index} ({payload_count} payload)")
    print(f"bit_match       : {tx_index}")
    print("bit_mismatch    : 0")
    print("RESULT          : PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--no-perf", action="store_true")
    parser.add_argument("--shapes", metavar="N:P,...",
                        help="comma-separated runtime descriptors for an alternate nine-page input image")
    args = parser.parse_args()
    source = Path(__file__).with_name(f"{CASE}.c")
    base = args.root.resolve() if args.root else next(p for p in source.resolve().parents if (p / "run_all.py").is_file())
    try:
        expected_shapes = SHAPES if args.shapes is None else tuple(
            tuple(map(int, shape.split(":"))) for shape in args.shapes.split(",")
        )
        measure(base, expected_shapes, args.no_perf)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"check failed: {error}")
        print("RESULT          : FAIL")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
