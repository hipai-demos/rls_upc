#!/usr/bin/env python3
"""Validate the H0-M5-H1 ordered FP32 BatchNorm against the C reference."""

import argparse
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


CASE = 'cw24_BatchNorm'
PARK = 0x8A00FFFFFFFFFFFF
SIMEND = 0x1EF00000000
F32 = ctypes.c_float
U32 = ctypes.c_uint32
F32_PTR = ctypes.POINTER(F32)
GUARD = 0x5AA55AA5
PAGE_WORDS = 128
MAX_LENGTH = 64
DESC_WORDS = 8
BASE_DESC = 0x400
BASE_INPUT = 0x800
BASE_OUTPUT = 0x1000
BANK_WORDS = 1024


@dataclass
class Frame:
    n: int
    params: tuple[float, ...]
    offset: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(label, actual, expected):
    if actual == expected:
        return
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            raise ValueError(
                f'{label} at {index}: {got!r} != {want!r} (length {len(actual)}/{len(expected)})'
            )
    raise ValueError(f'{label}: length {len(actual)}/{len(expected)}')


def words(path):
    return [int(word, 16) for word in path.read_text(encoding='ascii').split()]


def handshakes(path, through):
    events = []
    header = None
    last = -1
    with path.open(encoding='ascii') as stream:
        for line in stream:
            if not line.strip():
                continue
            if line.startswith('#'):
                columns = line.lstrip('# ').lower().split()
                if columns in (['cyc', 'vld', 'data', 'rdy'], ['cyc', 'data', 'vld', 'rdy']):
                    header = columns
                continue
            fields = line.split()
            require(header and len(fields) == 4, f'{path.name}: malformed row')
            row = dict(zip(header, fields))
            cycle = int(row['cyc'])
            require(
                cycle == last + 1 and row['vld'] in ('0', '1') and row['rdy'] in ('0', '1'),
                f'{path.name}: invalid or missing row at C{cycle}',
            )
            last = cycle
            if row['vld'] == '1':
                require(row['rdy'] == '1', f'{path.name}: blocked at C{cycle}')
                events.append((cycle, int(row['data'], 16)))
    require(last >= through, f'{path.name}: trace ends before SIMEND')
    return events


def native_trace(path, image, used):
    trace = []
    with path.open(encoding='ascii') as stream:
        for line in stream:
            if not line.strip() or line.startswith('#'):
                continue
            cycle, address, word = line.split()
            pc, instruction = int(address), int(word, 16)
            require(
                int(cycle) == len(trace) and 0 <= pc < used and instruction == image[pc],
                f'{path.name}: incomplete trace or image mismatch at C{cycle}',
            )
            trace.append((pc, instruction))
    require(trace, f'{path.name}: empty trace')
    return trace


def inspect_image(image):
    require(len(image) == 1024, 'wrong number of words in image')
    used = max((index + 1 for index, word in enumerate(image) if word), default=0)
    require(used, 'empty active image')
    targets = set()
    for pc, word in enumerate(image[:used]):
        if not word >> 63:
            continue
        cond, false, true = (word >> 61) & 1, (word >> 59) & 3, (word >> 57) & 3
        value = (word >> 48) & 511
        if false == 2:
            targets.add(pc + value if cond else value)
        if cond and true == 2:
            targets.add(value)
    require(all(target < used for target in targets), 'jump outside effective image')
    return used, sorted(targets)


def run_binding(log, case):
    source = log.read_text(encoding='utf-8')
    require(
        re.search(r'^-case\s*:\s*' + case + r'\s*$', source, re.M)
        and re.search(r'^(?:\+ )?(?:.*/)?upc_(?:noVCD|rls_nw|rls)\.vrl\s*$', source, re.M),
        'case or upc_noVCD.vrl run identity mismatch',
    )
    body = source.split('======== [4/5] run_sim ========', 1)[-1].split('======== [5/5]', 1)[0]
    require(
        '>> Simulation Start' in body
        and '>> Simulation End' in body
        and not re.search(
            r'%Er' r'ror|%Warning|FATAL|Assertion failed|Reached max sim time|not found',
            body,
            re.I,
        ),
        'incomplete simulation or model diagnostic',
    )


def shared_reference(source, tmp, *inputs, extra=()):
    library = Path(tmp) / 'reference.so'
    subprocess.run(
        [
            '/usr/bin/gcc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Werror',
            '-DCASE_NO_MAIN',
            '-shared',
            '-fPIC',
            *(str(source / name) for name in inputs),
            *extra,
            '-o',
            str(library),
        ],
        check=True,
    )
    return ctypes.CDLL(str(library))


def float_word(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def read_inputs(images, frame_count):
    desc = words(images / 'udm_mb0_init.hex')
    data = words(images / 'udm_mb1_init.hex')
    require(len(desc) == len(data) == BANK_WORDS, 'wrong UDM image size')
    exact('MB2 zero init', words(images / 'udm_mb2_init.hex'), [0] * BANK_WORDS)
    frames = []
    for g in range(frame_count):
        start = g * DESC_WORDS
        n = ctypes.c_int32(desc[start]).value
        require(n <= MAX_LENGTH, f'frame {g} length {n} exceeds device limit {MAX_LENGTH}')
        params = tuple(map(float_word, desc[start + 1:start + 6]))
        frames.append(Frame(n, params, g * PAGE_WORDS + 1))
    return desc, data, frames


def reference(source, frames, data):
    with tempfile.TemporaryDirectory(prefix='cw24-mixed-c-') as directory:
        lib = shared_reference(
            source,
            directory,
            f'{CASE}.c',
            f'{CASE}_cmodel.c',
            extra=('-ffp-contract=off', '-fno-fast-math', '-lm'),
        )
        standard, model = lib.BatchNorm, lib.BatchNormModel
        for fn in (standard, model):
            fn.argtypes = (F32_PTR, F32_PTR, ctypes.c_int, F32, F32, F32, F32, F32)
            fn.restype = None
        parameters, vector = lib.BatchNormParameters, lib.BatchNormVectorStages
        parameters.argtypes = (F32, F32, F32_PTR)
        parameters.restype = None
        vector.argtypes = (F32, F32, F32, F32, F32, F32_PTR)
        vector.restype = None
        raw = (U32 * BANK_WORDS)(*data)
        results = []
        for g, frame in enumerate(frames):
            n = max(0, frame.n)
            mean, var, eps, gamma, beta = frame.params
            x = ctypes.cast(ctypes.byref(raw, 4 * frame.offset), F32_PTR)
            out = (U32 * (n + 2))(*([GUARD] * (n + 2)))
            stages = (U32 * (n + 2))(*([GUARD] * (n + 2)))
            for fn, buffer in ((standard, out), (model, stages)):
                y = ctypes.cast(ctypes.byref(buffer, 4), F32_PTR)
                fn(x, y, frame.n, mean, var, gamma, beta, eps)
            exact(f'g{g} standard C/cmodel', list(out), list(stages))
            exact(f'g{g} host guards', [out[0], out[-1]], [GUARD, GUARD])
            scalar = (U32 * 3)()
            item = (U32 * 4)()
            values = []
            if n:
                parameters(var, eps, ctypes.cast(scalar, F32_PTR))
                inv = float_word(scalar[2])
                for i in range(n):
                    vector(x[i], mean, gamma, inv, beta, ctypes.cast(item, F32_PTR))
                    values.append(tuple(item))
            exact(f'g{g} staged results', [row[3] for row in values], list(out[1:-1]))
            results.append((tuple(scalar), values))
    return results


def check_words(label, events, expected):
    require(len(events) == len(expected), f'{label}: {len(events)} beats != {len(expected)}')
    for i, ((cycle, actual), want) in enumerate(zip(events, expected)):
        require(actual == want, f'{label}[{i}] C{cycle}: {actual:08x} != {want:08x}')


def stream_gap(events):
    return max((right[0] - left[0] for left, right in zip(events, events[1:])), default=0)


def verify_udm_routes(images, out, end):
    image = words(images / 'dsw_iram_init.hex')
    used, _ = inspect_image(image)
    trace = native_trace(out / 'dsw_inst.log', image, used)
    require(len(trace) > end and used == 15, 'expected complete static DSW trace')
    exact('DSW initial config order', [pc for pc, _ in trace[:14]], list(range(14)))
    require(
        all(word >> 32 == 16 + i for i, word in enumerate(image[:14]))
        and all((pc, word) == (14, PARK) for pc, word in trace[14:]),
        'DSW changed after static configuration',
    )
    encoded = sum((word & 0xFFFFFFFF) << (32 * i) for i, word in enumerate(image[:14]))
    udm_routes = {
        do: route - 1
        for do in range(24, 72)
        if (route := (encoded >> (6 * do)) & 63)
    }
    require(udm_routes == {26: 0, 27: 2, 28: 3}, f'unexpected UDM routes: {udm_routes}')


def terminal_park(images, out, core, end):
    stem = f'upu{core}'
    image = words(images / f'{stem}_cp_iram_init.hex')
    log = out / f'{stem}_inst.log'
    if core >= 4:
        used, _ = inspect_image(image)
        trace = native_trace(log, image, used)
        require(trace[-1][1] == PARK, f'{stem} did not park')
    else:
        dp_image = words(images / f'{stem}_dp_iram_init.hex')
        trace = []
        for line in log.read_text(encoding='ascii').splitlines():
            if not line or line.startswith('#'):
                continue
            cycle, cp, word, dp, dp_word = line.split()
            pc, dp_pc = int(cp), int(dp)
            require(
                int(cycle) == len(trace)
                and image[pc] == int(word, 16)
                and dp_image[dp_pc] == int(dp_word, 16),
                f'{stem} trace disagrees with IRAM at C{cycle}',
            )
            trace.append((pc, int(word, 16), dp_pc))
        require(trace and trace[-1][1] >> 8 == 0x818000, f'{stem} did not park')
    require(
        len(trace) > end and trace[end:] == [trace[-1]] * (len(trace) - end),
        f'{stem} was still active at SIMEND',
    )
    return next((cycle + 1 for cycle in range(end - 1, -1, -1) if trace[cycle] != trace[-1]), 0)


def resolve_locations(args):
    current = Path(__file__).resolve().parent
    if args.root is not None:
        root = args.root.resolve()
        source = args.source.resolve() if args.source else (
            root if (root / f'{CASE}.c').is_file() else current
        )
        log = root / 'run/out/run_sim.log'
    else:
        root = next(p for p in current.parents if (p / 'run_all.py').is_file())
        source = args.source.resolve() if args.source else current
        log = Path(os.environ.get('PUT_CASE_LOG', root / 'run/out/run_sim.log'))
    return root, source, log


def verify(args):
    root, source, log = resolve_locations(args)
    images, out = root / 'run/in', root / 'run/out'
    desc, data, frames = read_inputs(images, args.frames)
    refs = reference(source, frames, data)
    run_binding(log, CASE)

    image = words(images / 'uctl_iram_init.hex')
    used, _ = inspect_image(image)
    ctl = native_trace(out / 'uctl_inst.log', image, used)
    ends = [i for i, (_, word) in enumerate(ctl) if word == SIMEND]
    require(len(ends) == 1 and len(ctl) > ends[0] + 1, 'expected one SIMEND then UCTL park')
    end = ends[0]
    require(all(word == PARK for _, word in ctl[end + 1:]), 'UCTL changed after SIMEND')
    verify_udm_routes(images, out, end)
    parked = [terminal_park(images, out, core, end) for core in (0, 1, 5)]
    monitored = {0, 1, 2, 3, 10, 20}
    if args.p_audit:
        monitored.add(args.p_di)
    if args.scalar_audit:
        monitored.add(args.scalar_di)
    ports = {di: handshakes(out / f'dsw_di{di}.log', end) for di in monitored}
    for do, di in ((26, 0), (27, 2), (28, 3)):
        exact(f'DSW DO{do}/DI{di}', handshakes(out / f'dsw_do{do}.log', end), ports[di])

    consumed = dict.fromkeys(monitored, 0)

    def take(di, label, expected):
        start = consumed[di]
        consumed[di] += len(expected)
        beats = ports[di][start:consumed[di]]
        check_words(label, beats, expected)
        return beats

    write_count = 0
    max_gap = 0
    frame_starts = []
    for g, (frame, (scalar, values)) in enumerate(zip(frames, refs)):
        n = max(0, frame.n)
        desc_len = 1 if not n and args.empty_length_only else 6
        desc_base = g * DESC_WORDS
        read_addresses = (
            [BASE_DESC + desc_base + i for i in range(desc_len)]
            + [BASE_INPUT + frame.offset + i for i in range(n)]
        )
        read_values = desc[desc_base:desc_base + desc_len] + data[frame.offset:frame.offset + n]
        reads = take(0, f'g{g} MRA', read_addresses)
        ret = take(20, f'g{g} MRD', read_values)
        exact(f'g{g} MRD cycles', [t for t, _ in ret], [t + 2 for t, _ in reads])
        start = reads[0][0]
        frame_starts.append(start)
        if not n:
            print(f'g{g} n={frame.n} desc=C{start} no x reads or writes')
            continue

        if args.scalar_audit:
            take(args.scalar_di, f'g{g} scalar', [scalar[i] for i in args.scalar_audit])
        d = take(1, f'g{g} d', [row[0] for row in values])
        p = take(args.p_di, f'g{g} p', [row[1] for row in values]) if args.p_audit else []
        q = take(10, f'g{g} q', [row[2] for row in values])
        mwa = take(2, f'g{g} MWA', [BASE_OUTPUT + frame.offset + i for i in range(n)])
        mwd = take(3, f'g{g} y', [row[3] for row in values])
        exact(f'g{g} paired writes', [t for t, _ in mwa], [t for t, _ in mwd])

        for label, left, right in (
            ('d before q', d, q),
            ('q before y', q, mwd),
            ('d before p', d, p),
            ('p before q', p, q),
        ):
            require(all(a[0] < b[0] for a, b in zip(left, right)), f'g{g}: {label} timing')
        x = reads[desc_len:]
        gap = max(map(stream_gap, (x, d, p, q, mwd)))
        max_gap = max(max_gap, gap)
        commit = mwa[-1][0] + 1
        p_range = f'C{p[0][0]}..{p[-1][0]}' if p else 'not traced'
        print(
            f'g{g} n={n} desc=C{start} x=C{x[0][0]}..{x[-1][0]} '
            f'd=C{d[0][0]}..{d[-1][0]} p={p_range} q=C{q[0][0]}..{q[-1][0]} '
            f'first_pair=C{mwa[0][0]} last_commit=C{commit} '
            f'desc_e2e={commit - start} body_e2e={commit - x[0][0]} max_ii={gap or "—"}'
        )
        write_count += n

    for di, beats in ports.items():
        require(len(beats) == consumed[di], f'extra beat(s) on DI{di}')
    if args.ii_one:
        require(max_gap <= 1, f'non-contiguous steady stream, max II={max_gap}')
    last_pair = ports[2][-1][0] if write_count else None
    if last_pair is not None:
        require(end > last_pair + 1, 'SIMEND before last commit')
    count_audited = write_count if args.p_audit else 0
    intervals = [b - a for a, b in zip(frame_starts, frame_starts[1:])]
    batch = None if last_pair is None else last_pair + 1 - frame_starts[0]
    drained = max(*parked, 0 if last_pair is None else last_pair + 1)
    quiet = end - drained
    print(f'H0/H1/M5 park={parked} quiet_to_SIMEND={quiet} cycles')
    print('MB2 commits inferred from ready, paired p1 writes and exclusive static UDM routes')
    if args.check_quiet:
        require(16 <= quiet <= 32, f'terminal quiet window: {quiet} cycles, expected 16–32')
    print(
        f'd={write_count}/{write_count} p_audit={count_audited}/{write_count} '
        f'q={write_count}/{write_count} y={write_count}/{write_count} bit-exact to ordered C'
    )
    print(
        f'frames={len(frames)} start_intervals={intervals} batch_e2e={batch} SIMEND=C{end} '
        f'max_ii={max_gap or "—"}'
    )
    if write_count and max_gap == 1:
        print('alu_II=4 ALU·cycles/result (2 Heavy + 1 Medm)')
    print('=== PERFORMANCE (UPT0) ===')
    print('dtype          : fp32')
    print('core           : Mixed/UPT0')
    print('alu count      : 4 (2 Heavy + 1 Medm)')
    print(f'input num      : {write_count}')
    if max_gap:
        print(f'net throughput : {max_gap} cyc/result')
        print(f'per-alu ii     : {4 * max_gap} alu*cyc/result')
    if batch is not None:
        print(f'e2e delay      : {batch} cycles')
        if write_count:
            print(f'e2e throughput : {batch / write_count:.6g} cyc/input')
    print('=== SUMMARY ===')
    print(f'bit_match      : {write_count}')
    print('bit_mismatch   : 0')
    print('RESULT          : PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', default=None, type=Path,
                        help='workspace or archive containing run/in and run/out')
    parser.add_argument('--source', type=Path, default=None,
                        help='directory containing cw24_BatchNorm.c and cw24_BatchNorm_cmodel.c')
    parser.add_argument('--frames', default=6, type=int)
    parser.add_argument('--empty-length-only', action='store_true',
                        help='empty frames fetch only n')
    parser.add_argument('--p-audit', action=argparse.BooleanOptionalAction, default=True,
                        help='audit one p per valid sample')
    parser.add_argument('--p-di', default=11, type=int, help='p stream port (default DI11)')
    parser.add_argument('--scalar-audit', choices=('none', 's', 'inv', 'both'), default='both',
                        help='scalar prefix before each valid frame vector stream')
    parser.add_argument('--scalar-di', type=int,
                        help='scalar stream port (defaults to --p-di)')
    parser.add_argument('--check-quiet', action=argparse.BooleanOptionalAction, default=True,
                        help='require 16–32 cycles after drain and park')
    parser.add_argument('--ii-one', action=argparse.BooleanOptionalAction, default=True,
                        help='require contiguous x, d, p, q and y')
    args = parser.parse_args()
    args.scalar_di = args.p_di if args.scalar_di is None else args.scalar_di
    if args.p_audit and args.p_di in (0, 1, 2, 3, 10, 20):
        parser.error('--p-di conflicts with a fixed stream port')
    if args.scalar_audit != 'none' and args.scalar_di in (0, 1, 2, 3, 20):
        parser.error('--scalar-di conflicts with a fixed stream port')
    args.scalar_audit = {'none': (), 's': (0,), 'inv': (2,), 'both': (0, 2)}[args.scalar_audit]
    if not 1 <= args.frames <= BANK_WORDS // PAGE_WORDS:
        parser.error('--frames outside the bank capacity')
    try:
        verify(args)
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
        print(f'ERROR: {error}')
        print('RESULT          : FAIL')
        sys.exit(1)


if __name__ == '__main__':
    main()
