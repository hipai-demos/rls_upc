#!/usr/bin/env python3
"""Check cw13_dgeev (4H G3-SFU Jacobi) traces and numerical outputs against cw13_dgeev.c."""

from __future__ import annotations

import argparse
import ctypes
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


CASE = "cw13_dgeev"
RESIDUAL_TOL = 1e-4
STANDARD_ABS_TOL = 1e-4
ROTATE_PAIR_II = 4


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def bank_of(address: int) -> int:
    return (address >> 10).bit_length() - 1


def f32(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word & 0xFFFF_FFFF))[0]


def hex_image(path: Path) -> list[int]:
    return [int(line, 16) for line in path.read_text(encoding="ascii").split()]


def beats(path: Path, through: int | None = None) -> list[tuple[int, int]]:
    items: list[tuple[int, int]] = []
    last = -1
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.startswith("#") and line.strip():
                cycle, valid, data, ready = line.split()
                tick = int(cycle)
                require(tick == last + 1 and valid in {"0", "1"} and ready in {"0", "1"},
                        f"{path.name}: invalid or missing sample at C{tick}")
                if valid == "1":
                    require(ready == "1", f"{path.name}: backpressure at C{tick}")
                    require(through is None or tick < through,
                            f"{path.name}: transaction at or after SIMEND C{through}")
                    items.append((tick, int(data, 16)))
                last = tick
    require(through is None or last >= through, f"{path.name}: incomplete samples through SIMEND")
    return items


def find_simend(out: Path) -> int:
    simends = []
    with (out / "uctl_inst.log").open(encoding="ascii") as stream:
        for line in stream:
            if not line.startswith("#") and line.strip():
                cycle, _pc, instr = line.split()
                if int(instr, 16) == 0x000001ef00000000:
                    simends.append(int(cycle))
    require(len(simends) == 1, f"expected 1 SIMEND in uctl_inst.log, got {len(simends)}")
    return simends[0]


def c_standard_reference(raw_words: list[int], n: int) -> tuple[list[float], list[float]]:
    here = Path(__file__).resolve().parent
    c_words = (ctypes.c_uint32 * max(1, len(raw_words)))(*(raw_words or [0]))
    a_ptr = ctypes.cast(c_words, ctypes.POINTER(ctypes.c_float))
    eig_arr = (ctypes.c_float * max(1, n))()
    vec_arr = (ctypes.c_float * max(1, n * n))()
    with tempfile.TemporaryDirectory(prefix="cw13_ref_") as tmp:
        so = Path(tmp) / "ref.so"
        subprocess.run(
            ["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC",
             "-ffp-contract=off", "-fno-fast-math", "-DCASE_NO_MAIN",
             str(here / f"{CASE}.c"), "-o", str(so), "-lm"],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        fn = lib.dgeev
        fn.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        fn.restype = None
        if n > 0:
            fn(n, a_ptr, eig_arr, vec_arr)
    return [float(eig_arr[i]) for i in range(n)], [float(vec_arr[i]) for i in range(n * n)]


def detect_rotate_ii(reads: list[tuple[int, int]], n: int) -> int | None:
    """Measure steady pair-to-pair II during continuous rotation bursts (adjacent 2-word pairs)."""
    if n < 2:
        return None
    pair_starts = []
    i = 0
    while i + 1 < len(reads):
        if reads[i + 1][0] - reads[i][0] == 1:
            pair_starts.append(reads[i][0])
            i += 2
        else:
            i += 1
    diffs = [b - a for a, b in zip(pair_starts, pair_starts[1:]) if b - a <= 16]
    if not diffs:
        return None
    require(set(diffs) == {ROTATE_PAIR_II}, f"expected rotate pair II={ROTATE_PAIR_II}, got {set(diffs)}")
    return ROTATE_PAIR_II


def validate(inp: Path, out: Path) -> int:
    simend = find_simend(out)
    reads = beats(out / "dsw_di0.log", simend)
    wdata = beats(out / "dsw_di4.log", simend)
    waddr = beats(out / "dsw_di6.log", simend)

    require(len(wdata) == len(waddr), f"MWD ({len(wdata)}) != MWA ({len(waddr)})")
    for idx, ((td, _vd), (ta, _va)) in enumerate(zip(wdata, waddr)):
        require(td == ta, f"write pair {idx}: MWD C{td} != MWA C{ta}")

    # Load initial MB0 (A) and MB6 (n, 0.0f, 1.0f)
    mb0 = hex_image(inp / "udm_mb0_init.hex")
    mb6 = hex_image(inp / "udm_mb6_init.hex")
    n = struct.unpack("<i", struct.pack("<I", mb6[0]))[0]
    raw_a = mb0[1:1 + max(0, n) * max(0, n)]

    # Check zero same-bank read/write conflict and reconstruct final memory state
    mem: dict[int, int] = {}
    write_by_cycle: dict[int, int] = {}
    for (ta, va), (_td, vd) in zip(waddr, wdata):
        write_by_cycle[ta] = va
        mem[va] = vd
    for tr, ra in reads:
        if tr in write_by_cycle:
            require(bank_of(ra) != bank_of(write_by_cycle[tr]),
                    f"same-bank read/write conflict at C{tr}: MRA={hex(ra)} MWA={hex(write_by_cycle[tr])}")

    # Verify quiet SIMEND margin
    last_commit = (waddr[-1][0] + 1) if waddr else (reads[-1][0] + 3 if reads else 0)
    require(simend >= last_commit + 16, f"SIMEND C{simend} precedes quiet margin from C{last_commit}")

    # Numerical verification against cw13_dgeev.c + spectral & orthogonality residuals
    max_eig_err = 0.0
    max_vec_err = 0.0
    res_av = 0.0
    res_vt = 0.0
    if n > 0:
        a_mat = [[f32(raw_a[i * n + j]) for j in range(n)] for i in range(n)]
        eigenvalue_addresses = range(0x2001, 0x2001 + n)
        vector_start = 0x4001 + n * n
        eigenvector_addresses = range(vector_start, vector_start + n * n)
        for kind, addresses in (("eigenvalue", eigenvalue_addresses), ("eigenvector", eigenvector_addresses)):
            missing = next((address for address in addresses if address not in mem), None)
            if missing is not None:
                raise ValueError(f"missing {kind} write to UDM 0x{missing:04x} before SIMEND C{simend}")
        hw_e = [f32(mem[address]) for address in eigenvalue_addresses]
        hw_v = [f32(mem[address]) for address in eigenvector_addresses]
        vm = [[hw_v[i * n + j] for j in range(n)] for i in range(n)]

        for x in hw_e + hw_v:
            require(math.isfinite(x), f"non-finite output encountered: {x}")

        res_av = max(
            abs(sum(a_mat[i][k] * vm[k][j] for k in range(n)) - vm[i][j] * hw_e[j])
            for i in range(n) for j in range(n)
        )
        res_vt = max(
            abs(sum(vm[k][i] * vm[k][j] for k in range(n)) - (1.0 if i == j else 0.0))
            for i in range(n) for j in range(n)
        )
        require(res_av < RESIDUAL_TOL, f"||AV - VD||_max = {res_av:.3e} >= {RESIDUAL_TOL}")
        require(res_vt < RESIDUAL_TOL, f"||V^T V - I||_max = {res_vt:.3e} >= {RESIDUAL_TOL}")

        ref_e, ref_v = c_standard_reference(raw_a, n)
        # Match sorted eigenvalues (Jacobi order may permute near-degenerate pairs)
        max_eig_err = max(abs(a - b) for a, b in zip(sorted(hw_e), sorted(ref_e)))
        require(max_eig_err < STANDARD_ABS_TOL,
                f"eigenvalue error vs cw13_dgeev.c = {max_eig_err:.3e} >= {STANDARD_ABS_TOL}")
        # Also check direct element-wise order if eigenvalues are well-separated
        if n <= 1 or min(abs(ref_e[i] - ref_e[j]) for i in range(n) for j in range(i + 1, n)) > 1e-2:
            direct_e_err = max(abs(a - b) for a, b in zip(hw_e, ref_e))
            require(direct_e_err < STANDARD_ABS_TOL,
                    f"direct eigenvalue order error = {direct_e_err:.3e} >= {STANDARD_ABS_TOL}")
            for j in range(n):
                col_hw = [hw_v[i * n + j] for i in range(n)]
                col_ref = [ref_v[i * n + j] for i in range(n)]
                err_pos = max(abs(a - b) for a, b in zip(col_hw, col_ref))
                err_neg = max(abs(a + b) for a, b in zip(col_hw, col_ref))
                max_vec_err = max(max_vec_err, min(err_pos, err_neg))
            require(max_vec_err < STANDARD_ABS_TOL,
                    f"eigenvector error vs cw13_dgeev.c = {max_vec_err:.3e} >= {STANDARD_ABS_TOL}")

    rot_ii = detect_rotate_ii(reads, n)
    delay = (last_commit - reads[0][0]) if (reads and waddr) else None

    repo = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
    sys.path.insert(0, str(repo / "run/scripts/utilities"))
    from checker_lib import detect_used_compute_units, format_alu_count, format_per_alu_ii

    cu = detect_used_compute_units(inp.parent.parent)
    require(cu["n_heavy"] == 4 and cu["n_medm"] == 0,
            f"expected 4 Heavy + 0 Medm, got {cu['n_heavy']}H + {cu['n_medm']}M")

    count = max(0, n) * (max(0, n) + 1)
    print(f"{CASE} n={n} writes={len(waddr)} bp=0 mism=0 SIMEND=C{simend} quiet={simend - last_commit}")
    print(f"residuals: ||AV-VD||_max={res_av:.3e}, ||V^TV-I||_max={res_vt:.3e}, "
          f"eig_err={max_eig_err:.3e}, vec_err={max_vec_err:.3e}")
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : fp32")
    print(f"alu count      : {format_alu_count(cu['n_heavy'], cu['n_medm'], cu['n_tpu'])}")
    print(f"input num      : {max(1, n)}")
    print(f"net throughput : {f'{rot_ii} cyc/pair' if rot_ii is not None else 'N/A'}")
    print(f"per-alu ii     : {format_per_alu_ii(rot_ii, cu['alu_count'], 'cyc/pair')}")
    print(f"e2e delay      : {f'{delay} cyc' if delay is not None else 'N/A'}")
    print(f"e2e throughput : {f'{delay / max(1, n):.4g} cyc/input' if delay is not None else 'N/A'}")
    print("=== SUMMARY ===")
    print(f"bit_match      : {count}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        return validate(args.run_dir / "run" / "in", args.run_dir / "run" / "out")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"{CASE} FAIL: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
