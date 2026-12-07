#!/usr/bin/env python3
"""ReedSolomon_encode checker: C RS(15,11) parity [8,4,6,9]; PROC_1 tx via r2+dpi_reg r1=0; no mul"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HEX_LINE = __import__("re").compile(r"^[0-9a-fA-F]+$")

IN_LEN = 4
UPU0_PIPE_FILL = 13
UCTL_BOOT_SKEW = 4
BN_SCALE = 3
BN_BIAS = 0


def repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "run" / "out").is_dir() and (parent / "run" / "in").is_dir():
            return parent
    for parent in here.parents:
        if (parent / "run" / "out").is_dir():
            return parent
    return here.parents[3]


def resolve_root(arg: str | None) -> Path:
    if arg:
        candidate = Path(arg).expanduser().resolve()
        if candidate.is_dir() and (candidate / "run" / "out").is_dir():
            return candidate
        print(f"WARN: root {arg!r} invalid, auto-detect repo")
    detected = repo_root()
    if not (detected / "run" / "out").is_dir():
        raise SystemExit("ERROR: cannot find repo root (need run/out).")
    return detected


def load_ref_hex(path: Path) -> list[int]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}\n  hint: run python run/scripts/run_sim.py -case ReedSolomon_encode"
        )
    vals: list[int] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not HEX_LINE.match(line):
            raise ValueError(f"{path}: invalid hex line: {line!r}")
        vals.append(int(line, 16))
    return vals


def load_dsw_vld_data(path: Path) -> list[tuple[int, int]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    beats: list[tuple[int, int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        cyc = int(parts[0])
        if parts[1] in ("0", "1") and parts[2] not in ("0", "1"):
            vld, data_tok, _rdy = parts[1], parts[2], parts[3]
        else:
            data_tok, vld, _rdy = parts[1], parts[2], parts[3]
        if vld != "1":
            continue
        if "x" in data_tok.lower():
            beats.append((cyc, -1))
            continue
        beats.append((cyc, int(data_tok, 16) & 0xFFFFFFFF))
    return beats


def load_uctl_first_inst_cyc(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        return int(parts[0])
    raise ValueError(f"{path}: no uctl instruction line found")


def to_u32(v: int) -> int:
    return v & 0xFFFFFFFF


def compute_performance(
    name: str,
    log_path: Path,
    uctl_start_cyc: int,
    ref: list[int] | None = None,
) -> dict:
    raw = load_dsw_vld_data(log_path)
    if ref:
        beats, _, _ = score_window(ref, raw)
    else:
        beats = [(c, d) for c, d in raw if d >= 0]
    cycs = [c for c, _ in beats]
    n_out = len(cycs)
    net_throughput = None
    if n_out >= 2:
        gaps = [cycs[i + 1] - cycs[i] for i in range(n_out - 1)]
        net_throughput = sum(gaps) / len(gaps)
    if n_out >= 1:
        last_out_cyc = cycs[-1]
        e2e_end_cyc = last_out_cyc + 2
        e2e_delay = e2e_end_cyc - uctl_start_cyc
        e2e_throughput = e2e_delay / IN_LEN
    else:
        last_out_cyc = None
        e2e_end_cyc = None
        e2e_delay = None
        e2e_throughput = None
    return {
        "name": name,
        "log": log_path,
        "input_num": IN_LEN,
        "n_out": n_out,
        "first_out_cyc": cycs[0] if cycs else None,
        "last_out_cyc": last_out_cyc,
        "net_throughput": net_throughput,
        "uctl_start_cyc": uctl_start_cyc,
        "e2e_end_cyc": e2e_end_cyc,
        "e2e_delay": e2e_delay,
        "e2e_throughput": e2e_throughput,
    }


def print_performance_row(row: dict) -> None:
    print(f"=== PERFORMANCE ({row['name']}) ===")
    print(f"log            : {row['log']} ({row['n_out']} vld=1 beats)")
    print(f"input num      : {row['input_num']}")
    if row["net_throughput"] is None:
        print("net throughput : N/A")
    else:
        print(f"net throughput : {row['net_throughput']:.4g} cyc/result")
    print(f"e2e start      : cyc={row['uctl_start_cyc']}")
    if row["e2e_end_cyc"] is None:
        print("e2e delay      : N/A")
        print("e2e throughput : N/A")
    else:
        print(
            f"e2e end        : cyc={row['e2e_end_cyc']} "
            f"(last vld={row['last_out_cyc']} + 2)"
        )
        print(f"e2e delay      : {row['e2e_delay']} cycles")
        print(f"e2e throughput : {row['e2e_throughput']:.4g} cyc/input")
    print()


def score_window(ref: list[int], got: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int, int]:
    """Drop X beats; start at first ref[0]; keep IN_LEN numeric beats."""
    n_x = sum(1 for _, d in got if d < 0)
    numeric = [(c, to_u32(d)) for c, d in got if d >= 0]
    start = 0
    if ref:
        for i, (_, data) in enumerate(numeric):
            if data == ref[0]:
                start = i
                break
    window = numeric[start : start + len(ref)]
    trailing = max(0, len(numeric) - start - len(ref))
    return window, n_x, trailing


def compare_pair(name: str, ref_path: Path, log_path: Path, max_mismatch_print: int = 8) -> dict:
    ref = [to_u32(v) for v in load_ref_hex(ref_path)]
    raw = load_dsw_vld_data(log_path)
    got, n_x, trailing = score_window(ref, raw)
    got_data = [d for _, d in got]
    got_cyc = [c for c, _ in got]
    n_ref, n_got = len(ref), len(got_data)
    n_cmp = min(n_ref, n_got)
    match = mismatch = 0
    detail: list[str] = []
    for i in range(n_cmp):
        exp, act = ref[i], got_data[i]
        if exp != act:
            mismatch += 1
            if len(detail) < max_mismatch_print:
                detail.append(f"  [{i}] cyc={got_cyc[i]} exp=0x{exp:08x} got=0x{act:08x}")
        else:
            match += 1
    missing = max(0, n_ref - n_got)
    print(f"=== {name} ===")
    print(f"ref : {ref_path} ({n_ref} words)")
    print(f"log : {log_path} (vld=1={len(raw)}, skip_x={n_x}, score={n_got}, trailing={trailing})")
    print(f"bit_match   : {match}")
    print(f"bit_mismatch: {mismatch}")
    if trailing:
        print(f"trailing_beats: {trailing} (not scored)")
    if missing:
        print(f"missing_beats: {missing}")
    for line in detail:
        print(line)
    ok = mismatch == 0 and missing == 0 and n_got == n_ref
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    print()
    return {
        "name": name,
        "match": match,
        "mismatch": mismatch,
        "extra": trailing,
        "missing": missing,
        "skip_x": n_x,
        "pass": ok,
    }


def confirm_cend(base: Path, log0: Path) -> int:
    got0 = len(load_dsw_vld_data(log0))
    print("=" * 60)
    print("ReedSolomon_encode CEND/FILL/EMPT")
    print(f"root: {base}")
    print("=" * 60)
    print(f"__in_len = {IN_LEN}")
    print(f"dsw_di1 vld=1: {got0}/{IN_LEN}")
    print(f"  UPU0 FILL=0 EMPT={UPU0_PIPE_FILL} CEND={IN_LEN + UPU0_PIPE_FILL}")
    print(f"  UCTL FILL=0 EMPT={UPU0_PIPE_FILL + UCTL_BOOT_SKEW} "
          f"CEND={IN_LEN + UPU0_PIPE_FILL + UCTL_BOOT_SKEW}")
    return 0


def main() -> int:

        # --- A-grade stub gate (auto) ---
    import sys as _sys
    from pathlib import Path as _Path
    _base = None
    for _p in [_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents]:
        if (_p / "run" / "scripts" / "checker_lib.py").is_file():
            _base = _p
            break
    if _base is None:
        _base = _Path.cwd()
    _sys.path.insert(0, str(_base / "run" / "scripts"))
    from checker_lib import fail_stub, is_stub_asm
    _v = _base / "app/case_world/28_ReedSolomon_encode/cw28_ReedSolomon_encode.v"
    if (not _v.is_file()) or is_stub_asm(_v):
        raise SystemExit(fail_stub("cw28_ReedSolomon_encode", _v))
    # --- end stub gate ---
    parser = argparse.ArgumentParser(description="ReedSolomon_encode ref vs dsw bitmatch")
    parser.add_argument("root", nargs="?", default=None)
    parser.add_argument("--ref0", default="run/out/ref_out.hex")
    parser.add_argument("--log0", default="run/out/dsw_di1.log")
    parser.add_argument("--cend", action="store_true")
    parser.add_argument("--perf", action="store_true")
    parser.add_argument("--no-perf", action="store_true")
    parser.add_argument("--uctl-log", default="run/out/uctl_inst.log")
    args = parser.parse_args()

    base = resolve_root(args.root)
    if args.cend:
        return confirm_cend(base, base / args.log0)

    print("=================================== ")
    print("ReedSolomon_encode bitmatch check start")
    print(f"root: {base}")
    print("formula: C RS(15,11) parity [8,4,6,9]; PROC_1 tx via r2+dpi_reg r1=0; no mul")
    print()

    if args.perf:
        uctl_start = load_uctl_first_inst_cyc(base / args.uctl_log)
        ref0 = [to_u32(v) for v in load_ref_hex(base / args.ref0)]
        print_performance_row(
            compute_performance("dsw_di1 / ref_out0", base / args.log0, uctl_start, ref0)
        )
        return 0

    result = compare_pair("ref_out0 vs dsw_di1 (fir taps=1)", base / args.ref0, base / args.log0)
    print("=== SUMMARY ===")
    print(f"bit_match     : {result['match']}")
    print(f"bit_mismatch  : {result['mismatch']}")
    print(f"skip_x        : {result['skip_x']}")
    print(f"trailing      : {result['extra']}")
    print(f"missing_beats : {result['missing']}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")

    if not args.no_perf:
        print()
        uctl_start = load_uctl_first_inst_cyc(base / args.uctl_log)
        print_performance_row(
            compute_performance(
                "dsw_di1 / ref_out0",
                base / args.log0,
                uctl_start,
                [to_u32(v) for v in load_ref_hex(base / args.ref0)],
            )
        )

    print("ReedSolomon_encode bitmatch check end")
    print("=================================== ")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
