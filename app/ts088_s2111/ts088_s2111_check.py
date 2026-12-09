#!/usr/bin/env python3
"""ts088_s2111 FP32 范式 3 (二维波前 + FDIV.S) 双参考结果与性能检查器。"""
from __future__ import annotations

import argparse
import ctypes as ct
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

CASE_NAME = "ts088_s2111"
UDM_BANK_DEPTH = 1024
SENTINEL_WORD = 0x7FC00001
REQUIRED_ROUTES = ((26, 0), (0, 20), (3, 20), (8, 1), (2, 8), (48, 2), (49, 3))


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "run_all.py").is_file() or (parent / "sw" / "design").is_dir():
            return parent
    raise FileNotFoundError(f"无法从 {here} 向上定位工作区根目录")


_SCRIPTS_DIR = str(find_repo_root() / "run" / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import checker_lib  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{CASE_NAME} UPU 双参考结果与性能检查器")
    parser.add_argument("--run-dir", type=Path, default=None)
    return parser.parse_args()


def read_hex_words(path: Path) -> list[int]:
    return [int(tok, 16) for tok in checker_lib.read_text_clean(path).split()
            if not tok.startswith("#")]


def read_dsw_beats(path: Path, *, through_cycle: int | None = None) -> list[tuple[int, int]]:
    beats: list[tuple[int, int]] = []
    data_first: bool | None = None
    prev_cyc = -1
    for raw in checker_lib.read_text_clean(path).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if "cyc data vld rdy" in line:
                data_first = True
            elif "cyc vld data rdy" in line:
                data_first = False
            continue
        parts = line.split()
        cyc = int(parts[0])
        if cyc != prev_cyc + 1:
            raise ValueError(f"DSW 日志周期不连续：{path}: {line}")
        prev_cyc = cyc
        if through_cycle is not None and cyc > through_cycle:
            continue
        data_tok, vld, rdy = (parts[1], parts[2], parts[3]) if data_first else (parts[2], parts[1], parts[3])
        if vld == "1":
            if rdy != "1":
                raise ValueError(f"发现反压 (vld=1, rdy=0)：{path} @ cyc {cyc}")
            beats.append((cyc, int(data_tok, 16)))
    return beats


def read_uctl_window(work: Path) -> tuple[int, int]:
    uctl_log = work / "run/out/uctl_inst.log"
    cycles = [int(line.split()[0]) for line in checker_lib.read_text_clean(uctl_log).splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    return checker_lib.load_uctl_first_inst_cyc(uctl_log, default=cycles[0]), cycles[-1]


def check_sim_console_log(sim_log: Path) -> None:
    console = sim_log.read_text(encoding="utf-8", errors="replace")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console:
        raise ValueError(f"仿真未完整正常起止：{sim_log}")
    if re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time", console, re.IGNORECASE):
        raise ValueError(f"仿真日志包含错误或超时：{sim_log}")


def f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def fp32_ulp_diff(a_bits: int, b_bits: int) -> int:
    def _ord(u: int) -> int:
        u &= 0xFFFFFFFF
        if (u & 0x7FFFFFFF) == 0:
            return 0x80000000
        return (0xFFFFFFFF - u) if (u & 0x80000000) else (u | 0x80000000)
    return abs(_ord(a_bits) - _ord(b_bits))


def run_dual_reference(in_aa: list[int], m: int) -> tuple[list[int], list[int]]:
    case_dir = Path(__file__).resolve().parent
    cmodel_root = find_repo_root() / "app" / "c_model"
    cm_srcs = [str(cmodel_root / "src" / s) for s in ("alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c")]
    total = m * m
    with tempfile.TemporaryDirectory(prefix=f"codex_{CASE_NAME}_ref_") as tmp:
        so_path = Path(tmp) / "ref.so"
        subprocess.run([
            "/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC",
            "-fno-fast-math", "-ffp-contract=off", "-DTSVC_NO_MAIN",
            "-I", str(cmodel_root / "include"),
            str(case_dir / f"{CASE_NAME}.c"),
            str(case_dir / f"{CASE_NAME}_cmodel.c"),
            *cm_srcs, "-lm", "-o", str(so_path),
        ], check=True)
        lib = ct.CDLL(str(so_path))
        f_arr = ct.c_float * total
        u_arr = ct.c_uint32 * total

        af = f_arr(*(f32(x) for x in in_aa[:total]))
        fn = lib.ts088_s2111_fp32
        fn.argtypes = [ct.POINTER(ct.c_float), ct.c_int]
        fn.restype = ct.c_float
        fn(af, ct.c_int(m))
        std = [u32(v) for v in af]

        au = u_arr(*in_aa[:total])
        cm = lib.ts088_s2111_fp32_cmodel
        cm.argtypes = [ct.POINTER(ct.c_uint32), ct.c_int]
        cm.restype = None
        cm(au, ct.c_int(m))
        return list(au), std


def main() -> int:
    args = parse_args()
    repo_root = find_repo_root()
    work = args.run_dir.resolve() if args.run_dir else repo_root
    put_log = os.environ.get("PUT_CASE_LOG")
    sim_log = (work / "simulation.log") if args.run_dir else (Path(put_log).resolve() if put_log else repo_root / "run/log" / f"{CASE_NAME}_sim.log")

    check_sim_console_log(sim_log)
    m = read_hex_words(work / "run/out" / f"{CASE_NAME}_parameters.txt")[0]
    total = m * m
    in_aa = read_hex_words(work / "run/in/udm_mb0_init.hex")
    out_init = read_hex_words(work / "run/in/udm_mb1_init.hex")
    if any(x != SENTINEL_WORD for x in out_init):
        raise ValueError("输出 bank1 初始镜像未全填哨兵")
    out_mem = list(out_init)

    cm_ref, std_ref = run_dual_reference(in_aa, m)
    start_cyc, end_cyc = read_uctl_window(work)

    errors: list[str] = []
    dsw_words = read_hex_words(work / "run/in/dsw_iram_init.hex")[:14]
    route_bits = 0
    for idx, word in enumerate(dsw_words):
        route_bits |= (word & 0xFFFFFFFF) << (32 * idx)
    for do_idx, di_idx in REQUIRED_ROUTES:
        actual = (route_bits >> (6 * do_idx)) & 0x3F
        if actual != di_idx + 1:
            errors.append(f"DSW 路由 DO{do_idx} 期望 DI{di_idx}(码 {di_idx + 1})，实际码 {actual}")

    wa = read_dsw_beats(work / "run/out/dsw_do48.log", through_cycle=end_cyc)
    wd = read_dsw_beats(work / "run/out/dsw_do49.log", through_cycle=end_cyc)
    if len(wa) != total or len(wd) != total:
        errors.append(f"p8 写拍数应为 {total}，实际 MWA={len(wa)}, MWD={len(wd)}")

    # 构造期望写入顺序：行 0 (0..M-1) + 列 0 (M, 2M, ..., (M-1)M) + 29 条反对角线波前 k=2..2M-2
    exp_order: list[int] = list(range(m)) + [j * m for j in range(1, m)]
    steady_start_pos: int | None = None
    steady_end_pos: int | None = None
    for k in range(2, 2 * m - 1):
        j_start = 1 if k <= m else (k - (m - 1))
        len_k = (k - 1) if k <= m else (2 * m - 1 - k)
        if len_k >= 6 and steady_start_pos is None:
            steady_start_pos = len(exp_order)
        for p in range(len_k):
            j = j_start + p
            i = k - j
            exp_order.append(j * m + i)
        if len_k >= 6:
            steady_end_pos = len(exp_order) - 1

    for seq_idx, ((ca, addr), (cd, data)) in enumerate(zip(wa, wd)):
        if ca != cd:
            errors.append(f"第 {seq_idx} 拍 MWA@{ca} 与 MWD@{cd} 未同拍")
            break
        if seq_idx < len(exp_order):
            exp_off = exp_order[seq_idx]
            exp_addr = (1 << 11) | exp_off
            if addr != exp_addr:
                errors.append(f"第 {seq_idx} 拍写址 0x{addr:08x} != 期望 0x{exp_addr:08x} (off={exp_off})")
                break
            out_mem[exp_off] = data

    max_ulp = 0
    mis = 0
    for i in range(total):
        max_ulp = max(max_ulp, fp32_ulp_diff(out_mem[i], std_ref[i]))
        if out_mem[i] != cm_ref[i]:
            if mis < 4:
                errors.append(f"aa[{i}] 不符：实际 0x{out_mem[i]:08x} ({f32(out_mem[i]):.6g}) != cmodel 0x{cm_ref[i]:08x} ({f32(cm_ref[i]):.6g})")
            mis += 1
    if mis > 4:
        errors.append(f"aa 共 {mis}/{total} 项不匹配")
    if any(x != SENTINEL_WORD for x in out_mem[total:]):
        errors.append("bank1 非输出区哨兵被破坏")

    alu_count = checker_lib.alu_count_from_cores(2, 1)  # 2 Heavy + 1 Medm = 4 ALU
    alu_text = checker_lib.format_alu_count(2, 1, 0)
    inner_cnt = (m - 1) * (m - 1)
    if len(wd) >= total and steady_start_pos is not None and steady_end_pos is not None and steady_end_pos > steady_start_pos:
        # 主体零气泡波前区（L_k >= 6）稳态吞吐
        net_tp = (wd[steady_end_pos][0] - wd[steady_start_pos][0]) / (steady_end_pos - steady_start_pos)
    else:
        net_tp = None
    per_alu_text = checker_lib.format_per_alu_ii(net_tp, alu_count, "cyc/result")
    last_write = wd[-1][0] if wd else end_cyc
    e2e = last_write - start_cyc + 1
    e2e_tp = e2e / inner_cnt if inner_cnt > 0 else None
    passed = not errors
    bit_match = total - mis
    extra_beats = max(0, len(wd) - total)
    missing_beats = max(0, total - len(wd))

    print("=" * 72)
    print(f"{CASE_NAME} 检查报告  (M={m}x{m}={total}, inner={inner_cnt}, Paradigm 3: Anti-Diagonal Wavefront + Dual-Lane FDIV.S)")
    print(f"root           : {work}")
    print("")
    print("=== PERFORMANCE (Heavy(2)+Medm(1) / UPT0) ===")
    print("core           : Heavy+Medm")
    print("dtype          : fp32")
    print(f"alu count      : {alu_text}")
    print(f"input num      : {inner_cnt} (内部递推计算点数 (M-1)*(M-1))")
    print(f"net throughput : {f'{net_tp:.4g} cyc/result' if net_tp is not None else 'N/A'} (steady wavefront)")
    print(f"per-alu ii     : {per_alu_text}")
    print(f"e2e start      : {start_cyc} (本UPT UCTL首条指令周期)")
    print(f"e2e end        : {last_write} (末笔业务写MWA/MWD握手完成周期)")
    print(f"e2e delay      : {e2e} cycles")
    print(f"e2e throughput : {f'{e2e_tp:.4g} cyc/input' if e2e_tp is not None else 'N/A'} (e2e delay / input num)")
    print(f"p8_writes      : {len(wd)}/{total}  max_ulp_vs_stdC(double /1.9)={max_ulp}")
    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
    else:
        print(f"cmodel_bitmatch: aa({total}/{total})  0-bit diff")
    print("")
    print("=== SUMMARY ===")
    print(f"bit_match      : {bit_match}")
    print(f"bit_mismatch   : {mis}")
    print(f"extra_beats    : {extra_beats}")
    print(f"missing_beats  : {missing_beats}")
    print(f"RESULT         : {'PASS' if passed else 'FAIL'}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
