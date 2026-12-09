#!/usr/bin/env python3
"""ts076_s279 FP32 无分支 if-conversion 6 趟空间流水（4 Heavy）双参考结果与性能检查器。

核对内容：
1. 链接 app/c_model (cbb_alul_ops_r0p4) 编译 ts076_s279_cmodel.c 与 ts076_s279.c 双参考。
2. 核验 p8(DO48/DO49) 全部 6 趟共 6*N 拍同拍 MWA/MWD 握手与 UNICAST 写地址合法性。
3. 核验 bank5(a)、bank6(b)、bank7(c) 全部 N 项与 cmodel 严格 0 bitmatch，并报告相对标准 C 的 max_ulp。
4. 报告 6 趟净吞吐总和 cyc/elem、稳态 per-alu ii（4 Heavy = 4 ALU）与端到端 e2e。
"""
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

CASE_NAME = "ts076_s279"
UDM_BANK_DEPTH = 1024
SENTINEL_WORD = 0x7FC00001
REQUIRED_ROUTES = ((26, 2), (8, 20), (2, 8), (0, 9), (48, 0), (49, 1))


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


def run_dual_reference(banks: list[list[int]], n: int):
    case_dir = Path(__file__).resolve().parent
    cmodel_root = find_repo_root() / "app" / "c_model"
    cm_srcs = [str(cmodel_root / "src" / s) for s in ("alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c")]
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
        f_arr = ct.c_float * n
        u_arr = ct.c_uint32 * n

        f_args = [f_arr(*(f32(x) for x in banks[k][:n])) for k in range(5)]
        fn = lib.ts076_s279_fp32
        fn.argtypes = [ct.POINTER(ct.c_float)] * 5 + [ct.c_int]
        fn.restype = ct.c_float
        fn(*f_args, ct.c_int(n))
        std = ([u32(v) for v in f_args[0]], [u32(v) for v in f_args[1]], [u32(v) for v in f_args[2]])

        u_args = [u_arr(*banks[k][:n]) for k in range(5)]
        cm = lib.ts076_s279_fp32_cmodel
        cm.argtypes = [ct.POINTER(ct.c_uint32)] * 5 + [ct.c_int]
        cm.restype = None
        cm(*u_args, ct.c_int(n))
        cmod = (list(u_args[0]), list(u_args[1]), list(u_args[2]))
        return cmod, std


def main() -> int:
    args = parse_args()
    repo_root = find_repo_root()
    work = args.run_dir.resolve() if args.run_dir else repo_root
    put_log = os.environ.get("PUT_CASE_LOG")
    sim_log = (work / "simulation.log") if args.run_dir else (Path(put_log).resolve() if put_log else repo_root / "run/log" / f"{CASE_NAME}_sim.log")

    check_sim_console_log(sim_log)
    n = read_hex_words(work / "run/out" / f"{CASE_NAME}_parameters.txt")[0]
    in_banks = [read_hex_words(work / "run/in" / f"udm_mb{k}_init.hex") for k in range(5)]
    out_mem = {}
    for bk in (5, 6, 7):
        w = read_hex_words(work / "run/in" / f"udm_mb{bk}_init.hex")
        if any(x != SENTINEL_WORD for x in w):
            raise ValueError(f"输出 bank{bk} 初始镜像未全填哨兵")
        out_mem[bk] = list(w)

    (cm_a, cm_b, cm_c), (std_a, std_b, std_c) = run_dual_reference(in_banks, n)
    start_cyc, end_cyc = read_uctl_window(work)

    errors: list[str] = []
    wa = read_dsw_beats(work / "run/out/dsw_do48.log", through_cycle=end_cyc)
    wd = read_dsw_beats(work / "run/out/dsw_do49.log", through_cycle=end_cyc)
    if len(wa) != 6 * n or len(wd) != 6 * n:
        errors.append(f"p8 6 趟总写拍数应为 {6 * n}，实际 MWA={len(wa)}, MWD={len(wd)}")

    # 检查 p8 全部 6 趟写入同拍且地址合法，同时收集最终输出 bank5/6/7
    bank_writes: dict[int, list[int]] = {}
    for idx, ((ca, addr), (cd, data)) in enumerate(zip(wa, wd)):
        if ca != cd:
            errors.append(f"第 {idx} 拍 MWA@{ca} 与 MWD@{cd} 未同拍")
            break
        mode, mask, off = (addr >> 26) & 3, (addr >> 10) & 0xFFFF, addr & 0x3FF
        if mode != 0 or mask == 0 or (mask & (mask - 1)) != 0:
            errors.append(f"非法 UNICAST 写地址 0x{addr:08x} @ cyc {ca}")
            continue
        bk = mask.bit_length() - 1
        bank_writes.setdefault(bk, []).append(ca)
        if bk in out_mem:
            out_mem[bk][off] = data

    max_ulp = 0
    total_mis = 0
    for name, bk, cm_ref, std_ref in (("a", 5, cm_a, std_a), ("b", 6, cm_b, std_b), ("c", 7, cm_c, std_c)):
        mis = 0
        for i in range(n):
            max_ulp = max(max_ulp, fp32_ulp_diff(out_mem[bk][i], std_ref[i]))
            if out_mem[bk][i] != cm_ref[i]:
                if mis < 3:
                    errors.append(f"{name}[{i}] 不符：实际 0x{out_mem[bk][i]:08x} ({f32(out_mem[bk][i]):.6g}) != cmodel 0x{cm_ref[i]:08x} ({f32(cm_ref[i]):.6g})")
                mis += 1
        total_mis += mis
        if mis > 3:
            errors.append(f"{name} 共 {mis}/{n} 项不匹配")
        if any(x != SENTINEL_WORD for x in out_mem[bk][n:]):
            errors.append(f"bank{bk} 非输出区哨兵被破坏")

    alu_count = checker_lib.alu_count_from_cores(4, 0)  # 4 Heavy + 0 Medm = 4 ALU
    alu_text = checker_lib.format_alu_count(4, 0, 0)
    # 多趟稳态记账：6 趟各自稳态 (last - first)/(N - 1) 之和
    if len(wd) >= 6 * n and n >= 2:
        net_tp = sum((wd[p * n + n - 1][0] - wd[p * n][0]) / (n - 1) for p in range(6))
    else:
        net_tp = None
    per_alu_text = checker_lib.format_per_alu_ii(net_tp, alu_count, "cyc/result")
    last_write = wd[-1][0] if wd else end_cyc
    e2e = last_write - start_cyc + 1
    e2e_tp = e2e / n if n > 0 else None
    passed = not errors
    bit_match = 3 * n - total_mis
    extra_beats = max(0, len(wd) - 6 * n)
    missing_beats = max(0, 6 * n - len(wd))

    print("=" * 72)
    print(f"{CASE_NAME} 检查报告  (N={n}, Branchless if-conversion 6-Pass Spatial Pipeline)")
    print(f"root           : {work}")
    print("")
    print("=== PERFORMANCE (Heavy(4) / UPT0) ===")
    print("core           : Heavy")
    print("dtype          : fp32")
    print(f"alu count      : {alu_text}")
    print(f"input num      : {n} (本例原始输入元素数)")
    print(f"net throughput : {f'{net_tp:.4g} cyc/result' if net_tp is not None else 'N/A'} (6-pass sum)")
    print(f"per-alu ii     : {per_alu_text}")
    print(f"e2e start      : {start_cyc} (本UPT UCTL首条指令周期)")
    print(f"e2e end        : {last_write} (末笔业务写MWA/MWD握手完成周期)")
    print(f"e2e delay      : {e2e} cycles")
    print(f"e2e throughput : {f'{e2e_tp:.4g} cyc/input' if e2e_tp is not None else 'N/A'} (e2e delay / input num)")
    print(f"p8_writes      : {len(wd)}/{6 * n} (6 passes)  max_ulp_vs_stdC={max_ulp}")
    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
    else:
        print(f"cmodel_bitmatch: a({n}/{n}), b({n}/{n}), c({n}/{n})  0-bit diff")
    print("")
    print("=== SUMMARY ===")
    print(f"bit_match      : {bit_match}")
    print(f"bit_mismatch   : {total_mis}")
    print(f"extra_beats    : {extra_beats}")
    print(f"missing_beats  : {missing_beats}")
    print(f"RESULT         : {'PASS' if passed else 'FAIL'}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
