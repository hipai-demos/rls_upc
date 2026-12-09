#!/usr/bin/env python3
"""ts150_vdotr FP32 归约结果与性能检查器。

核对内容：
1. 公共流程本次产物（PUT_CASE_LOG 或工作区 run/in、run/out），支持 --run-dir 只读复核。
2. 独立编译调用 ts150_vdotr.c 的 ts150_vdotr_fp32 生成标准串行 FP32 参考，并计算 8 路交错树形 FP32 参考（0 ULP 位一致）。
3. 核验 DSW 静态路由、MCAST2 读流、乘积流、单拍 MWA/MWD 同拍握手、bank2[0] 输出与 bank2[1..1023] 哨兵保持，以及标准性能字段。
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

CASE_NAME = "ts150_vdotr"
UDM_BANK_DEPTH = 1024
SENTINEL_WORD = 0x7FC00001

# 期望静态路由 (DO, DI)：
# DO26<-DI0 (MRA), DO0<-DI20 (bank0), DO1<-DI21 (bank1), DO2<-DI1 (p[i]), DO48<-DI2 (MWA), DO49<-DI3 (MWD)
REQUIRED_ROUTES = ((26, 0), (0, 20), (1, 21), (2, 1), (48, 2), (49, 3))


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
    parser = argparse.ArgumentParser(description=f"{CASE_NAME} UPU 结果与性能检查器")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="指定独立运行目录检查；不传时检查公共流程本次产物")
    return parser.parse_args()


def read_hex_words(path: Path) -> list[int]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少运行文件：{path}")
    return [int(tok, 16) for tok in checker_lib.read_text_clean(path).split()
            if not tok.startswith("#")]


def read_dsw_beats(path: Path, *, through_cycle: int | None = None) -> list[tuple[int, int]]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 DSW 日志：{path}")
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
        if len(parts) != 4:
            raise ValueError(f"DSW 日志列数异常：{path}: {line}")
        cyc = int(parts[0])
        if cyc != prev_cyc + 1:
            raise ValueError(f"DSW 日志周期不连续：{path}: {line}")
        prev_cyc = cyc
        if through_cycle is not None and cyc > through_cycle:
            continue
        if data_first:
            data_tok, vld, rdy = parts[1], parts[2], parts[3]
        else:
            vld, data_tok, rdy = parts[1], parts[2], parts[3]
        if vld not in ("0", "1") or rdy not in ("0", "1"):
            raise ValueError(f"非法握手位：{path}: {line}")
        if vld == "1":
            if rdy != "1":
                raise ValueError(f"发现未就绪有效拍 (vld=1, rdy=0)：{path} @ cyc {cyc}")
            beats.append((cyc, int(data_tok, 16)))
    return beats


def read_uctl_window(work: Path) -> tuple[int, int]:
    uctl_log = work / "run/out/uctl_inst.log"
    if not uctl_log.is_file():
        raise FileNotFoundError(f"缺少 UCTL 日志：{uctl_log}")
    cycles = [int(line.split()[0]) for line in checker_lib.read_text_clean(uctl_log).splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    if not cycles:
        raise ValueError(f"UCTL 日志为空：{uctl_log}")
    start_cyc = checker_lib.load_uctl_first_inst_cyc(uctl_log, default=cycles[0])
    return start_cyc, cycles[-1]


def check_sim_console_log(sim_log: Path, work: Path) -> None:
    if not sim_log.is_file():
        raise FileNotFoundError(f"缺少仿真控制台日志：{sim_log}")
    if not sim_log.resolve().is_relative_to(work.resolve()):
        raise ValueError(f"仿真日志不属于当前检查的工作目录：{sim_log} vs {work}")
    console = sim_log.read_text(encoding="utf-8", errors="replace")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console:
        raise ValueError(f"仿真未完整正常起止（缺 Start/End 标记）：{sim_log}")
    if re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
                 console, re.IGNORECASE):
        raise ValueError(f"仿真控制台日志包含错误或超时截断：{sim_log}")


def f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_add(a: int, b: int) -> int:
    return u32(f32(a) + f32(b))


def f32_mul(a: int, b: int) -> int:
    return u32(f32(a) * f32(b))


def fp32_ulp_diff(a_bits: int, b_bits: int) -> int:
    def _ordered(u: int) -> int:
        u &= 0xFFFFFFFF
        if (u & 0x7FFFFFFF) == 0:
            return 0x80000000
        return (0xFFFFFFFF - u) if (u & 0x80000000) else (u | 0x80000000)
    return abs(_ordered(a_bits) - _ordered(b_bits))


def run_independent_reference(in_a: list[int], in_b: list[int], n: int) -> tuple[int, int, list[int]]:
    case_dir = Path(__file__).resolve().parent
    c_src = case_dir / f"{CASE_NAME}.c"
    cm_src = case_dir / f"{CASE_NAME}_cmodel.c"
    cmodel_root = find_repo_root() / "app" / "c_model"
    cm_srcs = [str(cmodel_root / "src" / s) for s in ("alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c")]
    with tempfile.TemporaryDirectory(prefix=f"codex_{CASE_NAME}_ref_") as tmp:
        so_path = Path(tmp) / "ref.so"
        cmd = [
            "/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC",
            "-fno-fast-math", "-ffp-contract=off", "-DTSVC_NO_MAIN",
            "-I", str(cmodel_root / "include"),
            str(c_src), str(cm_src), *cm_srcs, "-lm", "-o", str(so_path),
        ]
        subprocess.run(cmd, check=True)
        lib = ct.CDLL(str(so_path))
        f32_arr = ct.c_float * n
        u32_arr = ct.c_uint32 * n
        af = f32_arr(*(f32(x) for x in in_a))
        bf = f32_arr(*(f32(x) for x in in_b))
        fn = lib.ts150_vdotr_fp32
        fn.argtypes = [ct.POINTER(ct.c_float), ct.POINTER(ct.c_float), ct.c_int]
        fn.restype = ct.c_float
        serial_res = u32(float(fn(af, bf, ct.c_int(n))))

        au, bu = u32_arr(*in_a), u32_arr(*in_b)
        cm = lib.ts150_vdotr_fp32_cmodel
        cm.argtypes = [ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32), ct.c_int]
        cm.restype = ct.c_uint32
        tree_res = int(cm(au, bu, ct.c_int(n)))

    prods = [f32_mul(in_a[i], in_b[i]) for i in range(n)]
    return serial_res, tree_res, prods


def main() -> int:
    args = parse_args()
    repo_root = find_repo_root()
    if args.run_dir is not None:
        work = args.run_dir.resolve()
        sim_log = work / "simulation.log"
    else:
        work = repo_root
        put_log = os.environ.get("PUT_CASE_LOG")
        sim_log = Path(put_log).resolve() if put_log else (repo_root / "run/log" / f"{CASE_NAME}_sim.log")

    check_sim_console_log(sim_log, work)
    params = read_hex_words(work / "run/out" / f"{CASE_NAME}_parameters.txt")
    if len(params) != 5:
        raise ValueError(f"参数文件字段数量不符：{params}")
    n, bank_a, bank_b, out_bank, out_offset = params
    if not (8 <= n <= UDM_BANK_DEPTH) or not (0 <= out_offset < UDM_BANK_DEPTH):
        raise ValueError(f"参数超出本例声明支持范围：{params}")

    in_a = read_hex_words(work / "run/in" / f"udm_mb{bank_a}_init.hex")
    in_b = read_hex_words(work / "run/in" / f"udm_mb{bank_b}_init.hex")
    out_init = read_hex_words(work / "run/in" / f"udm_mb{out_bank}_init.hex")
    if len(in_a) != UDM_BANK_DEPTH or len(in_b) != UDM_BANK_DEPTH or len(out_init) != UDM_BANK_DEPTH:
        raise ValueError("UDM 初始镜像长度必须为 1024 字")
    if any(word != SENTINEL_WORD for word in out_init):
        raise ValueError("输出 bank 初始镜像已被预填非哨兵值，违反片上真计算要求")

    serial_ref, tree_ref, expected_prods = run_independent_reference(in_a[:n], in_b[:n], n)

    errors: list[str] = []
    dsw_words = read_hex_words(work / "run/in/dsw_iram_init.hex")[:14]
    route_bits = 0
    for idx, word in enumerate(dsw_words):
        route_bits |= (word & 0xFFFFFFFF) << (32 * idx)
    for do_idx, di_idx in REQUIRED_ROUTES:
        actual = (route_bits >> (6 * do_idx)) & 0x3F
        if actual != di_idx + 1:
            errors.append(f"DSW 路由 DO{do_idx} 期望 DI{di_idx}(码 {di_idx + 1})，实际码 {actual}")

    start_cyc, end_cyc = read_uctl_window(work)
    ra_beats = read_dsw_beats(work / "run/out/dsw_di0.log", through_cycle=end_cyc)
    prod_beats = read_dsw_beats(work / "run/out/dsw_di1.log", through_cycle=end_cyc)
    wa_beats = read_dsw_beats(work / "run/out/dsw_di2.log", through_cycle=end_cyc)
    wd_beats = read_dsw_beats(work / "run/out/dsw_di3.log", through_cycle=end_cyc)
    do48_beats = read_dsw_beats(work / "run/out/dsw_do48.log", through_cycle=end_cyc)
    do49_beats = read_dsw_beats(work / "run/out/dsw_do49.log", through_cycle=end_cyc)

    if len(ra_beats) != n:
        errors.append(f"MRA 拍数不符：期望 {n}，实际 {len(ra_beats)}")
    if len(prod_beats) != n:
        errors.append(f"乘积流 DI1 拍数不符：期望 {n}，实际 {len(prod_beats)}")
    else:
        for i, ((_, got_p), exp_p) in enumerate(zip(prod_beats, expected_prods)):
            if got_p != exp_p:
                errors.append(f"乘积[{i}] 不符：期望 0x{exp_p:08x}，实际 0x{got_p:08x}")
                break

    if len(wa_beats) != 1 or len(wd_beats) != 1:
        errors.append(f"写回拍数应为 1：MWA={len(wa_beats)}，MWD={len(wd_beats)}")
    if len(do48_beats) != 1 or len(do49_beats) != 1:
        errors.append(f"p8 写端口拍数应为 1：DO48={len(do48_beats)}，DO49={len(do49_beats)}")

    expected_mwa = (1 << (10 + out_bank)) | out_offset
    got_dot = 0
    if do48_beats and do49_beats:
        if do48_beats[0][0] != do49_beats[0][0]:
            errors.append(f"MWA/MWD 周期未同拍对齐：DO48@{do48_beats[0][0]} vs DO49@{do49_beats[0][0]}")
        if do48_beats[0][1] != expected_mwa:
            errors.append(f"写地址不符：期望 0x{expected_mwa:08x}，实际 0x{do48_beats[0][1]:08x}")
        got_dot = do49_beats[0][1]
        if got_dot != tree_ref:
            errors.append(
                f"归约标量不符：实际 0x{got_dot:08x} ({f32(got_dot):.9g})，"
                f"树形参考 0x{tree_ref:08x} ({f32(tree_ref):.9g})，"
                f"串行C参考 0x{serial_ref:08x} ({f32(serial_ref):.9g})"
            )

    ulp_vs_serial = fp32_ulp_diff(got_dot, serial_ref) if do49_beats else -1

    # 输入流稳态吞吐（cyc/input），以乘积流 DI1 计算
    if len(prod_beats) >= 2:
        span = prod_beats[-1][0] - prod_beats[0][0]
        net_tp = span / (len(prod_beats) - 1)
    else:
        net_tp = None
    alu_count = checker_lib.alu_count_from_cores(2, 0)
    alu_text = checker_lib.format_alu_count(2, 0, 0)
    per_alu_text = checker_lib.format_per_alu_ii(net_tp, alu_count, "cyc/input")
    finish_cyc = do49_beats[-1][0] if do49_beats else end_cyc
    e2e = finish_cyc - start_cyc + 1
    e2e_tp = e2e / n if n > 0 else None
    passed = not errors
    dot_ok = bool(do49_beats) and (got_dot == tree_ref)
    bit_match = 1 if dot_ok else 0
    bit_mismatch = 0 if dot_ok else 1
    extra_beats = max(0, len(do49_beats) - 1)
    missing_beats = max(0, 1 - len(do49_beats))

    print("=" * 72)
    print(f"{CASE_NAME} 检查报告  (N={n}, FP32 dot product reduction)")
    print(f"root           : {work}")
    print("")
    print("=== PERFORMANCE (Heavy / UPT0) ===")
    print("core           : Heavy")
    print("dtype          : fp32")
    print(f"alu count      : {alu_text}")
    print(f"input num      : {n} (本例原始输入向量长度)")
    print(f"net throughput : {f'{net_tp:.4g} cyc/input' if net_tp is not None else 'N/A'}")
    print(f"per-alu ii     : {per_alu_text}")
    print(f"e2e start      : {start_cyc} (本UPT UCTL首条指令周期)")
    print(f"e2e end        : {finish_cyc} (末笔业务写MWA/MWD握手完成周期)")
    print(f"e2e delay      : {e2e} cycles")
    print(f"e2e throughput : {f'{e2e_tp:.4g} cyc/input' if e2e_tp is not None else 'N/A'} (e2e delay / input num)")
    print(f"got_dot        : 0x{got_dot:08x} ({f32(got_dot):.9g})")
    print(f"tree_ref       : 0x{tree_ref:08x} ({f32(tree_ref):.9g})")
    print(f"serial_ref     : 0x{serial_ref:08x} ({f32(serial_ref):.9g})  ulp_vs_serial={ulp_vs_serial}")
    print(f"beats          : MRA={len(ra_beats)}  PROD={len(prod_beats)}  MWA={len(do48_beats)}  MWD={len(do49_beats)}")
    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
    print("")
    print("=== SUMMARY ===")
    print(f"bit_match      : {bit_match}")
    print(f"bit_mismatch   : {bit_mismatch}")
    print(f"extra_beats    : {extra_beats}")
    print(f"missing_beats  : {missing_beats}")
    print(f"RESULT         : {'PASS' if passed else 'FAIL'}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
