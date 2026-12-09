#!/usr/bin/env python3
"""ts001_s000 FP32 结果与性能检查器。

核对内容：
1. 公共流程本次产物（PUT_CASE_LOG 或工作区 run/in、run/out），支持 --run-dir 只读复核。
2. 独立编译调用 ts001_s000.c 的 ts001_s000_fp32 生成标准 FP32 参考，逐位 bitmatch。
3. 核验 DSW 静态路由、MWA/MWD 同拍握手、输出数量/顺序/地址、bank1 初态哨兵及标准性能字段。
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

CASE_NAME = "ts001_s000"
UDM_BANK_DEPTH = 1024
SENTINEL_WORD = 0x7FC00001

# (实现标签, core类型, 主精度dtype, 镜像前缀, Heavy核数, Medm核数, TPU数, 写端口p, 写地址DI, 写数据DI, 期望静态路由(DO, DI))
IMPLEMENTATIONS = (
    ("Heavy / UPT0", "Heavy", "fp32", "", 2, 0, 0, 1, 2, 1, ((0, 20), (26, 0), (27, 2), (28, 1))),
)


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


def read_uctl_window(work: Path, prefix: str) -> tuple[int, int]:
    uctl_log = work / "run/out" / f"{prefix}uctl_inst.log"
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


def read_artifacts(work: Path, sim_log: Path) -> tuple[int, int, int, list[int]]:
    check_sim_console_log(sim_log, work)
    params = read_hex_words(work / "run/out" / f"{CASE_NAME}_parameters.txt")
    if len(params) != 4:
        raise ValueError(f"参数文件字段数量不符：{params}")
    n, bank_b, out_bank, out_offset = params
    if not (1 <= n <= UDM_BANK_DEPTH) or not (0 <= out_offset < UDM_BANK_DEPTH) or out_offset + n > UDM_BANK_DEPTH:
        raise ValueError(f"参数超出本例声明支持范围：{params}")

    in_b = read_hex_words(work / "run/in" / f"udm_mb{bank_b}_init.hex")
    out_init = read_hex_words(work / "run/in" / f"udm_mb{out_bank}_init.hex")
    if len(in_b) != UDM_BANK_DEPTH or len(out_init) != UDM_BANK_DEPTH:
        raise ValueError("UDM 初始镜像长度必须为 1024 字")
    if any(word != SENTINEL_WORD for word in out_init[out_offset:out_offset + n]):
        raise ValueError("输出 bank 初始镜像已被预填非哨兵值，违反片上真计算要求")
    return n, out_bank, out_offset, in_b[:n]


def fp32_ulp_diff(a_bits: int, b_bits: int) -> int:
    def _ordered(u: int) -> int:
        u &= 0xFFFFFFFF
        if (u & 0x7FFFFFFF) == 0:
            return 0x80000000
        return (0xFFFFFFFF - u) if (u & 0x80000000) else (u | 0x80000000)
    return abs(_ordered(a_bits) - _ordered(b_bits))


def run_independent_reference(in_b: list[int], n: int) -> list[int]:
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
        af = f32_arr()
        bf = f32_arr(*(struct.unpack("<f", struct.pack("<I", x))[0] for x in in_b))
        fn = lib.ts001_s000_fp32
        fn.argtypes = [ct.POINTER(ct.c_float), ct.POINTER(ct.c_float), ct.c_int]
        fn.restype = ct.c_float
        fn(af, bf, ct.c_int(n))
        std_bits = [struct.unpack("<I", struct.pack("<f", v))[0] for v in af]

        au = u32_arr()
        bu = u32_arr(*in_b)
        cm = lib.ts001_s000_fp32_cmodel
        cm.argtypes = [ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32), ct.c_int]
        cm.restype = None
        cm(au, bu, ct.c_int(n))
        cm_bits = list(au)
        if cm_bits != std_bits:
            raise ValueError("cmodel 与标准 C 参考不一致")
        return cm_bits


def verify_and_measure(work: Path, impl: tuple, n: int, out_bank: int,
                       out_offset: int, standard: list[int]) -> dict:
    label, core, dtype, prefix, heavy_count, medm_count, tpu_count, port_p, wa_di, wd_di, required_routes = impl
    alu_count = checker_lib.alu_count_from_cores(heavy_count, medm_count)
    errors: list[str] = []

    dsw_words = read_hex_words(work / "run/in" / f"{prefix}dsw_iram_init.hex")[:14]
    route_bits = 0
    for idx, word in enumerate(dsw_words):
        route_bits |= (word & 0xFFFFFFFF) << (32 * idx)
    all_routes = set(required_routes) | {(24 + 3 * port_p, wa_di), (25 + 3 * port_p, wd_di)}
    for do_idx, src_di in all_routes:
        if ((route_bits >> (6 * do_idx)) & 0x3F) != src_di + 1:
            errors.append(f"{label}: DSW DO{do_idx} 未连接至要求的 DI{src_di}")

    uctl_start, uctl_end = read_uctl_window(work, prefix)
    wa_beats = read_dsw_beats(work / "run/out" / f"{prefix}dsw_di{wa_di}.log", through_cycle=uctl_end)
    wd_beats = read_dsw_beats(work / "run/out" / f"{prefix}dsw_di{wd_di}.log", through_cycle=uctl_end)

    expected_addrs = [(1 << (10 + out_bank)) | (out_offset + i) for i in range(n)]
    extra_beats = max(0, len(wd_beats) - n) + max(0, len(wa_beats) - n)
    missing_beats = max(0, n - len(wd_beats)) + max(0, n - len(wa_beats))
    if len(wa_beats) != n or len(wd_beats) != n:
        errors.append(f"{label}: 写地址/写数据笔数应各为 {n}，实际为 {len(wa_beats)}/{len(wd_beats)}")

    mismatches = 0
    paired_len = min(n, len(wa_beats), len(wd_beats))
    for i in range(paired_len):
        wa_cyc, addr = wa_beats[i]
        wd_cyc, val = wd_beats[i]
        if wa_cyc != wd_cyc:
            errors.append(f"{label}: 第 {i} 笔 MWA({wa_cyc}) 与 MWD({wd_cyc}) 未同拍配对")
        if addr != expected_addrs[i]:
            errors.append(f"{label}: 第 {i} 笔写地址 0x{addr:08x} != 期望 0x{expected_addrs[i]:08x}")
        if val != standard[i]:
            mismatches += 1
            if mismatches <= 8:
                errors.append(f"{label}: 第 {i} 项数值不匹配 0x{val:08x} != 期望 0x{standard[i]:08x}")

    passed = (not errors) and mismatches == 0 and extra_beats == 0 and missing_beats == 0
    input_num = n
    e2e_end = wd_beats[-1][0] if (passed and wd_beats) else None
    e2e_delay = (e2e_end - uctl_start) if e2e_end is not None else None
    e2e_tp = (e2e_delay / input_num) if e2e_delay is not None else None
    net_tp = (((wd_beats[-1][0] - wd_beats[0][0]) / (len(wd_beats) - 1))
              if (passed and len(wd_beats) > 1) else (1.0 if passed and len(wd_beats) == 1 else None))

    cmp_n = min(n, len(wd_beats))
    max_abs_err = max(
        (abs(struct.unpack("<f", struct.pack("<I", wd_beats[i][1]))[0] -
             struct.unpack("<f", struct.pack("<I", standard[i]))[0])
         for i in range(cmp_n)),
        default=0.0,
    )
    max_ulp_err = max((fp32_ulp_diff(wd_beats[i][1], standard[i]) for i in range(cmp_n)), default=0)
    return {
        "label": label, "core": core, "dtype": dtype, "pass": passed,
        "heavy_count": heavy_count, "medm_count": medm_count, "tpu_count": tpu_count,
        "alu_count": alu_count, "input_num": input_num, "net_throughput": net_tp,
        "e2e_start": uctl_start, "e2e_end": e2e_end, "e2e_delay": e2e_delay,
        "e2e_throughput": e2e_tp, "bit_match": paired_len - mismatches,
        "bit_mismatch": mismatches, "extra_beats": extra_beats,
        "missing_beats": missing_beats, "max_abs_err_vs_standard": max_abs_err,
        "max_ulp_vs_standard": max_ulp_err, "errors": errors,
    }


def fmt_metric(val: float | None, unit: str) -> str:
    return f"{val:.4g} {unit}" if val is not None else "N/A"


def print_and_save(work: Path, mode_desc: str, rows: list[dict]) -> bool:
    lines: list[str] = [
        f"{CASE_NAME} 检查报告",
        f"root           : {work}",
        f"运行身份       : {mode_desc}",
    ]
    for row in rows:
        alu_text = checker_lib.format_alu_count(row["heavy_count"], row["medm_count"], row.get("tpu_count", 0))
        per_alu_text = checker_lib.format_per_alu_ii(row["net_throughput"], row["alu_count"], "cyc/result")
        lines.extend([
            "",
            f"=== PERFORMANCE ({row['label']}) ===",
            f"core           : {row['core']}",
            f"dtype          : {row['dtype']}",
            f"alu count      : {alu_text}",
            f"input num      : {row['input_num']} (本例原始输入工作量分母)",
            f"net throughput : {fmt_metric(row['net_throughput'], 'cyc/result')}",
            f"per-alu ii     : {per_alu_text}",
            f"e2e start      : {row['e2e_start']} (本UPT UCTL首条指令周期)",
            f"e2e end        : {row['e2e_end'] if row['e2e_end'] is not None else 'N/A'} (末笔业务写MWA/MWD握手完成周期)",
            f"e2e delay      : {row['e2e_delay'] if row['e2e_delay'] is not None else 'N/A'} cycles",
            f"e2e throughput : {fmt_metric(row['e2e_throughput'], 'cyc/input')} (e2e delay / input num)",
            f"标准C最大绝对差: {row['max_abs_err_vs_standard']:.9g} (max_ulp={row['max_ulp_vs_standard']})",
        ])
        for err in row["errors"]:
            lines.append(f"  ERROR: {err}")

    all_pass = bool(rows) and all(r["pass"] for r in rows)
    lines.extend([
        "",
        "=== SUMMARY ===",
        f"bit_match      : {sum(r['bit_match'] for r in rows)}",
        f"bit_mismatch   : {sum(r['bit_mismatch'] for r in rows)}",
        f"extra_beats    : {sum(r['extra_beats'] for r in rows)}",
        f"missing_beats  : {sum(r['missing_beats'] for r in rows)}",
        f"RESULT         : {'PASS' if all_pass else 'FAIL'}",
    ])
    report_text = "\n".join(lines) + "\n"
    print(report_text, end="")
    (work / "check_report.txt").write_text(report_text, encoding="utf-8")
    return all_pass


def resolve_work_and_log(run_dir: Path | None) -> tuple[Path, Path, str]:
    if run_dir is not None:
        work = run_dir.resolve()
        sim_log = next((p for p in (work / "simulation.log", work / "run/out/run_sim.log")
                        if p.is_file()), work / "run/out/run_sim.log")
        return work, sim_log, "指定目录检查（保留该目录原有运行身份，未重新仿真）"
    put_log = os.environ.get("PUT_CASE_LOG")
    if put_log:
        log_path = Path(put_log).resolve()
        for parent in (log_path.parent, *log_path.parents):
            if (parent / "run" / "in").is_dir() and (parent / "run" / "out").is_dir():
                return parent, log_path, f"公共流程本次产物（优先绑定 PUT_CASE_LOG={log_path}）"
    repo_root = find_repo_root()
    return repo_root, (repo_root / "run/out/run_sim.log").resolve(), "工作区默认运行目录本次产物"


def main() -> int:
    args = parse_args()
    work, sim_log, mode_desc = resolve_work_and_log(args.run_dir)
    n, out_bank, out_offset, in_b = read_artifacts(work, sim_log)
    standard_ref = run_independent_reference(in_b, n)
    rows = [verify_and_measure(work, impl, n, out_bank, out_offset, standard_ref)
            for impl in IMPLEMENTATIONS]
    passed = print_and_save(work, mode_desc, rows)
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}")
        print("=== SUMMARY ===")
        print("RESULT         : FAIL")
        raise SystemExit(1)
