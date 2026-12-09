#!/usr/bin/env python3
"""ts131_s491 FP32 间接散存乘加结果与性能检查器。"""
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

CASE_NAME = "ts131_s491"
UDM_BANK_DEPTH = 1024
SENTINEL_WORD = 0x7FC00001

IMPLEMENTATIONS = (
    ("Heavy / UPT0", "Heavy", "fp32", "", 3, 0, 0, 4, 4, 3,
     ((0, 21), (1, 22), (29, 0), (2, 20), (3, 1), (26, 2), (4, 23), (35, 5), (36, 4), (37, 3))),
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
    parser.add_argument("--run-dir", type=Path, default=None)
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
        if vld == "1":
            if rdy != "1":
                raise ValueError(f"发现未就绪有效拍 (vld=1, rdy=0)：{path} @ cyc {cyc}")
            beats.append((cyc, int(data_tok, 16)))
    return beats


def read_uctl_window(work: Path, prefix: str) -> tuple[int, int]:
    uctl_log = work / "run/out" / f"{prefix}uctl_inst.log"
    cycles = [int(line.split()[0]) for line in checker_lib.read_text_clean(uctl_log).splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    return checker_lib.load_uctl_first_inst_cyc(uctl_log, default=cycles[0]), cycles[-1]


def check_sim_console_log(sim_log: Path, work: Path) -> None:
    console = sim_log.read_text(encoding="utf-8", errors="replace")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console:
        raise ValueError(f"仿真未完整正常起止：{sim_log}")
    if re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
                 console, re.IGNORECASE):
        raise ValueError(f"仿真控制台日志包含错误或超时截断：{sim_log}")


def read_artifacts(work: Path, sim_log: Path):
    check_sim_console_log(sim_log, work)
    params = read_hex_words(work / "run/out" / f"{CASE_NAME}_parameters.txt")
    n, bank_b, bank_c, bank_d, bank_ip, out_bank = params
    in_b = read_hex_words(work / "run/in" / f"udm_mb{bank_b}_init.hex")[:n]
    in_c = read_hex_words(work / "run/in" / f"udm_mb{bank_c}_init.hex")[:n]
    in_d = read_hex_words(work / "run/in" / f"udm_mb{bank_d}_init.hex")[:n]
    in_ip = read_hex_words(work / "run/in" / f"udm_mb{bank_ip}_init.hex")[:n]
    out_init = read_hex_words(work / "run/in" / f"udm_mb{out_bank}_init.hex")
    if any(word != SENTINEL_WORD for word in out_init[:n]):
        raise ValueError("输出 bank 初始镜像已被预填非哨兵值")
    return n, out_bank, in_b, in_c, in_d, in_ip


def run_independent_reference(in_b, in_c, in_d, in_ip, n: int):
    # 逐项参考 (b[i] + c[i]*d[i]) 与独立 C 终态一致性双重校验
    case_dir = Path(__file__).resolve().parent
    c_src = case_dir / f"{CASE_NAME}.c"
    cm_src = case_dir / f"{CASE_NAME}_cmodel.c"
    cmodel_root = find_repo_root() / "app" / "c_model"
    cm_srcs = [str(cmodel_root / "src" / s) for s in ("alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c")]
    with tempfile.TemporaryDirectory(prefix=f"codex_{CASE_NAME}_ref_") as tmp:
        so_path = Path(tmp) / "ref.so"
        subprocess.run([
            "/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC",
            "-fno-fast-math", "-ffp-contract=off", "-DTSVC_NO_MAIN",
            "-I", str(cmodel_root / "include"),
            str(c_src), str(cm_src), *cm_srcs, "-lm", "-o", str(so_path),
        ], check=True)
        lib = ct.CDLL(str(so_path))
        f32_arr = ct.c_float * n
        u32_arr = ct.c_uint32 * n
        i32_arr = ct.c_int * n
        af = f32_arr(*(struct.unpack("<f", struct.pack("<I", SENTINEL_WORD))[0] for _ in range(n)))
        bf = f32_arr(*(struct.unpack("<f", struct.pack("<I", x))[0] for x in in_b))
        cf = f32_arr(*(struct.unpack("<f", struct.pack("<I", x))[0] for x in in_c))
        df = f32_arr(*(struct.unpack("<f", struct.pack("<I", x))[0] for x in in_d))
        ipf = i32_arr(*in_ip)
        fn = lib.ts131_s491_fp32
        fn.argtypes = [ct.POINTER(ct.c_float), ct.POINTER(ct.c_float), ct.POINTER(ct.c_float),
                       ct.POINTER(ct.c_float), ct.POINTER(ct.c_int), ct.c_int]
        fn.restype = ct.c_float
        fn(af, bf, cf, df, ipf, ct.c_int(n))
        std_a = [struct.unpack("<I", struct.pack("<f", v))[0] for v in af]

        au = u32_arr(*([SENTINEL_WORD] * n))
        bu, cu, du = u32_arr(*in_b), u32_arr(*in_c), u32_arr(*in_d)
        cm = lib.ts131_s491_fp32_cmodel
        cm.argtypes = [ct.POINTER(ct.c_uint32)] * 4 + [ct.POINTER(ct.c_int), ct.c_int]
        cm.restype = None
        cm(au, bu, cu, du, ipf, ct.c_int(n))
        final_a = list(au)
        if final_a != std_a:
            raise ValueError("cmodel 与标准 C 参考不一致")

        # 同步逐项计算每笔散存期望值（严格按 RNE mul 后 add）
        per_beat = []
        for i in range(n):
            prod = struct.unpack("<f", struct.pack("<f", cf[i] * df[i]))[0]
            val = struct.unpack("<I", struct.pack("<f", bf[i] + prod))[0]
            per_beat.append(val)
        return per_beat, final_a


def verify_and_measure(work: Path, impl: tuple, n: int, out_bank: int,
                       in_ip: list[int], per_beat: list[int], final_a: list[int]) -> dict:
    label, core, dtype, prefix, heavy_count, medm_count, tpu_count, port_p, wa_di, wd_di, required_routes = impl
    alu_count = checker_lib.alu_count_from_cores(heavy_count, medm_count)
    errors: list[str] = []

    dsw_words = read_hex_words(work / "run/in" / f"{prefix}dsw_iram_init.hex")[:14]
    route_bits = 0
    for idx, word in enumerate(dsw_words):
        route_bits |= (word & 0xFFFFFFFF) << (32 * idx)
    for do_idx, src_di in required_routes:
        if ((route_bits >> (6 * do_idx)) & 0x3F) != src_di + 1:
            errors.append(f"{label}: DSW DO{do_idx} 未连接至要求的 DI{src_di}")

    uctl_start, uctl_end = read_uctl_window(work, prefix)
    wa_beats = read_dsw_beats(work / "run/out" / f"{prefix}dsw_di{wa_di}.log", through_cycle=uctl_end)
    wd_beats = read_dsw_beats(work / "run/out" / f"{prefix}dsw_di{wd_di}.log", through_cycle=uctl_end)

    expected_addrs = [(1 << (10 + out_bank)) | in_ip[i] for i in range(n)]
    extra_beats = max(0, len(wd_beats) - n) + max(0, len(wa_beats) - n)
    missing_beats = max(0, n - len(wd_beats)) + max(0, n - len(wa_beats))
    if len(wa_beats) != n or len(wd_beats) != n:
        errors.append(f"{label}: 写地址/写数据笔数应各为 {n}，实际为 {len(wa_beats)}/{len(wd_beats)}")

    mismatches = 0
    paired_len = min(n, len(wa_beats), len(wd_beats))
    sim_a = [SENTINEL_WORD] * n
    for i in range(paired_len):
        wa_cyc, addr = wa_beats[i]
        wd_cyc, val = wd_beats[i]
        if wa_cyc != wd_cyc:
            errors.append(f"{label}: 第 {i} 笔 MWA({wa_cyc}) 与 MWD({wd_cyc}) 未同拍配对")
        if addr != expected_addrs[i]:
            errors.append(f"{label}: 第 {i} 笔写地址 0x{addr:08x} != 期望 0x{expected_addrs[i]:08x}")
        else:
            sim_a[in_ip[i]] = val
        if val != per_beat[i]:
            mismatches += 1
            if mismatches <= 8:
                errors.append(f"{label}: 第 {i} 项数值不匹配 0x{val:08x} != 期望 0x{per_beat[i]:08x}")

    if not errors and sim_a != final_a:
        errors.append(f"{label}: 散存终态数组与独立标准 C 不一致")

    passed = (not errors) and mismatches == 0 and extra_beats == 0 and missing_beats == 0
    e2e_end = wd_beats[-1][0] if (passed and wd_beats) else None
    e2e_delay = (e2e_end - uctl_start) if e2e_end is not None else None
    e2e_tp = (e2e_delay / n) if e2e_delay is not None else None
    net_tp = (((wd_beats[-1][0] - wd_beats[0][0]) / (len(wd_beats) - 1))
              if (passed and len(wd_beats) > 1) else (1.0 if passed and len(wd_beats) == 1 else None))
    return {
        "label": label, "core": core, "dtype": dtype, "pass": passed,
        "heavy_count": heavy_count, "medm_count": medm_count, "tpu_count": tpu_count,
        "alu_count": alu_count, "input_num": n, "net_throughput": net_tp,
        "e2e_start": uctl_start, "e2e_end": e2e_end, "e2e_delay": e2e_delay,
        "e2e_throughput": e2e_tp, "bit_match": paired_len - mismatches,
        "bit_mismatch": mismatches, "extra_beats": extra_beats,
        "missing_beats": missing_beats, "errors": errors,
    }


def fmt_metric(val: float | None, unit: str) -> str:
    return f"{val:.4g} {unit}" if val is not None else "N/A"


def print_and_save(work: Path, mode_desc: str, rows: list[dict]) -> bool:
    lines = [f"{CASE_NAME} 检查报告", f"root           : {work}", f"运行身份       : {mode_desc}"]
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
        ])
        for err in row["errors"][:10]:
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
        return work, sim_log, "指定目录检查"
    put_log = os.environ.get("PUT_CASE_LOG")
    if put_log:
        log_path = Path(put_log).resolve()
        for parent in (log_path.parent, *log_path.parents):
            if (parent / "run" / "in").is_dir() and (parent / "run" / "out").is_dir():
                return parent, log_path, f"公共流程本次产物（PUT_CASE_LOG={log_path}）"
    repo_root = find_repo_root()
    return repo_root, (repo_root / "run/out/run_sim.log").resolve(), "工作区默认运行目录本次产物"


def main() -> int:
    args = parse_args()
    work, sim_log, mode_desc = resolve_work_and_log(args.run_dir)
    n, out_bank, in_b, in_c, in_d, in_ip = read_artifacts(work, sim_log)
    per_beat, final_a = run_independent_reference(in_b, in_c, in_d, in_ip, n)
    rows = [verify_and_measure(work, impl, n, out_bank, in_ip, per_beat, final_a)
            for impl in IMPLEMENTATIONS]
    return 0 if print_and_save(work, mode_desc, rows) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}")
        print("=== SUMMARY ===")
        print("RESULT         : FAIL")
        raise SystemExit(1)
