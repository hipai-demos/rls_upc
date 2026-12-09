#!/usr/bin/env python3
"""ah01 FP32 检查；无参数时检查公共流程的本次输出，--run 独立运行。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：按 L1 无参数接口读取实际 UDM 输入并生成独立参考，保存本次公共运行产物。
修订 2026-11-03：以 bank2 写回后实际回读为结果，检查完整写事务；旧发送端记录不能重标为通过。
修订 2026-11-03：公共预编译模型不导出 DO35，回读地址观察 UPU1.tx1/DI3，并核对实际装配路由。
修订 2026-11-03：按 2.x 分离检查与统计，统一性能字段，逐一核对计算间隔，DI1 数量只计一次。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
修订 2026-11-04：同次独立检查 Heavy/UPT0、Medm/UPT1 与 Full/UPT2；完整汇总三套业务输出。
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import ctypes as ct
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
try:
    from release_bitmatch import checker_report_path
except ImportError:
    checker_report_path = lambda p: p
import random
import re
import shutil
import struct
import subprocess
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())

SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
CASE = "ah01_ew_add"
CASE_DESCRIPTION = "FP32 加法"
EXTRA_ROUTES = ((0, 20), (1, 21), (26, 0))
OUTPUT_BASE = 0x00001000  # UNICAST bank2，偏移0
WRITEBACK_PROFILE = "udm_write_only_v2"
STREAM_LOGS = {
    "compute_tx": "dsw_di1.log",
    "write_address": "dsw_di2.log",  # UPU1.tx0，实际镜像核对其到 p1.mwa 的路由。
    "write_data": "dsw_di1.log",  # UPU0.tx1，实际镜像核对其到 p1.mwd 的路由。
}


def inspect_output(work: Path, specs: list[dict], targets: list[list[int]],
                   read_beats, *, extra_routes: tuple = (), prefix: str = "") -> dict:
    """检查本用例的 UDM 写路由、地址、数据、数量及握手相位。"""
    work = Path(work)
    if not specs or len(specs) != len(targets):
        raise ValueError("输出布局与独立参考组数不符")
    if any(len(target) != spec["count"]
           for spec, target in zip(specs, targets)):
        raise ValueError("输出布局与独立参考项数不符")
    errors, counts = [], {}
    route_words = [int(x, 16) for x in (work / f"run/in/{prefix}dsw_iram_init.hex").read_text(
        encoding="utf-8").split()][:14]
    route = 0
    if len(route_words) != 14:
        errors.append("DSW 静态路由镜像不足14字")
    for i, word in enumerate(route_words):
        if word >> 63 or (word >> 37) & 31 or ((word >> 32) & 31) != 0x10 + i:
            errors.append(f"DSW 配置字[{i}]格式不符")
        route |= (word & 0xffffffff) << (32 * i)

    def require_route(output, source_di):
        if (route >> (6 * output)) & 63 != source_di + 1:
            errors.append(f"DO{output}未连接要求的 DI{source_di}")

    observed = {}
    obligations = {}

    def stream(di, count):
        if di not in observed:
            observed[di] = read_beats(work / f"run/out/{prefix}dsw_di{di}.log")
        if di in obligations and obligations[di] != count:
            errors.append(f"同一 DI{di} 被要求不同事务数量")
        obligations[di] = count
        return observed[di]

    groups, ordered, write_cycles, data_cycles = [], [], [], []
    required = sum(len(target) for target in targets)
    cursor = 0
    for k, (spec, target) in enumerate(zip(specs, targets)):
        count, bank = spec["count"], spec["bank"]
        base = 1 << (10 + bank)
        addresses = [base | i for i in range(count)]
        wa = stream(spec["address_di"], count)
        wd = stream(spec["data_di"], count)
        require_route(24 + 3 * spec["port"], spec["address_di"])
        require_route(25 + 3 * spec["port"], spec["data_di"])
        counts[f"output{k}/write_address"] = len(wa)
        counts[f"output{k}/write_data"] = len(wd)
        write_cycles.extend(c for c, _ in wa + wd)
        data_cycles.extend(c for c, _ in wd)
        if len(wa) != count or len(wd) != count:
            errors.append(f"输出{k}写地址/数据应各{count}项，实际{len(wa)}/{len(wd)}")
        for i, (_, address) in enumerate(wa):
            if i >= count or address != addresses[i]:
                errors.append(f"输出{k}写地址[{i}]不符：0x{address:08x}")
        for i, (cycle, value) in enumerate(wd):
            phase = 0
            if i < len(wa) and cycle != wa[i][0] + phase:
                errors.append(f"输出{k}写地址/数据[{i}]相位不符：{wa[i][0]}/{cycle}，要求数据偏移{phase}")
            if i < len(target) and value != target[i]:
                errors.append(f"输出{k}写数据[{i}]与独立参考不符")

        group = wd
        groups.append(group)
        indices = spec.get("indices", list(range(cursor, cursor + len(target))))
        for j, beat in enumerate(group):
            index = indices[j] if j < len(indices) else required + k * (count + 1) + j
            ordered.append((index, beat))
        cursor += len(target)

    for output, source in extra_routes:
        require_route(output, source)
    ordered.sort(key=lambda item: item[0])
    # 同一 DI 兼作计算 TX 和写数据，或被多处引用，只统计一次额外/缺失拍。
    extra = sum(max(0, len(observed[di]) - count) for di, count in obligations.items())
    missing = sum(max(0, count - len(observed[di])) for di, count in obligations.items())
    return {
        "pass": not errors, "errors": errors, "counts": counts,
        "extra_beats": extra, "missing_beats": missing,
        "write_observation": "DSW DI valid/ready + actual assembled UDM MWA/MWD route",
        "output_layout": [{key: value for key, value in spec.items()
                           if key not in ("addresses", "indices")} for spec in specs],
        "writeback_verified": not errors,
        "write_first_cycle": min(write_cycles) if write_cycles else None,
        "write_last_cycle": max(write_cycles) if write_cycles else None,
        "write_data_first_cycle": min(data_cycles) if data_cycles else None,
        "write_data_last_cycle": max(data_cycles) if data_cycles else None,
        "mean_cycles_per_write_output": ((max(data_cycles) - min(data_cycles)) / (len(data_cycles) - 1)
                                         if len(data_cycles) > 1 else None),
        "write_groups": groups, "write_stream": [beat for _, beat in ordered],
    }


def read_parameters(work: Path) -> int:
    parameters = read_hex(work / "run/out/ah01_parameters.txt")
    if len(parameters) != 5 or not 1 <= parameters[0] <= 512 or parameters[1:] != [0, 1, 2, 0]:
        raise ValueError(f"ah01 本次装配参数不符：{parameters}")
    return parameters[0]


def read_inputs(work: Path, info: dict) -> tuple[list[int], list[int]]:
    n = read_parameters(work)
    if info.get("case") != CASE or info.get("writeback_profile") != WRITEBACK_PROFILE:
        raise ValueError("运行身份不符：当前入口检查仅业务写回版本，旧记录保留原身份")
    if info.get("n") != n or info.get("output_bank") != 2 or info.get("output_offset") != 0:
        raise ValueError("运行记录与本次装配规模/输出布局不符")
    a = read_hex(work / "run/in/udm_mb0_init.hex")
    b = read_hex(work / "run/in/udm_mb1_init.hex")
    if len(a) != 1024 or len(b) != 1024:
        raise ValueError("本次 UDM bank0/1 镜像长度应为 1024")
    return a[:n], b[:n]


def save_case_sources(work: Path) -> None:
    case_dir = Path(__file__).resolve().parent
    for name in (f"{CASE}.v", f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}_check.py"):
        if (case_dir / name).is_file(): shutil.copy2(case_dir / name, work / name)


def u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32(x: int) -> float:
    return struct.unpack("<f", struct.pack("<I", x))[0]


def write_hex(path: Path, data: list[int]) -> None:
    path.write_text("".join(f"{v:08x}\n" for v in data), encoding="utf-8")


def read_hex(path: Path) -> list[int]:
    return [int(x, 16) for x in path.read_text(encoding="utf-8").split()]


def command(argv: list[str], cwd: Path, log: Path) -> None:
    with log.open("w", encoding="utf-8") as out:
        out.write("+ " + " ".join(map(str, argv)) + "\n")
        out.flush()
        result = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                timeout=120)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def inputs(n: int, distribution: str, seed: int) -> tuple[list[int], list[int]]:
    if distribution == "regular":
        a = [u32((i % 17 - 8) * 0.25) for i in range(n)]
        b = [u32((i % 11 - 5) * 0.125) for i in range(n)]
    else:
        rng = random.Random(seed)
        a = [u32(rng.uniform(-8, 8)) for _ in range(n)]
        b = [u32(rng.uniform(-4, 4)) for _ in range(n)]
    return a, b


def reference(model: Path, work: Path, a: list[int], b: list[int],
              n: int) -> tuple[list[int], list[int]]:
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要 cbb_alul_ops_r0p4")
    case_dir = Path(__file__).resolve().parent
    so = work / "reference.so"
    command(["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC",
             "-fno-fast-math", "-ffp-contract=off", "-DAIHOT_NO_MAIN",
             "-I", str(model / "include"), str(case_dir / f"{CASE}.c"),
             str(case_dir / f"{CASE}_cmodel.c"),
             *[str(model / "src" / src) for src in SOURCES], "-lm", "-o", str(so)],
            work, work / "reference-build.log")
    lib = ct.CDLL(str(so))
    words = ct.c_uint32 * len(a)
    aa, bb = words(*a), words(*b)
    count = n
    yy = (ct.c_uint32 * count)()
    model_fn = lib.ew_add_fp32_cmodel
    model_fn.argtypes = [ct.POINTER(ct.c_uint32)] * 3 + [ct.c_int]
    model_fn.restype = None
    model_fn(aa, bb, yy, n)
    expected = list(yy)
    standard_fn = lib.ew_add_fp32
    floats = ct.c_float * len(a)
    fa, fb = floats(*map(f32, a)), floats(*map(f32, b))
    fy = (ct.c_float * count)()
    standard_fn.restype = None
    standard_fn.argtypes = [ct.POINTER(ct.c_float)] * 3 + [ct.c_int]
    standard_fn(fa, fb, fy, n)
    standard = list(ct.cast(fy, ct.POINTER(ct.c_uint32 * count)).contents)
    write_hex(work / "run/out/cmodel.hex", expected)
    write_hex(work / "run/out/standard.hex", standard)
    return expected, standard


def simulate(work: Path, n: int, simulator: str, define_hw: list[str]) -> None:
    # 只复用公共 runner 的镜像名和尺寸；不调用其全局目录清空或硬件编译。
    spec = importlib.util.spec_from_file_location("run_sim", ROOT / "run/scripts/run_sim.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    # 用公共入口的宏打包和镜像命名规则，按显式参数选择相应模型。
    hw_args = ["-case", CASE, "-simulator", simulator]
    for name in define_hw:
        hw_args.extend(["-defineHW", name])
    args = mod.parse_args(hw_args)
    tag = mod.hw_artifact_tag(None, args.define_hw)
    if args.simulator == "verilator":
        sim_binary = mod.verilator_bin_path(args.top, tag)
        sim_command = [str(sim_binary)]
    else:
        sim_binary = mod.hw_vvp_path(args.top, tag)
        sim_command = [mod.resolve_ivl_tool("vvp"), str(sim_binary)]
    if not sim_binary.is_file():
        raise FileNotFoundError(f"所选仿真程序不存在：{sim_binary}；请显式选择已有的后端和硬件宏")
    if args.simulator == "verilator":
        if not mod.native_sim_binary(sim_binary):
            raise RuntimeError(f"仿真程序与当前操作系统不匹配：{sim_binary}")
    else:
        mod.check_vvp_host(sim_binary)
    in_dir = work / "run/in"
    for name in mod.HEX_NAMES:
        path = in_dir / name
        if not path.exists():
            path.write_text("0\n" * mod.HEX_DEPTH, encoding="utf-8")
    wrapper = work / "assemble.v"
    wrapper.write_text(
        'module UASM_run;\n'
        '`include "./hw/test/u2chip/u2chip_configure.v"\n'
        '`include "./hw/test/u2chip/u2chip_common.v"\n'
        '`include "./sw/design/uasm/UASM_lib.v"\n'
        f'`include "./app/aihot_fp32/{CASE}/{CASE}.v"\n'
        'endmodule\n', encoding="utf-8")
    binary = work / "uasm.vvp"
    command(["/usr/bin/iverilog", "-g2012", "-I", str(ROOT), f"-DAIHOT_N={n}",
             "-DAIHOT_EXTERNAL_INPUTS",
             "-s", "UASM_run", "-o", str(binary), str(wrapper)], work, work / "assemble-build.log")
    command(["/usr/bin/vvp", str(binary)], work, work / "assemble.log")
    command(sim_command, work, work / "simulation.log")


def beats(path: Path) -> list[tuple[int, int]]:
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if len(parts) != 4:
            raise ValueError(f"无效输出行：{line}")
        cycle, valid, data, ready = parts
        if valid == "1":
            if ready != "1":
                raise ValueError("本用例验收需要连续就绪，出现反压")
            cycle = int(cycle)
            if result and cycle <= result[-1][0]:
                raise ValueError(f"有效拍周期未严格递增：{path.name}，{cycle}")
            result.append((cycle, int(data, 16)))
    return result


def public_run(model: Path) -> tuple[Path, dict]:
    """公共入口已完成装配和仿真；这里只读取并保存本次产物。"""
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir() or not (public_root / "run/out").is_dir():
        public_root = ROOT
    n = read_parameters(public_root)
    log = Path(os.environ.get("PUT_CASE_LOG") or public_root / "run/out/run_sim.log").resolve()
    if not log.is_relative_to(public_root):
        raise ValueError(f"模型日志不属于本次运行目录：{log}")
    console = log.read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time", console, re.IGNORECASE):
        raise ValueError("本次模型未正常启动/结束或输入装载出错")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    work = ROOT / "run/compiler-ai/aihot" / CASE / stamp
    work.mkdir(parents=True, exist_ok=False)
    for relative in ("run/in", "run/out"):
        shutil.copytree(public_root / relative, work / relative,
                        ignore=shutil.ignore_patterns("*.vcd"))
    shutil.copy2(log, work / "simulation.log")
    save_case_sources(work)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": n, "entry": "public",
            "output_bank": 2, "output_offset": 0, "implementation_profile": "three_v1", "upt_count": 3, "heavy_count": 2,
            "input_source": "本次装配的 UDM bank0/1 镜像",
            "public_root": str(public_root), "public_log": str(log),
            "c_model_root": str(model), "model": "cbb_alul_ops_r0p4, RNE"}
    (work / "inputs.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    print(f"case artifacts : {work}")
    return work, info


def check_transactions(work: Path, target: list[int], streams: dict) -> dict:
    """按实际 DI、装配路由和 UDM 回读检查全部事务及完成条件。"""
    by_log = {log: streams[name] for name, log in STREAM_LOGS.items()}
    spec = {"count": len(target), "bank": 2, "port": 1, "address_di": 2, "data_di": 1}
    wb = inspect_output(work, [spec], [target], lambda path: by_log[path.name], extra_routes=EXTRA_ROUTES)
    console = (work / "simulation.log").read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time", console, re.IGNORECASE):
        wb["errors"].append("本次模型未正常启动/结束，或出现装载错误/运行上限")
    wb["pass"] = not wb["errors"]
    wb["writeback_verified"] = wb["pass"]
    return wb


def check_function(work: Path, target: list[int], streams: dict) -> dict:
    wb = check_transactions(work, target, streams)
    errors = wb["errors"]
    actual = streams["write_data"]
    mismatches = [(i, f"{expected:08x}", f"{value:08x}")
                  for i, (expected, (_, value)) in enumerate(zip(target, actual))
                  if expected != value]
    # compute_tx 和 write_data 是同一 DI1 观察口；额外/缺失拍按实际日志各计一次。
    return {"expected": len(target), "actual": len(actual), "mismatches": len(mismatches),
            "write_mismatches": mismatches,
            "bit_match": min(len(target), len(actual)) - len(mismatches),
            "extra_beats": wb["extra_beats"],
            "missing_beats": wb["missing_beats"],
            "stream_counts": {name: len(stream) for name, stream in streams.items()},
            "transaction_errors": errors,
            "writeback": {k: v for k, v in wb.items() if k not in ("write_stream", "write_groups")},
            "pass": not mismatches and len(actual) == len(target) and not errors}


def compute_performance(work: Path, info: dict, streams: dict, passed: bool) -> dict:
    uctl_log = work / "run/out/uctl_inst.log"
    start = next((int(line.split()[0]) for line in uctl_log.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.lstrip().startswith("#")), None) if uctl_log.is_file() else None
    tx = streams["compute_tx"]
    gaps = [right[0] - left[0] for left, right in zip(tx, tx[1:])]
    net = sum(gaps) / len(gaps) if passed and gaps else None
    fixed_ii = gaps[0] if passed and gaps and all(gap == gaps[0] for gap in gaps) else None
    actual = streams["write_data"]
    write_beats = streams["write_address"] + streams["write_data"]
    end = max(cycle for cycle, _ in write_beats) if passed and write_beats else None
    delay = end - start if start is not None and end is not None else None
    if delay is not None and delay < 0:
        raise ValueError("末项业务写事务周期早于 UCTL 首指令")
    heavy_count = info["heavy_count"]
    medm_count = info.get("medm_count", 0)
    alu_count = heavy_count + 2 * medm_count
    return {"upu_count": heavy_count + medm_count, "heavy_count": heavy_count, "medm_count": medm_count,
            "alu_count": alu_count, "input_num": info["n"],
            "first_output": actual[0][0] if actual else None,
            "last_output": actual[-1][0] if actual else None,
            "mean_cycles_per_output": net, "net_throughput": net,
            "per_alu_ii": net * alu_count if net is not None and alu_count > 0 else None,
            "compute_fixed_ii": fixed_ii, "compute_interval_count": len(gaps),
            "e2e_start_cycle": start, "e2e_end_cycle": end,
            "e2e_delay": delay, "e2e_throughput": delay / info["n"] if delay is not None else None}


def compare_standard(expected: list[int], standard: list[int], streams: dict) -> dict:
    actual = [value for _, value in streams["write_data"]]
    return {"max_abs_error_vs_standard": max((abs(f32(m) - f32(s))
                                              for m, s in zip(expected, standard)), default=0),
            "max_abs_write_error_vs_standard": max((abs(f32(v) - f32(s))
                                                       for v, s in zip(actual, standard)), default=0),
            "standard_bit_differences": sum(m != s for m, s in zip(expected, standard)),
            "upu_standard_bit_differences": sum(s != value for s, value in zip(standard, actual))}


def print_report(result: dict, work: Path, *, show_perf: bool = True) -> None:
    if "implementations" in result:
        print_three_report(result, work, show_perf)
        return
    print(f"{CASE}：{CASE_DESCRIPTION}，C 输出写入 UDM bank2（UPT0）")
    print(f"root           : {work}")
    print(f"运行方式       : {result['execution_mode']}")
    print(f"reference      : {result['reference']}")
    print("写入观察       : 地址 DI2、数据 DI1 有效且就绪；装配路由送 p1.MWA/MWD")
    print("完成条件       : 全部业务写事务接受；不生成额外结果回读")
    print(f"stream counts  : {result['stream_counts']}")
    for error in result["transaction_errors"][:8]:
        print(f"  {error}")
    for index, expected, actual in result["write_mismatches"][:8]:
        print(f"  write_data[{index}] exp=0x{expected} got=0x{actual}")
    print()
    print("=== NUMERICAL (cmodel / standard C) ===")
    print(f"model vs C bits: {result['standard_bit_differences']} differences")
    print(f"write vs C bits: {result['upu_standard_bit_differences']} differences")
    print(f"max abs error  : {result['max_abs_error_vs_standard']:.9g} (cmodel vs standard C)")
    print(f"write abs error: {result['max_abs_write_error_vs_standard']:.9g} (write vs standard C)")
    if show_perf:
        ii = result["compute_fixed_ii"]
        print(f"固定计算 II    : {ii if ii is not None else 'N/A'} "
              f"({result['compute_interval_count']} 个计算结果相邻间隔)")
        print()
        print("=== PERFORMANCE (Heavy / UPT0) ===")
        print("dtype          : fp32")
        print(f"alu count      : {result['alu_count']} ({result['heavy_count']} Heavy + {result['medm_count']} Medm; {result['upu_count']} UPU cores)")
        print("核型与分工     : Heavy UPU0 读取/FADD，Heavy UPU1 写地址")
        print(f"input num      : {result['input_num']} (本例原始输入工作量)")
        print(f"net throughput : {format_throughput(result['net_throughput'], 'cyc/result')} "
              "(业务写数据 DI1 的有效平均间隔)")
        print(f"per-alu ii     : {format_throughput(result.get('per_alu_ii'), 'alu*cyc/result')}")
        start, end, delay = result["e2e_start_cycle"], result["e2e_end_cycle"], result["e2e_delay"]
        print(f"e2e start      : {start if start is not None else 'N/A'} (UCTL 复位后首指令)")
        print(f"e2e end        : {end if end is not None else 'N/A'} (最后一笔业务写地址/数据被接受)")
        print(f"e2e delay      : {str(delay) + ' cycles' if delay is not None else 'N/A'}")
        print(f"e2e throughput : {format_throughput(result['e2e_throughput'], 'cyc/input')} "
              "(e2e delay / input num)")
    print()
    print("=== SUMMARY ===")
    print(f"bit_match     : {result['bit_match']}")
    print(f"bit_mismatch  : {result['mismatches']}")
    print(f"extra_beats   : {result['extra_beats']}")
    print(f"missing_beats : {result['missing_beats']}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")


def format_throughput(value: float | None, unit: str) -> str:
    return "N/A" if value is None else f"{value:.4g} {unit}"


def write_bitmatch_txt(work: Path, info: dict, result: dict, expected: list[int],
                       standard: list[int], streams: dict, summary: str) -> None:
    """保留每一路所有有效项，逐项同时给出写回、回读和独立参考。"""
    def hx(v):
        return "NA" if v is None else f"{v:08x}"
    def val(v):
        return "NA" if v is None else f"{f32(v):.9g}"
    def error(a, b):
        return "NA" if a is None or b is None else f"{abs(f32(a)-f32(b)):.9g}"
    def ulp(a, b):
        if a is None or b is None or (a & 0x7fffffff) > 0x7f800000 or (b & 0x7fffffff) > 0x7f800000:
            return "NA"
        if (a & 0x7fffffff) == 0 and (b & 0x7fffffff) == 0:
            return "0"
        oa = (~a & 0xffffffff) if a >> 31 else a | 0x80000000
        ob = (~b & 0xffffffff) if b >> 31 else b | 0x80000000
        return str(abs(oa-ob))
    rows = [summary.rstrip(), "", "CONFIGURATION",
            json.dumps(info, indent=2, ensure_ascii=False), "",
            "TRANSACTION ERRORS (all)", *result["transaction_errors"], "",
            "DETAIL (all valid beats of every stream; NA means absent)"]
    columns = ["index", "expected_address"]
    for name in STREAM_LOGS:
        columns += [name + "_cycle", name + "_hex"]
    columns += ["model_hex", "standard_hex", "target_match", "write_value", "standard_value",
                "abs_model_C", "abs_write_C", "ULP_model_C", "ULP_write_C"]
    rows.append("\t".join(columns))
    count = max([len(expected), len(standard), *[len(v) for v in streams.values()]])
    target = expected if result["reference"] == "cmodel" else standard
    for i in range(count):
        fields = [str(i), hx(OUTPUT_BASE + i) if i < len(target) else "NA"]
        for stream in streams.values():
            cycle, value = stream[i] if i < len(stream) else (None, None)
            fields += [str(cycle) if cycle is not None else "NA", hx(value)]
        model = expected[i] if i < len(expected) else None
        std = standard[i] if i < len(standard) else None
        got = streams["write_data"][i][1] if i < len(streams["write_data"]) else None
        status = "extra" if i >= len(target) else "missing" if got is None else "yes" if got == target[i] else "no"
        fields += [hx(model), hx(std), status, val(got), val(std), error(model, std),
                   error(got, std), ulp(model, std), ulp(got, std)]
        rows.append("\t".join(fields))
    report = "\n".join(rows) + "\n"
    (work / "bitmatch.txt").write_text(report, encoding="utf-8")
    checker_report_path(Path(__file__).with_name("bitmatch.txt")).write_text(report, encoding="utf-8")


def parse_arguments() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=f"{CASE} FP32 bitmatch",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("root", nargs="?", help="重放已有运行目录；省略则检查公共流程的本次输出")
    ap.add_argument("--run", action="store_true", help="在独立目录生成输入、装配、仿真并检查")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--c-model-root", type=Path,
                    default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT / "app" / "c_model",
                    help="C 模型目录；命令参数优先于 U2CHIP_CMODEL_ROOT，再取工作区默认目录")
    ap.add_argument("-simulator", "--simulator", choices=["iverilog", "verilator"],
                    default="iverilog", help="仿真后端，与 L1 默认一致")
    ap.add_argument("-defineHW", dest="define_hw", action="append", default=[],
                    help="硬件宏，可重复；WAVE_VCD_DISABLE 显式选择无波形镜像")
    ap.add_argument("--distribution", choices=["regular", "random"], default="regular",
                    help="输入分布")
    ap.add_argument("--seed", type=int, default=20261102, help="随机输入种子")
    ap.add_argument("--n", type=int, default=64, help="输入项数")
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel",
                    help="UPU 输出逐位比较的参考；同时报告模型与标准 C 的差异")
    ap.add_argument("--no-perf", action="store_true", help="省略性能明细输出")
    args = ap.parse_args()
    if args.run and args.root:
        ap.error("--run 创建新运行，不能同时指定历史重放目录")
    if args.run and not 1 <= args.n <= 512:
        ap.error("本例支持 n=1..512")
    return args


def prepare_run(args: argparse.Namespace, model: Path) -> tuple[Path, dict]:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    work = (args.run_dir or ROOT / "run/compiler-ai/aihot" / CASE / stamp).resolve()
    work.mkdir(parents=True, exist_ok=False)
    (work / "run/in").mkdir(parents=True)
    (work / "run/out").mkdir(parents=True)
    a, b = inputs(args.n, args.distribution, args.seed)
    write_hex(work / "run/in/a.hex", a)
    write_hex(work / "run/in/b.hex", b)
    write_hex(work / "run/in/udm_mb0_init.hex", a + [0] * (1024 - len(a)))
    write_hex(work / "run/in/udm_mb1_init.hex", b + [0] * (1024 - len(b)))
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": args.n,
            "output_bank": 2, "output_offset": 0, "implementation_profile": "three_v1", "upt_count": 3, "heavy_count": 2,
            "distribution": args.distribution, "seed": args.seed,
            "c_model_root": str(model), "model": "cbb_alul_ops_r0p4, RNE",
            "simulator": args.simulator, "define_hw": args.define_hw}
    (work / "inputs.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    save_case_sources(work)
    return work, info


def print_and_save(work: Path, info: dict, result: dict, expected: list[int],
                   standard: list[int], streams: dict, show_perf: bool) -> None:
    report = io.StringIO()
    with redirect_stdout(report):
        print_report(result, work, show_perf=show_perf)
    write_bitmatch_txt(work, info, result, expected, standard, streams, report.getvalue())
    if "implementations" in result:
        lines = ["", "MEDM / FULL DETAILS (all accepted UDM writes)",
                 "implementation\tindex\tcycle\tactual_hex\tcmodel_hex\tstandard_hex"]
        for item in result["implementations"][1:]:
            for row in item["rows"]:
                hx=lambda x: "NA" if x is None else f"{x:08x}"
                lines.append(f"{item['label']}\t{row['index']}\t{row['cycle']}\t{hx(row['actual'])}\t{hx(row['cmodel'])}\t{hx(row['standard'])}")
        suffix="\n".join(lines)+"\n"
        for report_path in (work/"bitmatch.txt",checker_report_path(Path(__file__).with_name("bitmatch.txt"))):
            with report_path.open("a",encoding="utf-8") as output:
                output.write(suffix)
    (work / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                 allow_nan=False) + "\n", encoding="utf-8")
    print(report.getvalue(), end="")


def save_failure(work: Path | None, error: Exception, *, save_run: bool) -> None:
    summary = (f"Run: {work}\nERROR: {error}\n\n=== SUMMARY ===\n"
               "bit_match     : N/A\nbit_mismatch  : N/A\nextra_beats   : N/A\n"
               "missing_beats : N/A\nRESULT        : FAIL\n")
    if save_run and work is not None and work.is_dir():
        (work / "bitmatch.txt").write_text(summary, encoding="utf-8")
        result = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "pass": False, "error": str(error),
                  "checker_source": str(Path(__file__).resolve())}
        (work / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    checker_report_path(Path(__file__).with_name("bitmatch.txt")).write_text(summary, encoding="utf-8")
    print(summary, end="")


def variant_specs(n: int) -> list[dict]:
    """每套完整实现独立分组；UPT2 以原始下标顺序拼接各路输出。"""
    number = int(CASE[2:4])
    if number == 1:
        medm = [dict(count=n, bank=2, port=2, address_di=10, data_di=9)]
    elif number == 2:
        medm = [dict(count=n, bank=4, port=4, address_di=10, data_di=9)]
    elif number == 3:
        medm = [dict(count=n, bank=4, port=4, address_di=12, data_di=11)]
    else:
        medm = [dict(count=n, bank=4, port=4, address_di=14, data_di=13)]
    lanes = 4 if number <= 2 else 2
    full = []
    for lane in range(lanes):
        start, end = n * lane // lanes, n * (lane + 1) // lanes
        if start == end:
            continue
        if number <= 2:
            address, data = 8 + 2 * lane, 1 + 2 * lane
        elif number == 3:
            address, data = 10 + 4 * lane, 3 + 4 * lane
        else:
            address, data = 1 + 4 * lane, 9 + 4 * lane
        full.append(dict(count=end-start, bank=8+lane, port=8+lane,
                         address_di=address, data_di=data, indices=list(range(start,end))))
    medm_u = (2, 2, 3, 4)[number - 1]
    full_u = 2 * len(full) if number <= 2 else 4 * len(full)
    return [
        dict(label="Medm / UPT1", prefix="upt1_", specs=medm,
             heavy_count=0, medm_count=medm_u, upu_count=medm_u, alu_count=2 * medm_u, lanes=1),
        dict(label="Full / UPT2", prefix="upt2_", specs=full,
             heavy_count=full_u // 2, medm_count=full_u // 2, upu_count=full_u,
             alu_count=full_u // 2 + full_u, lanes=len(full)),
    ]


def check_variants(work: Path, info: dict, expected: list[int], standard: list[int],
                   reference_name: str) -> list[dict]:
    target = expected if reference_name == "cmodel" else standard
    n, number = info["n"], int(CASE[2:4])
    lanes, banks = (4, 2) if number == 1 else (4, 1) if number == 2 else (2, 2) if number == 3 else (2, 3)
    for bank in range(2 if number <= 3 else 3):
        original = read_hex(work / f"run/in/udm_mb{bank}_init.hex")
        copied = read_hex(work / f"run/in/upt1_udm_mb{bank}_init.hex")
        if copied != original:
            raise ValueError(f"UPT1 bank{bank} 原始输入与 Heavy 不同")
    for lane in range(lanes):
        start, end = n*lane//lanes, n*(lane+1)//lanes
        for bank in range(banks):
            original = read_hex(work / f"run/in/udm_mb{bank}_init.hex")
            copied = read_hex(work / f"run/in/upt2_udm_mb{lane*banks+bank}_init.hex")
            if len(copied) != 1024 or copied[:end-start] != original[start:end]:
                raise ValueError(f"UPT2 第{lane}路 bank{bank} 原始输入下标不符")
    results = []
    for config in variant_specs(n):
        specs, prefix = config["specs"], config["prefix"]
        cursor, groups = 0, []
        for spec in specs:
            indices = spec.get("indices", list(range(cursor, cursor+spec["count"])))
            groups.append([target[i] for i in indices])
            cursor += spec["count"]
        wb = inspect_output(work, specs, groups, beats, prefix=prefix)
        actual = wb["write_stream"]
        mismatch = [(i, f"{e:08x}", f"{v:08x}")
                    for i, (e, (_,v)) in enumerate(zip(target,actual)) if e != v]
        passed = wb["pass"] and not mismatch and len(actual) == n
        uctl = work / f"run/out/{prefix}uctl_inst.log"
        start = next((int(s.split()[0]) for s in uctl.read_text().splitlines()
                      if s.strip() and not s.lstrip().startswith("#")),None) if uctl.is_file() else None
        end = wb["write_last_cycle"] if passed else None
        delay = end-start if end is not None and start is not None else None
        cycles = sorted(c for c,_ in actual)
        lane_ii = []
        for group in wb["write_groups"]:
            gaps = [b[0]-a[0] for a,b in zip(group,group[1:])]
            lane_ii.append(gaps[0] if gaps and len(set(gaps))==1 else None)
        net = ((cycles[-1]-cycles[0]+1)/len(cycles) if config["lanes"]>1 else
               (cycles[-1]-cycles[0])/(len(cycles)-1) if len(cycles)>1 else None) if passed and cycles else None
        result = dict(config, expected=n, actual=len(actual), pass_=passed,
                      bit_match=min(n,len(actual))-len(mismatch), mismatches=len(mismatch),
                      extra_beats=wb["extra_beats"], missing_beats=wb["missing_beats"],
                      transaction_errors=wb["errors"],write_mismatches=mismatch,
                      upu_count=config["upu_count"], heavy_count=config["heavy_count"],
                      medm_count=config["medm_count"], alu_count=config["alu_count"],
                      input_num=n, net_throughput=net,
                      per_alu_ii=net * config["alu_count"] if net is not None and config["alu_count"] > 0 else None,
                      lane_fixed_ii=lane_ii,e2e_start_cycle=start,e2e_end_cycle=end,
                      e2e_delay=delay,e2e_throughput=delay/n if delay is not None else None,
                      max_abs_write_error_vs_standard=max(
                          (abs(f32(v)-f32(s)) for (_,v),s in zip(actual,standard)),default=0),
                      upu_standard_bit_differences=sum(v!=s for (_,v),s in zip(actual,standard)),
                      rows=[dict(index=i,cycle=c,actual=v,cmodel=expected[i] if i<n else None,
                                 standard=standard[i] if i<n else None) for i,(c,v) in enumerate(actual)],
                      writeback={k:v for k,v in wb.items() if k not in ("write_stream","write_groups")})
        result["pass"] = result.pop("pass_")
        results.append(result)
    return results


def print_three_report(result: dict, work: Path, show_perf: bool) -> None:
    print(f"{CASE}：{CASE_DESCRIPTION}，Heavy/Medm/Full 三套完整 UDM 写回")
    print(f"root           : {work}")
    print(f"运行方式       : {result['execution_mode']}")
    print(f"reference      : {result['reference']}；标准 C 误差单独报告")
    for item in result["implementations"]:
        print()
        if show_perf:
            print(f"=== PERFORMANCE ({item['label']}) ===")
            print("dtype          : fp32")
            print(f"alu count      : {item['alu_count']} ({item['heavy_count']} Heavy + {item['medm_count']} Medm; {item['upu_count']} UPU cores)")
            if item["label"].startswith("Full"):
                count=item["upu_count"]//2
                print(f"核型与分工     : {count} Heavy + {count} Medm，{item['lanes']}路计算/访存")
            else:
                core="Medm" if item["label"].startswith("Medm") else "Heavy"
                print(f"核型与分工     : {core}核心数据流，核数包含地址辅助核")
            print(f"input num      : {item['input_num']} (本例原始输入工作量)")
            print(f"net throughput : {format_throughput(item['net_throughput'],'cyc/result')}")
            print(f"per-alu ii     : {format_throughput(item.get('per_alu_ii'),'alu*cyc/result')}")
            print("统计口径       : 单路为相邻有效结果平均间隔；并行路为有效写数据窗拍数/完整结果数")
            intervals=item.get("lane_fixed_ii",[item.get("compute_fixed_ii")])
            print("各路固定间隔   : "+", ".join(str(x) if x is not None else "N/A" for x in intervals))
            for field, key in (("e2e start","e2e_start_cycle"),("e2e end","e2e_end_cycle"),("e2e delay","e2e_delay")):
                value=item[key]
                endpoint = " (UCTL 复位后首指令)" if key=="e2e_start_cycle" else " (最后一笔业务写地址/数据被接受)" if key=="e2e_end_cycle" else " cycles"
                print(f"{field:15}: {value if value is not None else 'N/A'}{endpoint}")
            print(f"e2e throughput : {format_throughput(item['e2e_throughput'],'cyc/input')} (delay / input num)")
        print(f"bitmatch       : {item['bit_match']}/{item['expected']}；{'PASS' if item['pass'] else 'FAIL'}")
        print(f"标准 C 位差异  : {item['upu_standard_bit_differences']}")
        print(f"标准 C 最大误差: {item['max_abs_write_error_vs_standard']:.9g}")
        for error in item["transaction_errors"][:8]:
            print(f"  {error}")
    print("\n=== SUMMARY ===")
    for field, key in (("bit_match","bit_match"),("bit_mismatch","mismatches"),
                       ("extra_beats","extra_beats"),("missing_beats","missing_beats")):
        print(f"{field:14}: {result[key]}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")


def add_variants(work: Path, info: dict, result: dict, expected: list[int],
                 standard: list[int], reference_name: str) -> None:
    if info.get("implementation_profile") != "three_v1":
        return
    heavy = dict(result, label="Heavy / UPT0")
    variants = check_variants(work, info, expected, standard, reference_name)
    result["implementations"] = [heavy,*variants]
    for field in ("bit_match","mismatches","extra_beats","missing_beats"):
        result[field] = sum(item[field] for item in result["implementations"])
    result["transaction_errors"] = [f"{item['label']}: {err}"
                                    for item in result["implementations"] for err in item["transaction_errors"]]
    result["pass"] = all(item["pass"] for item in result["implementations"])


def main() -> int:
    args = parse_arguments()
    model = args.c_model_root.expanduser().resolve()
    replay = not args.run and bool(args.root or args.run_dir)
    work = None
    save_run = False
    try:
        # 只有显式 --run 才准备输入并启动装配/仿真；默认入口读取公共流程的本次产物。
        if args.run:
            work, info = prepare_run(args, model)
            save_run = True
            simulate(work, args.n, args.simulator, args.define_hw)
        elif replay:
            work = (args.run_dir or Path(args.root)).resolve()
            info = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
        else:
            work, info = public_run(model)
            save_run = True
        a, b = read_inputs(work, info)
        save_run = True
        streams = {name: beats(work / "run/out" / log) for name, log in STREAM_LOGS.items()}

        # 历史重放使用该运行已保存的独立参考，保留其原源码和模型身份。
        if replay:
            expected = read_hex(work / "run/out/cmodel.hex")
            standard = read_hex(work / "run/out/standard.hex")
        else:
            expected, standard = reference(model, work, a, b, info["n"])
        if len(expected) != info["n"] or len(standard) != info["n"]:
            raise ValueError("独立参考项数与本次规模不符")

        target = expected if args.reference == "cmodel" else standard
        result = check_function(work, target, streams)
        result.update(compute_performance(work, info, streams, result["pass"]))
        result.update(compare_standard(expected, standard, streams))
        result.update({"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "reference": args.reference,
                       "checker_source": str(Path(__file__).resolve()),
                       "write_address_log": STREAM_LOGS["write_address"], "write_data_log": STREAM_LOGS["write_data"],
                       "execution_mode": "历史重放：使用原运行输入、独立参考和日志，未重新仿真"
                                         if replay else "本次独立装配与仿真" if args.run
                                         else "检查公共流程的本次装配与仿真产物"})
        add_variants(work, info, result, expected, standard, args.reference)
        print_and_save(work, info, result, expected, standard, streams, not args.no_perf)
        return 0 if result["pass"] else 1
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        save_failure(work, error, save_run=save_run)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
