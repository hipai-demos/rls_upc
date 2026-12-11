#!/usr/bin/env python3
"""ah15_gemv FP32 运行与检查，模型源码根目录由参数或环境提供。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-12-10：核对交错 FFMA 的读址、写对与资源计费，保留旧运行重放。
修订 2026-11-05：默认规模调整为16行×16列，同步参考、镜像与全量检查。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-03：检查 UDM 写回和实际回读，所有事务观察均使用 DI；新路径尚未运行。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
修订 2026-11-05：net 按完整乘积数归一化，与端到端统计统一使用 cyc/product。
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import ctypes as ct
import datetime as dt
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import shutil
import tempfile

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
CASE = "ah15_gemv"
WRITEBACK_PROFILE = "udm_write_only_ffma"
LEGACY_PROFILE = "udm_write_only_v2"
ROWS = 16
COLS = 16
INPUTS = ROWS * COLS


def inspect_output(work: Path, specs: list[dict], targets: list[list[int]],
                   read_beats) -> dict:
    """检查本用例的 UDM 写路由、地址、数据、数量及握手相位。"""
    work = Path(work)
    if not specs or len(specs) != len(targets):
        raise ValueError("输出布局与独立参考组数不符")
    if any(len(target) != spec["count"]
           for spec, target in zip(specs, targets)):
        raise ValueError("输出布局与独立参考项数不符")
    errors, counts = [], {}
    route_words = [int(x, 16) for x in (work / "run/in/dsw_iram_init.hex").read_text(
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
            observed[di] = read_beats(work / f"run/out/dsw_di{di}.log")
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
        indices = list(range(cursor, cursor + len(target)))
        for j, beat in enumerate(group):
            index = indices[j] if j < len(indices) else required + k * (count + 1) + j
            ordered.append((index, beat))
        cursor += len(target)

    ordered.sort(key=lambda item: item[0])
    # 同一 DI 兼作计算 TX 和写数据，或被多处引用，只统计一次额外/缺失拍。
    extra = sum(max(0, len(observed[di]) - count) for di, count in obligations.items())
    missing = sum(max(0, count - len(observed[di])) for di, count in obligations.items())
    return {
        "pass": not errors, "errors": errors, "counts": counts,
        "extra_beats": extra, "missing_beats": missing,
        "write_observation": "DSW DI valid/ready + actual assembled UDM MWA/MWD route",
        "output_layout": [dict(spec) for spec in specs],
        "writeback_verified": not errors,
        "write_first_cycle": min(write_cycles) if write_cycles else None,
        "write_last_cycle": max(write_cycles) if write_cycles else None,
        "write_data_first_cycle": min(data_cycles) if data_cycles else None,
        "write_data_last_cycle": max(data_cycles) if data_cycles else None,
        "mean_cycles_per_write_output": ((max(data_cycles) - min(data_cycles)) / (len(data_cycles) - 1)
                                         if len(data_cycles) > 1 else None),
        "write_groups": groups, "write_stream": [beat for _, beat in ordered],
    }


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
        out.write("cwd: "+str(cwd)+"\n")
        out.write("+ " + " ".join(map(str, argv)) + "\n")
        out.flush()
        result = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                timeout=180)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def inputs(n: int, distribution: str, seed: int) -> tuple[list[int],list[int]]:
    if distribution == "basis":
        column = 11
        a = [u32((i // COLS * COLS + i % COLS + 1) / 64) for i in range(n)]
        a[:COLS] = [0] * COLS
        a[COLS:2 * COLS] = [u32(-1.5) if j == column else 0 for j in range(COLS)]
        return a, [u32(1.0) if j == column else 0 for j in range(COLS)]
    rng=random.Random(seed)
    a=[u32((i%17-8)*0.125) for i in range(INPUTS)] if distribution=="regular" else [u32(rng.uniform(-4,4)) for _ in range(INPUTS)]
    b=[u32((i%7-3)*0.125) for i in range(COLS)] if distribution=="regular" else [u32(rng.uniform(-2,2)) for _ in range(COLS)]
    return a,b

def reference(model: Path, work: Path, a: list[int], b: list[int],
              n: int) -> tuple[list[int], list[int]]:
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
    count = ROWS
    yy = (ct.c_uint32 * count)()
    model_fn = lib.gemv_fp32_cmodel
    model_fn.argtypes = [ct.POINTER(ct.c_uint32)] * 3 + [ct.c_int,ct.c_int]
    model_fn.restype = None
    model_fn(aa, bb, yy, ROWS, COLS)
    expected = list(yy)
    standard_fn = lib.gemv_fp32
    floats = ct.c_float * len(a)
    fa, fb = floats(*map(f32, a)), floats(*map(f32, b))
    fy = (ct.c_float * count)()
    standard_fn.restype = None
    standard_fn.argtypes = [ct.POINTER(ct.c_float)] * 3 + [ct.c_int,ct.c_int]
    standard_fn(fa, fb, fy, ROWS, COLS)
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
    if "WAVE_VCD_DISABLE" not in args.define_hw:
        command(sim_command,work,work/"simulation.log")
    else:
        # DrvFS逐周期日志较慢；只把本次临时输出放Linux目录，输入仍指向本run的原始hex。
        with tempfile.TemporaryDirectory(prefix="codex_"+CASE+"_",dir="/tmp") as temporary:
            sim_work=Path(temporary)
            (sim_work/"run").mkdir()
            (sim_work/"run/in").symlink_to(in_dir,target_is_directory=True)
            out_dir=sim_work/"run/out"
            out_dir.mkdir()
            try:
                command(sim_command,sim_work,work/"simulation.log")
            finally:
                for p in out_dir.iterdir():
                    if p.is_file() and (p.name.startswith("dsw_") or p.name in
                                        {"upu0_inst.log","upu1_inst.log","uctl_inst.log"}):
                        shutil.copyfile(p,work/"run/out"/p.name)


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
            result.append((int(cycle), int(data, 16)))
    return result


def check_input_and_write_ports(work: Path) -> list[str]:
    image_a = read_hex(work / "run/in/udm_mb0_init.hex")
    image_x = read_hex(work / "run/in/udm_mb1_init.hex")
    # Last five slots of the tail repeat row 15 to keep all feedback lanes valid.
    rows = (range(7), range(7, 14), (14, 15, 15, 15, 15, 15, 15))
    coordinates = [(i, j) for batch in rows for j in range(COLS) for i in batch]
    a_requests = beats(work / "run/out/dsw_di0.log")
    x_requests = beats(work / "run/out/dsw_di1.log")
    a_returns = beats(work / "run/out/dsw_di20.log")
    x_returns = beats(work / "run/out/dsw_di21.log")
    errors = []
    if [word for _, word in a_requests] != [0x400 + i * COLS + j for i, j in coordinates]:
        errors.append("MB0 实际读址与交错行/列日历不符")
    if x_requests != [(t, 0x800 + j) for (t, _), (_, j) in zip(a_requests, coordinates)]:
        errors.append("MB1 读址数量、列号或相位不符")
    if a_returns != [(t + 2, image_a[i * COLS + j]) for (t, _), (i, j) in zip(a_requests, coordinates)]:
        errors.append("MB0 真实读回数量、数值或相位不符")
    if x_returns != [(t + 2, image_x[j]) for (t, _), (_, j) in zip(x_requests, coordinates)]:
        errors.append("MB1 真实读回数量、数值或相位不符")
    for source, sink in ((3, 48), (2, 49)):
        if beats(work / f"run/out/dsw_di{source}.log") != beats(work / f"run/out/dsw_do{sink}.log"):
            errors.append(f"写事务 DI{source} 与实际写口 DO{sink} 不一致")
    route_words = read_hex(work / "run/in/dsw_iram_init.hex")[:14]
    route = sum((word & 0xffffffff) << (32*i) for i, word in enumerate(route_words))
    for port in range(16):
        if port != 8 and (route >> (6*(24+3*port))) & 63:
            errors.append(f"额外 UDM 写地址端口 {port} 被启用")
    return errors


def ulp_distance(a: int, b: int) -> int:
    if (a & 0x7fffffff) == (b & 0x7fffffff) == 0:
        return 0
    a_ordered = (~a & 0xffffffff) if a >> 31 else a | 0x80000000
    b_ordered = (~b & 0xffffffff) if b >> 31 else b | 0x80000000
    return abs(a_ordered - b_ordered)


def public_run(model: Path) -> tuple[Path, dict, list[int], list[int]]:
    """公共入口已完成装配和仿真；读取实际镜像，调用本用例独立 C/cmodel。"""
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir() or not (public_root / "run/out").is_dir():
        public_root = ROOT
    parameters = read_hex(public_root / "run/out/ah15_parameters.txt")
    if parameters != [INPUTS, 0, 2]:
        raise ValueError(f"ah15 本次装配参数不符：{parameters}")
    n = parameters[0]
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
    case_dir = Path(__file__).resolve().parent
    for name in (f"{CASE}.v", "ah15_gemv.c", "ah15_gemv_cmodel.c", f"{CASE}_check.py"):
        if (case_dir / name).is_file(): shutil.copy2(case_dir / name, work / name)
    images = {}
    for index in [0,1]:
        images[index] = read_hex(work / f"run/in/udm_mb{index}_init.hex")
        if len(images[index]) != 1024:
            raise ValueError(f"本次 UDM bank{index} 镜像长度应为 1024")
    a, b = images[0][:INPUTS], images[1][:COLS]
    write_hex(work / "run/in/a.hex", a)
    write_hex(work / "run/in/b.hex", b)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": n, "entry": "public",
            "rows": ROWS, "cols": COLS,
            "input_source": "本次装配的 UDM bank 镜像",
            "public_root": str(public_root), "public_log": str(log),
            "c_model_root": str(model), "model": "cbb_alul_ops_r0p4, RNE"}
    (work / "inputs.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    try:
        expected, standard = reference(model, work, a, b, n)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        report = f"Run: {work}\nRESULT: FAIL before output comparison\n{error}\n"
        (work / "bitmatch.txt").write_text(report, encoding="utf-8")
        Path(__file__).with_name("bitmatch.txt").write_text(report, encoding="utf-8")
        raise
    print(f"case artifacts : {work}")
    return work, info, expected, standard


def print_report(result: dict, work: Path, mismatches: list[tuple[int, str, str]],
                 *, show_perf: bool = True) -> None:
    print(f"{CASE}：FP32 16x16 GEMV（Heavy / UPT0）")
    print(f"root           : {work}")
    print(f"reference      : {result['reference']}")
    print("写入端点       : 业务写口地址/数据接受；不添加输出核验回读")
    print(f"writeback      : {result['writeback']['pass']} / {result['writeback']['counts']}")
    for error in result["writeback"]["errors"][:8]:
        print(f"  {error}")
    print()
    reference_name = "cmodel.hex" if result["reference"] == "cmodel" else "standard.hex"
    print(f"=== {result['reference']} vs UPU (Heavy / UPT0) ===")
    print(f"ref : {work / 'run/out' / reference_name} ({result['expected']} words)")
    data_di = result["writeback"]["output_layout"][0]["data_di"]
    print(f"log : {work / f'run/out/dsw_di{data_di}.log'} ({result['actual']} vld=1 beats)")
    print(f"compare_len : {min(result['expected'], result['actual'])}")
    print(f"bit_match   : {result['bit_match']}")
    print(f"bit_mismatch: {result['mismatches']}")
    print(f"extra_beats : {result['extra_beats']}")
    print(f"missing_beats: {result['missing_beats']}")
    for index, expected, actual in mismatches[:8]:
        print(f"  [{index}] exp=0x{expected} got=0x{actual}")
    print()
    print("=== NUMERICAL (cmodel / standard C) ===")
    print(f"model vs C bits: {result['standard_bit_differences']} differences")
    print(f"UPU vs C bits  : {result['upu_standard_bit_differences']} differences")
    print(f"max abs error  : {result['max_abs_error_vs_standard']:.9g} (cmodel vs standard C)")
    print(f"max ULP error  : {result['max_ulp_vs_standard']} (UPU vs standard C)")
    print()
    if show_perf:
        print("=== PERFORMANCE (Heavy / UPT0) ===")
        print("dtype          : fp32")
        count = result["alu_count"]
        roles = "2 Heavy + 1 Medm; 3 UPU cores" if count == 4 else "2 Heavy; 2 UPU cores"
        print(f"alu count      : {count} ({roles})")
        print("input num      : 256 products (16 outputs)")
        net = result["net_throughput"]
        print(f"net throughput : {net:.4g} cyc/product (write-data DI，按完整乘积数归一化)" if net is not None
              else "net throughput : N/A (need >=2 vld beats)")
        print(f"per-alu ii     : {net * count:.4g} alu*cyc/product" if net is not None
              else "per-alu ii     : N/A")
        start, end = result["e2e_start_cycle"], result["e2e_end_cycle"]
        print(f"e2e start      : cyc={start} (uctl first inst after reset)" if start is not None
              else "e2e start      : N/A")
        print(f"e2e end        : cyc={end} (last vld beat cyc={result['last_output']} 最后业务写事务接受)"
              if end is not None else "e2e end        : N/A")
        delay, throughput = result["e2e_delay"], result["e2e_throughput"]
        print(f"e2e delay      : {delay} cycles" if delay is not None else "e2e delay      : N/A")
        print(f"e2e throughput : {throughput:.4g} cyc/product (e2e_delay / input_num)"
              if throughput is not None else "e2e throughput : N/A")
        if throughput is not None:
            print(f"per-alu e2e    : {throughput * count:.4g} alu*cyc/product")
        print()
    print("=== SUMMARY ===")
    print(f"bit_match     : {result['bit_match']}")
    print(f"bit_mismatch  : {result['mismatches']}")
    print(f"extra_beats   : {result['extra_beats']}")
    print(f"missing_beats : {result['missing_beats']}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")



def write_bitmatch_txt(work: Path, info: dict, result: dict, expected: list[int],
                       standard: list[int], actual: list[tuple[int, int]], summary: str) -> None:
    """保留全部输出，不裁拍；逐项同时记录模型、UPU、标准 C 及误差。"""
    def value(bits: int | None) -> str:
        return "NA" if bits is None else f"{f32(bits):.9g}"

    def error(a: int | None, b: int | None) -> str:
        return "NA" if a is None or b is None else f"{abs(f32(a)-f32(b)):.9g}"

    def ulp(a: int | None, b: int | None) -> str:
        if a is None or b is None or (a & 0x7fffffff)>0x7f800000 or (b & 0x7fffffff)>0x7f800000:
            return "NA"
        return str(ulp_distance(a, b))

    rows=[summary.rstrip(), "", "CONFIGURATION", json.dumps(info,indent=2,ensure_ascii=False),
          "", "DETAIL (all valid output beats; hex words are binary32 bit patterns)",
          "index\tcycle\tmodel_hex\tupu_hex\tstandard_hex\ttarget_match\tmodel_value\tupu_value\tstandard_value\tabs_model_C\tabs_UPU_C\tULP_model_C\tULP_UPU_C"]
    count=max(len(expected),len(standard),len(actual))
    for i in range(count):
        model=expected[i] if i<len(expected) else None
        std=standard[i] if i<len(standard) else None
        got=actual[i][1] if i<len(actual) else None
        target=model if result["reference"]=="cmodel" else std
        status="extra" if target is None else "missing" if got is None else "yes" if got==target else "no"
        fields=[str(i),str(actual[i][0]) if i<len(actual) else "NA",
                f"{model:08x}" if model is not None else "NA",
                f"{got:08x}" if got is not None else "NA",
                f"{std:08x}" if std is not None else "NA",
                status,value(model),value(got),value(std),error(model,std),error(got,std),
                ulp(model,std),ulp(got,std)]
        rows.append("\t".join(fields))
    report_text="\n".join(rows)+"\n"
    (work/"bitmatch.txt").write_text(report_text,encoding="utf-8")
    Path(__file__).with_name("bitmatch.txt").write_text(report_text,encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=f"{CASE} FP32 bitmatch",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("root", nargs="?", help="重放已有运行目录；省略则检查公共流程的本次输出")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--c-model-root", type=Path,
                    default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT / "app" / "c_model",
                    help="C 模型目录；命令参数优先于 U2CHIP_CMODEL_ROOT，再取工作区默认目录")
    ap.add_argument("-simulator", "--simulator", choices=["iverilog", "verilator"],
                    default="iverilog", help="仿真后端，与 L1 默认一致")
    ap.add_argument("-defineHW", dest="define_hw", action="append", default=[],
                    help="硬件宏，可重复；WAVE_VCD_DISABLE 显式选择无波形镜像")
    ap.add_argument("--distribution", choices=["regular", "random", "basis"], default="regular",
                    help="输入分布")
    ap.add_argument("--seed", type=int, default=20261102, help="随机输入种子")
    ap.add_argument("--n", type=int, default=INPUTS, help="固定16x16矩阵")
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel",
                    help="UPU 输出逐位比较的参考；同时报告模型与标准 C 的差异")
    ap.add_argument("--no-perf", action="store_true", help="省略性能明细输出")
    args = ap.parse_args()
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要 cbb_alul_ops_r0p4")
    if args.run:
        if args.n!=INPUTS:
            ap.error("本轮固定m=16,k=16")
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
                "distribution": args.distribution, "seed": args.seed, "rows":ROWS,"cols":COLS,
                "sim_io":"Linux temporary log buffer when noVCD; canonical inputs linked; selected raw logs archived unchanged",
                "c_model_root": str(model), "model": "cbb_alul_ops_r0p4, RNE",
                "simulator": args.simulator, "define_hw": args.define_hw}
        (work / "inputs.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        try:
            expected, standard = reference(model, work, a, b, args.n)
            simulate(work, args.n, args.simulator, args.define_hw)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            report_text=("Run: "+str(work)+"\nRESULT: FAIL before output comparison\n"+
                         str(error)+"\n"+json.dumps(info,indent=2,ensure_ascii=False)+"\n")
            (work/"bitmatch.txt").write_text(report_text,encoding="utf-8")
            Path(__file__).with_name("bitmatch.txt").write_text(report_text,encoding="utf-8")
            raise
    elif args.root or args.run_dir:
        work = (args.run_dir or (Path(args.root) if args.root else ROOT)).resolve()
        info = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
        if info["case"] != CASE or (info.get("n"), info.get("rows"), info.get("cols")) != (INPUTS, ROWS, COLS):
            raise ValueError("运行目录的用例或规模不符；旧规模请使用原运行检查器")
        expected = read_hex(work / "run/out/cmodel.hex")
        standard = read_hex(work / "run/out/standard.hex")
        print("重放该目录保存的本次输入和参考，不代表重新验证当前源码。")
    else:
        work, info, expected, standard = public_run(model)
    profile = info.get("writeback_profile")
    if profile not in (WRITEBACK_PROFILE, LEGACY_PROFILE):
        raise ValueError("旧运行的输出/计时口径不同，请使用原归档检查器；当前入口仅检查业务写回")
    target = expected if args.reference == "cmodel" else standard
    alu_count = 4 if profile == LEGACY_PROFILE else 2
    address_di, data_di = (8, 3) if profile == LEGACY_PROFILE else (3, 2)
    output_spec = {"count": len(target), "bank": 4, "port": 8,
                   "address_di": address_di, "data_di": data_di}
    wb = inspect_output(work, [output_spec], [target], beats)
    if profile == WRITEBACK_PROFILE:
        wb["errors"].extend(check_input_and_write_ports(work))
        unit_roundoff = 2.0 ** -24
        rounding_steps = COLS + 1
        bound_factor = 2 * rounding_steps * unit_roundoff / (1 - rounding_steps * unit_roundoff)
        a = list(map(f32, read_hex(work / "run/in/a.hex")))
        x = list(map(f32, read_hex(work / "run/in/b.hex")))
        for i, (standard_bits, (_, actual_bits)) in enumerate(zip(standard, wb["write_stream"])):
            scale = math.fsum(abs(a[i * COLS + j] * x[j]) for j in range(COLS))
            error = abs(f32(standard_bits) - f32(actual_bits))
            if not error <= bound_factor * scale:
                wb["errors"].append(f"输出[{i}] 超过 FP32 点积舍入误差界")
        wb["pass"] = wb["writeback_verified"] = not wb["errors"]
    actual = wb["write_stream"]
    mismatches = [(i, f"{e:08x}", f"{v:08x}")
                  for i, (e, (_, v)) in enumerate(zip(target, actual)) if e != v]
    diffs = [abs(f32(m) - f32(s)) for m, s in zip(expected, standard)]
    uctl_log = work / "run/out/uctl_inst.log"
    start = next((int(line.split()[0]) for line in uctl_log.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.lstrip().startswith("#")), None) if uctl_log.is_file() else None
    end = wb["write_last_cycle"] if wb["pass"] and not mismatches and len(actual) == len(target) else None
    delay = end - start if start is not None and end is not None else None
    result = {"case": CASE, "writeback_profile": profile, "alu_count": alu_count,
              "reference": args.reference, "expected": len(target),
              "actual": len(actual), "mismatches": len(mismatches),
              "bit_match": min(len(target), len(actual)) - len(mismatches),
              "extra_beats": wb["extra_beats"],
              "missing_beats": wb["missing_beats"],
              "max_abs_error_vs_standard": max(diffs, default=0),
              "max_ulp_vs_standard": max((ulp_distance(s, value)
                                          for s, (_, value) in zip(standard, actual)), default=0),
              "standard_bit_differences": sum(m != s for m, s in zip(expected, standard)),
              "upu_standard_bit_differences": sum(s != value for s, (_, value) in zip(standard, actual)),
              "first_output": wb["write_data_first_cycle"],
              "last_output": wb["write_data_last_cycle"],
              "mean_cycles_per_output": wb["mean_cycles_per_write_output"],
              "e2e_start_cycle": start, "e2e_end_cycle": end,
              "e2e_delay": delay, "e2e_throughput": delay / info["n"] if delay is not None and target else None,
              "writeback": {k: v for k, v in wb.items() if k not in ("write_stream", "write_groups")},
              "pass": not mismatches and len(actual) == len(target) and wb["pass"]}
    output_interval = result["mean_cycles_per_output"]
    result.update(input_num=info["n"], net_unit="cyc/product",
                  net_throughput=output_interval * len(target) / info["n"]
                  if output_interval is not None else None)
    report=io.StringIO()
    with redirect_stdout(report):
        print_report(result, work, mismatches, show_perf=not args.no_perf)
    print(report.getvalue(),end="")
    write_bitmatch_txt(work,info,result,expected,standard,actual,report.getvalue())
    (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}")
        print("RESULT        : FAIL")
        raise SystemExit(1)
