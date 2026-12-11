#!/usr/bin/env python3
"""ah08_rmsnorm FP32 运行与检查，模型源码根目录由参数或环境提供。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-12-10：默认核验单 UPT 七行 FFMA 及两级缩放，旧双 UPT 结果仍可重放。
修订 2026-11-05：默认规模调整为16行×16列，同步参考、镜像与全量检查。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-06：记录Medm顺序累加部署及独立运行实际源码，保留历史运行的原资源身份。
修订 2026-11-06：按完整波形核对的固定路由延迟区分写源端握手与晚1拍的UDM接受。
修订 2026-11-06：检查行间流水的连续原始输入与7拍接受，net保留原结果流口径。
修订 2026-11-09：保留UPT0的II7方案，新增UPT1八行交错II1；分别检查全部业务写回和资源。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-03：检查 UDM 写回和实际回读，所有事务观察均使用 DI；新路径尚未运行。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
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
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
CASE = "ah08_rmsnorm"
WRITEBACK_PROFILE = "udm_rmsnorm_ffma_seven_rows"
LEGACY_PROFILE = "udm_dual_rmsnorm_seven_core_v4"
ROWS = 16
COLS = 16
INPUTS = ROWS * COLS
IMPLEMENTATION = "Heavy + Medm / UPT0"
RESOURCE_DESCRIPTION = "1 Heavy 发读写地址，1 Medm 执行平方累加、系数和两级乘法"
SCHEDULE_PROFILE = "seven_rows_ffma"


def inspect_output(work: Path, specs: list[dict], targets: list[list[int]],
                   read_beats, *, accept_cycle_offset: int = 0, prefix: str = "") -> dict:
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
        write_cycles.extend(c + accept_cycle_offset for c, _ in wa + wd)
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
        "write_accept_cycle_offset": accept_cycle_offset,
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
        out.write("+ " + " ".join(map(str, argv)) + "\n")
        out.flush()
        result = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                timeout=300)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def inputs(n: int, distribution: str, seed: int) -> tuple[list[int],list[int]]:
    if distribution == "alignment":
        a = [u32(float(1 << ((i // COLS) % 4))) for i in range(n)]
        b = [u32(float(k - 4) / 4) for k in range(COLS)]
        b[0], b[1] = u32(0.0), u32(-1.0)
        a[7 * COLS:8 * COLS] = [0] * COLS
        return a, b
    rng=random.Random(seed)
    a=[u32((i%17-8)*0.125) for i in range(n)] if distribution=="regular" else [u32(rng.uniform(-8,8)) for _ in range(n)]
    b=[u32(1.0+(i%5)*0.125) for i in range(COLS)] if distribution=="regular" else [u32(rng.uniform(-2,2)) for _ in range(COLS)]
    if distribution=="regular":
        a[7*COLS:8*COLS]=[0]*COLS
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
    count = n
    yy = (ct.c_uint32 * count)()
    model_fn = lib.rmsnorm_fp32_cmodel_interleaved
    model_fn.argtypes = [ct.POINTER(ct.c_uint32)] * 3 + [ct.c_int,ct.c_int,ct.c_uint32]
    model_fn.restype = None
    model_fn(aa, bb, yy, ROWS, COLS, u32(1e-6))
    expected = list(yy)
    standard_fn = lib.rmsnorm_fp32
    floats = ct.c_float * len(a)
    fa, fb = floats(*map(f32, a)), floats(*map(f32, b))
    fy = (ct.c_float * count)()
    standard_fn.restype = None
    standard_fn.argtypes = [ct.POINTER(ct.c_float)] * 3 + [ct.c_int,ct.c_int,ct.c_float]
    standard_fn(fa, fb, fy, ROWS, COLS, 1e-6)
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
    if "WAVE_VCD_DISABLE" in args.define_hw:
        with tempfile.TemporaryDirectory(prefix="codex_ah08_") as tmp:
            sim_work = Path(tmp)
            (sim_work / "run").mkdir()
            (sim_work / "run/in").symlink_to(in_dir, target_is_directory=True)
            out_dir = sim_work / "run/out"
            out_dir.mkdir()
            command(sim_command, sim_work, work / "simulation.log")
            for name in ("dsw_di0.log", "dsw_di1.log", "dsw_di9.log", "dsw_di22.log", "dsw_di23.log",
                         "dsw_do32.log", "dsw_do48.log", "dsw_do49.log", "uctl_inst.log"):
                shutil.copy2(out_dir / name, work / "run/out" / name)
    else:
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
            result.append((int(cycle), int(data, 16)))
    return result


def inspect_input(work: Path, *, require_ii7: bool) -> dict:
    """只统计bank0原始x的返回，bank2重读和gamma不重复计入256项工作量。"""
    path = work / "run/out/dsw_di20.log"
    if not path.is_file() and not require_ii7:
        return {"pass": True, "errors": [], "count": None, "mean_interval": None}
    stream = beats(path)
    original = read_hex(work / "run/in/a.hex")
    gaps = [b[0] - a[0] for a, b in zip(stream, stream[1:])]
    errors = []
    if [value for _, value in stream] != original:
        errors.append("bank0原始x接受的数值、数量或顺序不符")
    if require_ii7 and (len(stream) != INPUTS or set(gaps) != {7}):
        errors.append("行间流水要求全部256项原始x保持固定7拍接受")
    return {"pass": not errors, "errors": errors, "count": len(stream),
            "first": stream[0][0] if stream else None,
            "last": stream[-1][0] if stream else None,
            "intervals": sorted(set(gaps)),
            "mean_interval": sum(gaps) / len(gaps) if gaps else None}


def inspect_interleave(work: Path) -> dict:
    """八行交错只重排独立行；逐项核对原始读取、有序部分和、行末写入及系数数量。"""
    source = read_hex(work / "run/in/a.hex")
    permutation = [(1 << 10) + (batch * 8 + row) * COLS + column
                   for batch in range(2) for column in range(COLS) for row in range(8)]
    errors = []
    for bank in (0, 2, 3):
        if read_hex(work / f"run/in/upt1_udm_mb{bank}_init.hex") != read_hex(
                work / f"run/in/udm_mb{bank}_init.hex"):
            errors.append(f"UPT1原始bank{bank}镜像与UPT0不一致")
    table = read_hex(work / "run/in/upt1_udm_mb5_init.hex")
    if len(table) != 1024 or table[:INPUTS] != permutation or any(table[INPUTS:]):
        errors.append("UPT1控制表应只包含按八行交错排列的原始x地址")
    def stream(di):
        return beats(work / f"run/out/upt1_dsw_di{di}.log")
    requests, raw, squares = stream(2), stream(20), stream(1)
    order = [((address & 1023)) for address in permutation]
    gaps = [b[0] - a[0] for a, b in zip(raw, raw[1:])]
    if [v for _, v in requests] != permutation:
        errors.append("UPT1原始x读地址数量或八行交错顺序不符")
    if [v for _, v in raw] != [source[i] for i in order] or set(gaps) != {1}:
        errors.append("UPT1应连续接受256项真实原始x，固定II=1")
    expected_squares = [u32(f32(source[i]) * f32(source[i])) for i in order]
    if [v for _, v in squares] != expected_squares:
        errors.append("UPT1平方流应恰好256项，不得重复尾项")
    sums, partials = [u32(0.0)] * ROWS, [[], []]
    for index, square in zip(order, expected_squares):
        row = index // COLS
        sums[row] = u32(f32(sums[row]) + f32(square))
        partials[row % 2].append(sums[row])
    route = 0
    for i, word in enumerate(read_hex(work / "run/in/upt1_dsw_iram_init.hex")[:14]):
        route |= (word & 0xffffffff) << (32 * i)
    for output, di in ((0,20),(1,20),(2,21),(10,1),(12,1),(14,32),
                       (5,15),(54,10),(55,11),(57,12),(58,13),(62,14)):
        if (route >> (6 * output)) & 63 != di + 1:
            errors.append(f"UPT1 DO{output}未连接DI{di}")
    row_writes = []
    for lane, (adi, ddi) in enumerate(((10,11),(12,13))):
        wa, wd = stream(adi), stream(ddi)
        if [v for _, v in wd] != partials[lane]:
            errors.append(f"UPT1累加核{5+lane}的128项有序部分和不符")
        if [v for _, v in wa] != [(1 << 17) + 2 * i + lane for i in range(8)]:
            errors.append(f"UPT1累加核{5+lane}的8项行末写地址不符")
        by_cycle = dict(wd)
        for i, (cycle, _) in enumerate(wa[:8]):
            if by_cycle.get(cycle) != sums[2 * i + lane]:
                errors.append(f"UPT1第{2*i+lane}行平方和写地址与最终数据未同拍配对")
        row_writes.extend(wa)
    reads, returned, coefficients = stream(14), stream(32), stream(15)
    if [v for _, v in reads] != [(1 << 17) + row for row in range(ROWS)]:
        errors.append("UPT1行和读取地址应按原始16行顺序")
    if [v for _, v in returned] != sums:
        errors.append("UPT1读取的16个行和与有序归约不一致")
    coefficient_gaps = [b[0] - a[0] for a, b in zip(coefficients, coefficients[1:])]
    if len(coefficients) != ROWS or set(coefficient_gaps) != {54}:
        errors.append("UPT1应产生16个行系数，行间隔54拍")
    return {"pass": not errors, "errors": errors, "count": len(raw),
            "first": raw[0][0] if raw else None, "last": raw[-1][0] if raw else None,
            "intervals": sorted(set(gaps)), "mean_interval": sum(gaps)/len(gaps) if gaps else None,
            "square_count": len(squares), "partial_counts": [len(stream(11)),len(stream(13))],
            "row_sum_writes": len(row_writes), "coefficient_count": len(coefficients),
            "coefficient_interval": sorted(set(coefficient_gaps))}


def inspect_parallel(work: Path) -> dict:
    banks = {i: read_hex(work / f"run/in/udm_mb{i}_init.hex") for i in (0, 2, 3, 4)}
    requests = beats(work / "run/out/dsw_di0.log")
    returns = beats(work / "run/out/dsw_di22.log")
    gamma = beats(work / "run/out/dsw_di23.log")
    batches = (range(7), range(7, 14), (14, 15, 15, 15, 15, 15, 15))
    addresses = []
    for index, rows in enumerate(batches):
        addresses.extend(0x400 | (r * COLS + c) for c in range(COLS) for r in rows)
        active = range(index * 7, min(ROWS, (index + 1) * 7))
        addresses.extend(0x0c003000 | (r * COLS + c) for r in active for c in range(COLS))
    errors = []
    if [addr for _, addr in requests] != addresses:
        errors.append("实际 MB0 与 MB2/3 读址不符")
    expected_returns = [(t + 2, banks[2 if addr >> 26 else 0][addr & 1023]) for t, addr in requests]
    if returns != expected_returns:
        errors.append("实际 X 返回与 UDM 地址/数据不符")
    if gamma != [(t + 2, banks[3][addr & 1023]) for t, addr in requests if addr >> 26]:
        errors.append("实际 gamma 返回与 UDM 地址/数据不符")
    for source, dest in ((1, 48), (9, 49)):
        if beats(work / f"run/out/dsw_di{source}.log") != beats(work / f"run/out/dsw_do{dest}.log"):
            errors.append(f"业务写事务 DI{source} 与 DO{dest} 不一致")
    if banks[4] != [0x7fc00001] * 1024:
        errors.append("MB4 初始哨兵不符")
    route_words = read_hex(work / "run/in/dsw_iram_init.hex")[:14]
    route = sum((w & 0xffffffff) << (32*i) for i,w in enumerate(route_words))
    for port in range(16):
        if port != 8 and (route >> (6*(24+3*port))) & 63:
            errors.append(f"额外 UDM 写地址端口 {port} 被启用")
    first_pass = [t for t, addr in requests if not addr >> 26]
    gaps = sorted({b - a for a, b in zip(first_pass, first_pass[1:])})
    return {"pass": not errors, "errors": errors, "count": len(first_pass),
            "first": first_pass[0] if first_pass else None, "last": first_pass[-1] if first_pass else None,
            "intervals": gaps}


def ulp_distance(a: int, b: int) -> int:
    if (a & 0x7fffffff) == (b & 0x7fffffff) == 0:
        return 0
    oa = (~a & 0xffffffff) if a >> 31 else (a | 0x80000000)
    ob = (~b & 0xffffffff) if b >> 31 else (b | 0x80000000)
    return abs(oa - ob)


def inspect_implementation(work: Path, target: list[int], standard: list[int], upt: int, *, parallel: bool=False) -> dict:
    prefix = "" if upt == 0 else "upt1_"
    label = "Mixed / UPT0" if upt == 0 else "Interleave / UPT1"
    resources = "3 Heavy + 2 Medm，顺序归约、独立写地址" if upt==0 else "4 Heavy + 3 Medm，八行有序累加、独立系数，平方核复用最终写地址"
    address_di,data_di = (8 if upt==0 else 0),7
    heavy_n, medm_n = (3, 2) if upt == 0 else (4, 3)
    if parallel:
        label, resources = IMPLEMENTATION, RESOURCE_DESCRIPTION
        heavy_n,medm_n = 1,1
        address_di,data_di = 1,9
    wb = inspect_output(work, [dict(count=INPUTS,bank=4,port=8,address_di=address_di,data_di=data_di)],
                        [target], beats, accept_cycle_offset=1, prefix=prefix)
    incoming = inspect_parallel(work) if parallel else (inspect_input(work, require_ii7=True) if upt == 0 else inspect_interleave(work))
    actual = wb["write_stream"]
    mismatches = [(i,f"{e:08x}",f"{v:08x}")
                  for i,(e,(_,v)) in enumerate(zip(target,actual)) if e != v]
    uctl = work / f"run/out/{prefix}uctl_inst.log"
    start = next((int(line.split()[0]) for line in uctl.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.lstrip().startswith("#")), None)
    passed = wb["pass"] and incoming["pass"] and not mismatches and len(actual)==INPUTS
    if parallel and any(not math.isclose(f32(v),f32(s),rel_tol=3e-5,abs_tol=5e-5)
                        for s,(_,v) in zip(standard,actual)):
        wb["errors"].append("相对独立标准 C 的误差超出验收范围")
        passed=False
    end = wb["write_last_cycle"] if passed else None
    delay = end-start if start is not None and end is not None else None
    return {"name":label,"upt":upt,"resource_description":resources,"upu_count":heavy_n+medm_n,
            "heavy_count":heavy_n,"medm_count":medm_n,"data_di":data_di,
            "actual":len(actual),"bit_match":min(INPUTS,len(actual))-len(mismatches),
            "mismatches":len(mismatches),"mismatch_details":mismatches,
            "extra_beats":wb["extra_beats"],"missing_beats":wb["missing_beats"],
            "upu_standard_bit_differences":sum(v!=s for s,(_,v) in zip(standard,actual)),
            "max_ulp_vs_standard":max((ulp_distance(v,s) for s,(_,v) in zip(standard,actual)),default=0),
            "first_output":wb["write_data_first_cycle"],"last_output":wb["write_data_last_cycle"],
            "mean_cycles_per_output":wb["mean_cycles_per_write_output"],
            "e2e_start_cycle":start,"e2e_end_cycle":end,"e2e_delay":delay,
            "e2e_throughput":delay/INPUTS if delay is not None else None,
            "writeback":{k:v for k,v in wb.items() if k not in ("write_stream","write_groups")},
            "input_acceptance":incoming,"write_stream":actual,"pass":passed}


def public_run(model: Path) -> tuple[Path, dict, list[int], list[int]]:
    """公共入口已完成装配和仿真；读取实际镜像，调用本用例独立 C/cmodel。"""
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir() or not (public_root / "run/out").is_dir():
        public_root = ROOT
    parameters = read_hex(public_root / "run/out/ah08_parameters.txt")
    if parameters != [INPUTS,0,2,3,1]:
        raise ValueError(f"ah08 本次装配参数不符：{parameters}")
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
    for name in (f"{CASE}.v", f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}_check.py"):
        if (case_dir / name).is_file(): shutil.copy2(case_dir / name, work / name)
    images = {}
    for index in [0,2,3]:
        images[index] = read_hex(work / f"run/in/udm_mb{index}_init.hex")
        if len(images[index]) != 1024:
            raise ValueError(f"本次 UDM bank{index} 镜像长度应为 1024")
    a, b = images[0][:INPUTS], images[3][:COLS]
    if images[2][:INPUTS] != a or images[3] != b * (1024 // COLS):
        raise ValueError("RMSNorm 的原始输入或 gamma 副本不一致")
    write_hex(work / "run/in/a.hex", a)
    write_hex(work / "run/in/b.hex", b)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": n, "entry": "public",
            "implementation": IMPLEMENTATION, "resource_description": RESOURCE_DESCRIPTION,
            "write_accept_cycle_offset": 1,
            "schedule_profile": SCHEDULE_PROFILE, "upt_count": 1,
            "rows": ROWS, "cols": COLS, "eps_hex": "358637bd",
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


def print_report(result: dict, work: Path, mismatches: list[tuple[int,str,str]],
                 *, show_perf: bool = True) -> None:
    print(f"{CASE}：FP32 16x16 RMSNorm")
    print(f"root           : {work}")
    print(f"reference      : {result['reference']}")
    print("写入端点       : UDM最终业务写接受；连续就绪软件模型，源DI接受后1拍")
    print("输入工作量     : 每套256项原始x，其余读写流量纳入端到端时间")
    for impl in result["implementations"]:
        label,prefix=impl["name"],"" if impl["upt"]==0 else "upt1_"
        incoming=impl["input_acceptance"]
        print()
        print(f"=== {result['reference']} vs UPU ({label}) ===")
        print(f"ref : {work / 'run/out/cmodel.hex'} (256 words)")
        log_name = f"{prefix}dsw_di{impl['data_di']}.log"
        print(f"log : {work / 'run/out' / log_name} ({impl['actual']} vld=1 beats)")
        print(f"compare_len : {min(INPUTS,impl['actual'])}")
        print(f"bit_match   : {impl['bit_match']}")
        print(f"bit_mismatch: {impl['mismatches']}")
        print(f"extra_beats : {impl['extra_beats']}")
        print(f"missing_beats: {impl['missing_beats']}")
        print(f"writeback      : {impl['writeback']['pass']} / {impl['writeback']['counts']}")
        print(f"原始x接受      : {incoming['count']} items, cyc={incoming['first']}..{incoming['last']}, "
              f"intervals={incoming['intervals']} cyc/input (含应用时的批间间隔)")
        for error in (impl["writeback"]["errors"]+incoming["errors"])[:8]:
            print(f"  {error}")
        for index,e,g in impl["mismatch_details"][:8]:
            print(f"  [{index}] exp=0x{e} got=0x{g}")
        if show_perf:
            heavy_n, medm_n = impl["heavy_count"],impl["medm_count"]
            alu_n = heavy_n + 2 * medm_n
            print(f"=== PERFORMANCE ({label}) ===")
            print("dtype          : fp32")
            print(f"alu count      : {alu_n} ({heavy_n} Heavy + {medm_n} Medm; {impl['upu_count']} UPU cores)")
            print(f"核型与分工     : {impl['resource_description']}")
            print("input num      : 256")
            net=impl["mean_cycles_per_output"]
            print(f"net throughput : {net:.4g} cyc/input (最终写数据流)" if net is not None
                  else "net throughput : N/A")
            print(f"per-alu ii     : {net * alu_n:.4g} alu*cyc/input" if net is not None and alu_n > 0
                  else "per-alu ii     : N/A")
            print(f"e2e start      : cyc={impl['e2e_start_cycle']} (本UPT UCTL首指令)")
            print(f"e2e end        : cyc={impl['e2e_end_cycle']} (UDM业务写接受)")
            delay,tp=impl["e2e_delay"],impl["e2e_throughput"]
            print(f"e2e delay      : {delay} cycles" if delay is not None else "e2e delay      : N/A")
            print(f"e2e throughput : {tp:.4g} cyc/input" if tp is not None else "e2e throughput : N/A")
            if tp is not None:
                print(f"per-alu e2e    : {tp * alu_n:.4g} alu*cyc/input")
    print()
    print("=== NUMERICAL (cmodel / standard C) ===")
    print(f"model vs C bits: {result['standard_bit_differences']} differences")
    print(f"UPU vs C bits  : {result['upu_standard_bit_differences']} differences")
    print(f"max abs error  : {result['max_abs_error_vs_standard']:.9g} (cmodel vs standard C)")
    print(f"max ULP error  : {max(x['max_ulp_vs_standard'] for x in result['implementations'])} (UPU vs standard C)")
    print()
    print("=== SUMMARY ===")
    for key in ("bit_match","mismatches","extra_beats","missing_beats"):
        print(f"{'bit_mismatch' if key=='mismatches' else key:14}: {result[key]}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")



def write_bitmatch_txt(work: Path, info: dict, result: dict, expected: list[int],
                       standard: list[int], streams: list[list[tuple[int,int]]], summary: str) -> None:
    """两UPT分别记录全部输出，缺失或额外输出不会错移到另一套结果。"""
    def value(bits):
        return "NA" if bits is None else f"{f32(bits):.9g}"
    def hx(bits):
        return "NA" if bits is None else f"{bits:08x}"
    def error(a,b):
        return "NA" if a is None or b is None else f"{abs(f32(a)-f32(b)):.9g}"
    def ulp(a,b):
        if a is None or b is None or (a & 0x7fffffff)>0x7f800000 or (b & 0x7fffffff)>0x7f800000:
            return "NA"
        if (a & 0x7fffffff)==0 and (b & 0x7fffffff)==0:return "0"
        oa=(~a & 0xffffffff) if a>>31 else (a | 0x80000000)
        ob=(~b & 0xffffffff) if b>>31 else (b | 0x80000000)
        return str(abs(oa-ob))
    rows=[summary.rstrip(),"","CONFIGURATION",json.dumps(info,indent=2,ensure_ascii=False),"",
          "upt\tlocal_index\tglobal_index\tcycle\tmodel_hex\tupu_hex\tstandard_hex\ttarget_match\tmodel_value\tupu_value\tstandard_value\tabs_model_C\tabs_UPU_C\tULP_model_C\tULP_UPU_C"]
    for upt,stream in enumerate(streams):
        for j in range(max(INPUTS,len(stream))):
            i=upt*INPUTS+j if j<INPUTS else None
            m=expected[i] if i is not None else None
            s=standard[i] if i is not None else None
            g=stream[j][1] if j<len(stream) else None
            target=m if result["reference"]=="cmodel" else s
            status="extra" if target is None else "missing" if g is None else "yes" if g==target else "no"
            rows.append("\t".join([str(upt),str(j),str(i) if i is not None else "NA",
                         str(stream[j][0]) if j<len(stream) else "NA",hx(m),hx(g),hx(s),status,
                         value(m),value(g),value(s),error(m,s),error(g,s),ulp(m,s),ulp(g,s)]))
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
    ap.add_argument("--distribution", choices=["regular", "random", "alignment"], default="regular",
                    help="输入分布")
    ap.add_argument("--seed", type=int, default=20261102, help="随机输入种子")
    ap.add_argument("--n", type=int, default=INPUTS, help="固定16x16输入")
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel",
                    help="UPU 输出逐位比较的参考；同时报告模型与标准 C 的差异")
    ap.add_argument("--no-perf", action="store_true", help="省略性能明细输出")
    args = ap.parse_args()
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要 cbb_alul_ops_r0p4")
    if args.run:
        if args.n!=INPUTS:
            ap.error("本轮固定16x16，n须为256")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work = (args.run_dir or ROOT / "run/compiler-ai/aihot" / CASE / stamp).resolve()
        work.mkdir(parents=True, exist_ok=False)
        (work / "run/in").mkdir(parents=True)
        (work / "run/out").mkdir(parents=True)
        case_dir = Path(__file__).resolve().parent
        for name in (f"{CASE}.v", f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}_check.py"):
            if (case_dir / name).is_file(): shutil.copy2(case_dir / name, work / name)
        a, b = inputs(args.n, args.distribution, args.seed)
        write_hex(work / "run/in/a.hex", a)
        write_hex(work / "run/in/b.hex", b)
        write_hex(work / "run/in/udm_mb0_init.hex", a + [0] * (1024 - len(a)))
        write_hex(work / "run/in/udm_mb2_init.hex", a + [0] * (1024 - len(a)))
        write_hex(work / "run/in/udm_mb3_init.hex", b*(1024//COLS))
        info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": args.n,
                "implementation": IMPLEMENTATION, "resource_description": RESOURCE_DESCRIPTION,
                "write_accept_cycle_offset": 1,
                "schedule_profile": SCHEDULE_PROFILE, "upt_count": 1,
                "distribution": args.distribution, "seed": args.seed, "rows":ROWS,"cols":COLS,"eps_hex":"358637bd",
                "c_model_root": str(model), "model": "cbb_alul_ops_r0p4, RNE, FFMA-native-RSQRT",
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
            raise ValueError("运行目录需要本用例的固定16x16规模")
        expected = read_hex(work / "run/out/cmodel.hex")
        standard = read_hex(work / "run/out/standard.hex")
        print("重放该目录保存的本次输入和参考，不代表重新验证当前源码。")
    else:
        work, info, expected, standard = public_run(model)
    profile=info.get("writeback_profile")
    if profile not in (WRITEBACK_PROFILE, LEGACY_PROFILE):
        raise ValueError("旧运行的输出/计时口径不同，请使用原归档检查器；当前入口仅检查业务写回")
    target = expected if args.reference == "cmodel" else standard
    parallel=profile==WRITEBACK_PROFILE
    upt_count=1 if parallel else 2
    if info.get("upt_count") != upt_count:
        raise ValueError("运行记录的 UPT 数量与装配版本不符")
    if parallel and read_hex(work / "run/out/ah08_parameters.txt") != [INPUTS,0,2,3,1]:
        raise ValueError("未装载本轮单 UPT FFMA 镜像")
    implementations = [inspect_implementation(work,target,standard,upt,parallel=parallel) for upt in range(upt_count)]
    streams = [impl["write_stream"] for impl in implementations]
    mismatches = [(upt*INPUTS+i,e,g)
                  for upt,impl in enumerate(implementations) for i,e,g in impl["mismatch_details"]]
    expected,standard = expected*upt_count,standard*upt_count
    diffs = [abs(f32(m)-f32(s)) for m,s in zip(expected,standard)]
    result = {"case":CASE,"writeback_profile":profile,"reference":args.reference,
              "expected":INPUTS*upt_count,"actual":sum(impl["actual"] for impl in implementations),
              "bit_match":sum(impl["bit_match"] for impl in implementations),
              "mismatches":sum(impl["mismatches"] for impl in implementations),
              "extra_beats":sum(impl["extra_beats"] for impl in implementations),
              "missing_beats":sum(impl["missing_beats"] for impl in implementations),
              "max_abs_error_vs_standard":max(diffs,default=0),
              "standard_bit_differences":sum(m!=s for m,s in zip(expected,standard)),
              "upu_standard_bit_differences":sum(impl["upu_standard_bit_differences"] for impl in implementations),
              "implementations":implementations,"pass":all(impl["pass"] for impl in implementations)}
    report=io.StringIO()
    with redirect_stdout(report):
        print_report(result,work,mismatches,show_perf=not args.no_perf)
    print(report.getvalue(),end="")
    write_bitmatch_txt(work,info,result,expected,standard,streams,report.getvalue())
    (work/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}")
        print("RESULT        : FAIL")
        raise SystemExit(1)
