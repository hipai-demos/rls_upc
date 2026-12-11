#!/usr/bin/env python3
"""ah07_cumsum FP32 运行与检查，模型源码根目录由参数或环境提供。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-03：检查 UDM 写回和实际回读，所有事务观察均使用 DI；新路径尚未运行。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
修订 2026-11-04：接入 Medm 原 FADD 的7拍反馈；核对原始输入流，吞吐按输入统计。
修订 2026-11-04：UPT0 Heavy与UPT1 Medm分别检查、统计，统一汇总；原C/cmodel保持。
修订 2026-11-04：增加UPT2七路原序前缀的真实DSW选择检查，三套独立计时和统一汇总。
修订 2026-11-05：UPT1/UPT2均为两核启动重叠版本，各N次FADD；旧布局仅用于原运行重放。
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
CASE = "ah07_cumsum"
WRITEBACK_PROFILE = "cumsum_8_chunk_single_upt"
STARTUP_LEGACY_PROFILE = "cumsum_startup_overlap_v1"
IMPLEMENTATION_COUNT = 3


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
        a = [u32((i % 17 - 8) * 0.125) for i in range(n)]
        b = [u32((i % 11 - 5) * 0.125) for i in range(n)]
    elif distribution in ("zero", "boundaries"):
        a = [0] * n
        b = [u32(3.0)] * n
        if distribution == "boundaries":
            length=max(1,n//8)
            for i, value in ((0,2.0),(1,-2.0),(length-1,1.0),(length,0.75),(2*length-1,-0.25),(n-1,-1.25)):
                a[i]=u32(value)
    else:
        rng = random.Random(seed)
        a = [u32(rng.uniform(-8, 8)) for _ in range(n)]
        b = [u32(rng.uniform(-4, 4)) for _ in range(n)]
    return a, b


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
    local=(ct.c_uint32 * n)()
    model_fn = lib.cumsum_fp32_cmodel_chunked
    model_fn.argtypes = [ct.POINTER(ct.c_uint32)] * 3 + [ct.c_int]
    model_fn.restype = None
    model_fn(aa, yy, local, n)
    expected = list(yy)
    standard_fn = lib.cumsum_fp32
    floats = ct.c_float * len(a)
    fa, fb = floats(*map(f32, a)), floats(*map(f32, b))
    fy = (ct.c_float * count)()
    standard_fn.restype = None
    standard_fn.argtypes = [ct.POINTER(ct.c_float)] * 2 + [ct.c_int]
    standard_fn(fa, fy, n)
    standard = list(ct.cast(fy, ct.POINTER(ct.c_uint32 * count)).contents)
    write_hex(work / "run/out/cmodel.hex", expected)
    write_hex(work / "run/out/local_ref.hex", list(local)[:8*(n//8) if n>=16 else 0])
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
        with tempfile.TemporaryDirectory(prefix="codex_ah07_") as tmp:
            sim=Path(tmp)
            (sim/"run").mkdir()
            (sim/"run/in").symlink_to(in_dir,target_is_directory=True)
            (sim/"run/out").mkdir()
            command(sim_command,sim,work/"simulation.log")
            for name in [*(f"dsw_di{i}.log" for i in (*range(16),20)),
                         "dsw_do48.log","dsw_do49.log","uctl_inst.log"]:
                shutil.copy2(sim/"run/out"/name,work/"run/out"/name)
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


def public_run(model: Path) -> tuple[Path, dict, list[int], list[int]]:
    """公共入口已完成装配和仿真；读取实际镜像，调用本用例独立 C/cmodel。"""
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir() or not (public_root / "run/out").is_dir():
        public_root = ROOT
    parameters = read_hex(public_root / "run/out/ah07_parameters.txt")
    if len(parameters) != 4 or not (3 <= parameters[0] <= 512) or parameters[1:] != [0,1,1]:
        raise ValueError(f"ah07 本次装配参数不符：{parameters}")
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
    for name in (f"{CASE}.v", "ah07_cumsum.c", "ah07_cumsum_cmodel.c", f"{CASE}_check.py"):
        if (case_dir / name).is_file(): shutil.copy2(case_dir / name, work / name)
    images = {}
    for index in [0,1]:
        images[index] = read_hex(work / f"run/in/udm_mb{index}_init.hex")
        if len(images[index]) != 1024:
            raise ValueError(f"本次 UDM bank{index} 镜像长度应为 1024")
    a, b = images[0][:n], images[1][:n]
    write_hex(work / "run/in/a.hex", a)
    write_hex(work / "run/in/b.hex", b)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": n, "entry": "public",

            "implementation_count": parameters[3],
            "input_source": "本次装配的各UPT原始输入镜像",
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


def implementation_layout(info: dict) -> list[dict]:
    profile = info["writeback_profile"]
    if profile == WRITEBACK_PROFILE:
        return [{"name": "Chunked", "upt": 0, "data_di": 2, "accept_offset": 1}]
    if profile == STARTUP_LEGACY_PROFILE:
        return [
            {"name": "Heavy", "upt": 0, "data_di": 1, "accept_offset": 1},
            {"name": "Medm", "upt": 1, "data_di": 9, "accept_offset": 1},
            {"name": "Medm", "upt": 2, "data_di": 9, "accept_offset": 1},
        ]
    if profile == "multi_upt_cumsum_v1":
        # 历史双/三方案保留原布局，旧178次方案不参与当前入口。
        layouts = [
            {"name": "Heavy", "upt": 0, "data_di": 1, "accept_offset": 1},
            {"name": "Medm", "upt": 1, "data_di": 9, "accept_offset": 1},
        ]
        if info.get("implementation_count", 2) == 3:
            layouts.append({"name": "Full", "upt": 2, "accept_offset": 1})
        return layouts
    if profile == "medm_fadd7_udm_write_v1":
        return [{"name": "Medm", "upt": 0, "data_di": 9, "accept_offset": 1}]
    if profile == "udm_write_only_v2":
        return [{"name": "Heavy", "upt": 0, "data_di": 1, "accept_offset": 0}]
    raise ValueError("运行版本不支持；请使用该目录保存的原检查器")


def log_prefix(impl: dict) -> str:
    return "" if impl["upt"] == 0 else f"upt{impl['upt']}_"


def full_channels(n: int) -> list[dict]:
    chunk = n // 4
    channels = []
    for core in range(1, 8):
        start = core-1 if core < 4 else min(n, 3+(core-4)*chunk)
        end = core if core < 4 else n if core == 7 else min(n, 3+(core-3)*chunk)
        channels.append({"core": core, "bank": core-1 if core < 5 else core,
                         "port": core-1, "start": start, "end": end,
                         "count": max(3, end), "read_di": 2*core,
                         "data_di": 2*core+1, "input_di": 19+core})
    return channels


def check_full_function(work: Path, impl: dict, target: list[int],
                        expected: list[int], standard: list[int], original: list[int]) -> dict:
    """仅重放旧multi_upt_cumsum_v1的178次资源对照，不用于当前启动重叠版本。"""
    import bisect
    prefix = "upt2_"
    out = work / "run/out"
    image = read_hex(work / "run/in/upt2_dsw_iram_init.hex")
    channels = full_channels(len(target))
    errors = []
    initial = 0
    for i, word in enumerate(image[:14]):
        if word >> 63 or (word >> 37) & 31 or ((word >> 32) & 31) != 0x10+i:
            errors.append(f"UPT2初始路由字[{i}]格式不符")
        initial |= (word & 0xffffffff) << (32*i)
    for channel in channels:
        for do, di in [(2*channel["core"], channel["input_di"]),
                       (26+3*channel["port"], channel["read_di"])]:
            if (initial >> (6*do)) & 63 != di+1:
                errors.append(f"UPT2 DO{do}初始输入路由不符")
    if (initial >> (6*48)) & 63 != 1:
        errors.append("UPT2写址未连接Heavy0.TX0")

    route = 0
    route_times, routes = [-1], [0]
    for line in (out / "upt2_dsw_inst.log").read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if len(parts) != 3:
            raise ValueError(f"DSW执行日志格式不符：{line}")
        cycle, pc, encoded = int(parts[0]), int(parts[1]), int(parts[2], 16)
        if pc >= len(image) or encoded != image[pc]:
            errors.append(f"DSW第{cycle}拍指令与本次镜像不符")
        if encoded >> 63:
            continue
        dst = (encoded >> 32) & 31
        if 0x10 <= dst < 0x1e:
            shift = 32*(dst-0x10)
            route = (route & ~(0xffffffff << shift)) | ((encoded & 0xffffffff) << shift)
            # 本模型中该拍执行寄存器指令，沿后路由与沿后DI共同形成写请求；
            # 逐项VCD核对sfr_do_9的更新拍及每笔p8写所选计算核。
            route_times.append(cycle)
            routes.append(route)
    def route_at(cycle):
        return routes[bisect.bisect_right(route_times, cycle)-1]

    source_words = {}
    first_input = {}
    source_checks = []
    internal_extra = internal_missing = 0
    for channel in channels:
        core, count, bank = channel["core"], channel["count"], channel["bank"]
        rd = beats(out / f"upt2_dsw_di{channel['read_di']}.log")
        values = beats(out / f"upt2_dsw_di{channel['input_di']}.log")
        data = beats(out / f"upt2_dsw_di{channel['data_di']}.log")
        raw = read_hex(work / f"run/in/upt2_udm_mb{bank}_init.hex")
        base = 1 << (10+bank)
        if len(raw) != 1024 or raw[:len(original)] != original:
            errors.append(f"UPT2核{core}输入副本不是共同原始位型")
        if [v for _, v in rd] != list(range(base, base+count)):
            errors.append(f"UPT2核{core}读址数量或顺序不符")
        if [v for _, v in values] != original[:count]:
            errors.append(f"UPT2核{core}返回数量、顺序或原值不符")
        if [v for _, v in data] != expected[:count]:
            errors.append(f"UPT2核{core}完整原序历史前缀不符")
        internal_extra += max(0, len(data)-count)
        internal_missing += max(0, count-len(data))
        source_words[channel["data_di"]] = dict(data)
        for i, (cycle, _) in enumerate(values):
            if i < len(original):
                first_input[i] = min(cycle, first_input.get(i, cycle))
        source_checks.append({**channel, "read_count": len(rd), "input_count": len(values),
                              "prefix_count": len(data)})
    if len(first_input) != len(original):
        errors.append("UPT2原始输入下标覆盖不完整")
    inputs = [(first_input[i], original[i]) for i in range(len(original)) if i in first_input]
    wa = beats(out / "upt2_dsw_di0.log")
    wd = []
    candidates = sorted({cycle for words in source_words.values() for cycle in words})
    for cycle in candidates:
        selected = ((route_at(cycle) >> (6*49)) & 63)-1
        if selected in source_words and cycle in source_words[selected]:
            wd.append((cycle, source_words[selected][cycle]))
    for i, (cycle, address) in enumerate(wa):
        if i >= len(target) or address != 0x4000+i:
            errors.append(f"UPT2最终写地址[{i}]不符")
        if i < len(wd) and cycle != wd[i][0]:
            errors.append(f"UPT2最终写对[{i}]相位不符")
        owner = next((c for c in channels if c["start"] <= i < c["end"]), None)
        selected = ((route_at(cycle) >> (6*49)) & 63)-1
        if owner is None or selected != owner["data_di"]:
            errors.append(f"UPT2最终写[{i}]未取负责区间的实际计算核")
        if (route_at(cycle) >> (6*48)) & 63 != 1:
            errors.append(f"UPT2第{cycle}拍写址路由被改动")
    if len(wa) != len(target) or len(wd) != len(target):
        errors.append(f"UPT2业务写应各{len(target)}项，实际{len(wa)}/{len(wd)}")
    mismatches = [(i, f"{a:08x}", f"{b:08x}")
                  for i, (a, (_, b)) in enumerate(zip(target, wd)) if a != b]
    return {
        "name": "Full", "upt": 2, "upu_count": 8,
        "expected": len(target), "actual": len(wd), "input_count": len(inputs),
        "read_count": sum(c["read_count"] for c in source_checks),
        "physical_input_count": sum(c["input_count"] for c in source_checks),
        "fadd_count": sum(c["prefix_count"] for c in source_checks),
        "source_checks": source_checks,
        "bit_match": min(len(target), len(wd))-len(mismatches), "mismatches": len(mismatches),
        # 业务流与其源DI是同一批事务；内部前缀单列，避免同一缺项重复相加。
        "extra_beats": max(0, len(wa)-len(target))+max(0, len(wd)-len(target)),
        "missing_beats": max(0, len(target)-len(wa))+max(0, len(target)-len(wd)),
        "internal_extra_beats": internal_extra, "internal_missing_beats": internal_missing,
        "transaction_errors": errors, "mismatch_detail": mismatches,
        "standard_bit_differences": sum(a != b for a, b in zip(expected, standard)),
        "upu_standard_bit_differences": sum(a != b for a, (_, b) in zip(standard, wd)),
        "max_abs_error_vs_standard": max((abs(f32(a)-f32(b)) for a,b in zip(expected, standard)),default=0),
        "write_data_log": "upt2_dsw_inst.log",
        "writeback": {"pass": not errors and not mismatches and len(wd)==len(target),
                      "counts": {"write_address":len(wa), "write_data":len(wd)},
                      "port_counts": None,
                      "observation": "UPT2实际执行路由及七路DI选择；完整VCD核对本地p8写接受"},
        "pass": not errors and not mismatches and len(wd)==len(target),
        "write_stream": wd, "write_addresses": wa, "input_stream": inputs,
    }


def check_function(work: Path, impl: dict, target: list[int],
                   expected: list[int], standard: list[int], original: list[int]) -> dict:
    """按所属UPT的真实镜像、DI及可用DO核对完整实现，不补造未导出的DO。"""
    if impl["name"] == "Full":
        return check_full_function(work, impl, target, expected, standard, original)
    prefix = log_prefix(impl)
    out = work / "run/out"
    image = work / f"run/in/{prefix}dsw_iram_init.hex"
    words = read_hex(image)[:14]
    errors = []
    route = 0
    if len(words) != 14:
        errors.append("静态DSW配置不足14字")
    for i, word in enumerate(words):
        if word >> 63 or (word >> 37) & 31 or ((word >> 32) & 31) != 0x10 + i:
            errors.append(f"DSW配置字[{i}]格式不符")
        route |= (word & 0xffffffff) << (32 * i)
    for do, di in [(26, 0), (48, 8), (49, impl["data_di"]),
                   (0 if impl["name"] == "Heavy" else 8, 20)]:
        if (route >> (6 * do)) & 63 != di + 1:
            errors.append(f"DO{do}未连接要求的DI{di}")

    inputs = beats(out / f"{prefix}dsw_di20.log")
    read_addresses = beats(out / f"{prefix}dsw_di0.log")
    wa = beats(out / f"{prefix}dsw_di8.log")
    wd = beats(out / f"{prefix}dsw_di{impl['data_di']}.log")
    raw = read_hex(work / f"run/in/{prefix}udm_mb0_init.hex")
    if len(raw) != 1024 or raw[:len(original)] != original:
        errors.append("本UPT原始输入镜像与共同逻辑输入不符")
    if [v for _, v in read_addresses] != list(range(0x400, 0x400 + len(target))):
        errors.append("原始读址数量或顺序不符")
    if [v for _, v in inputs] != original:
        errors.append("原始返回数量、顺序或位型不符")
    if len(wa) != len(target) or len(wd) != len(target):
        errors.append(f"业务写地址/数据应各{len(target)}项，实际{len(wa)}/{len(wd)}")
    for i, (cycle, address) in enumerate(wa):
        if i >= len(target) or address != 0x4000 + i:
            errors.append(f"业务写地址[{i}]不符")
        if i < len(wd) and cycle != wd[i][0]:
            errors.append(f"业务写对[{i}]相位不符")
    mismatches = [(i, f"{a:08x}", f"{b:08x}")
                  for i, (a, (_, b)) in enumerate(zip(target, wd)) if a != b]

    port_counts = None
    port_paths = [out / f"{prefix}dsw_do48.log", out / f"{prefix}dsw_do49.log"]
    if all(p.is_file() for p in port_paths):
        pa, pd = (beats(p) for p in port_paths)
        port_counts = [len(pa), len(pd)]
        if pa != wa or pd != wd:
            errors.append("p8实际DO事务与源端业务写对不符")
    observation = ("实际DI valid/ready及所属UPT装配路由；"
                   "DSW沿后到达、下一上升沿p8接受")
    if port_counts is not None:
        observation += "；同时核对实际DO48/DO49"
    count = min(len(target), len(wd))
    differences = [abs(f32(a) - f32(b)) for a, b in zip(expected, standard)]
    return {
        "name": impl["name"], "upt": impl["upt"], "upu_count": 2,
        "expected": len(target), "actual": len(wd),
        "input_count": len(inputs), "read_count": len(read_addresses),
        "bit_match": count - len(mismatches), "mismatches": len(mismatches),
        "extra_beats": max(0, len(wa)-len(target)) + max(0, len(wd)-len(target)),
        "missing_beats": max(0, len(target)-len(wa)) + max(0, len(target)-len(wd)),
        "transaction_errors": errors, "mismatch_detail": mismatches,
        "standard_bit_differences": sum(a != b for a, b in zip(expected, standard)),
        "upu_standard_bit_differences": sum(a != b for a, (_, b) in zip(standard, wd)),
        "max_abs_error_vs_standard": max(differences, default=0),
        "write_data_log": f"{prefix}dsw_di{impl['data_di']}.log",
        "writeback": {"pass": not errors and not mismatches and len(wd) == len(target),
                      "counts": {"write_address": len(wa), "write_data": len(wd)},
                      "port_counts": port_counts, "observation": observation},
        "pass": not errors and not mismatches and len(wd) == len(target),
        "write_stream": wd, "write_addresses": wa, "input_stream": inputs,
    }


def check_chunked(work: Path, target: list[int], model: list[int], standard: list[int], original: list[int]) -> dict:
    n=len(original)
    block=n//8 if n>=16 else 0
    count=block*8
    rest=list(range(count,n))
    indexed=[b*block+j for j in range(block) for b in range(8)]
    local=read_hex(work/"run/out/local_ref.hex")
    def signal(name):
        return beats(work/"run/out"/f"dsw_{name}.log")
    rd, mrd=signal("di0"),signal("di20")
    wa, wd=signal("do48"),signal("do49")
    read_back=[j*8+b for b in range(8) for j in range(block)]
    read_addrs=[0x400+i for i in indexed]+[0x1000+i for i in read_back]+[0x400+i for i in rest]
    read_data=[original[i] for i in indexed]+[local[i] for i in read_back]+[original[i] for i in rest]
    errors=[]
    if [value for _,value in rd]!=read_addrs or mrd!=[(t+2,v) for (t,_),v in zip(rd,read_data)]:
        errors.append("原始输入或 MB2 局部前缀的实际读址/读回不符")
    if [v for _,v in wa]!=[0x1000+i for i in range(count)]+[0x4000+i for i in range(n)]:
        errors.append("MB2 工作区或 MB4 写口实际地址不符")
    if [v for _,v in wd[:count]]!=local:
        errors.append("块内前缀的实际写回与设备参考不符")
    if [t for t,_ in wa]!=[t for t,_ in wd] or signal("di3")!=wa or signal("di2")!=wd:
        errors.append("实际业务和工作区写对没有同拍配对")
    if count and len(wa)>=count and len(rd)>count and rd[count][0]<=wa[count-1][0]+1:
        errors.append("MB2 末写尚未接受就开始重读")
    if any(signal(f"di{i}") for i in (1,*range(4,16))):
        errors.append("存在其他核或通道的非约定事务")
    route_words=read_hex(work/"run/in/dsw_iram_init.hex")[:14]
    route=sum((word & 0xffffffff) << (32*i) for i,word in enumerate(route_words))
    routes={2:21,26:1,48:4,49:3}
    if any((route>>(6*i))&63!=routes.get(i,0) for i in range(74)):
        errors.append("实际静态 DSW 路由不符")
    for bank in (2,4):
        if read_hex(work/"run/in"/f"udm_mb{bank}_init.hex")!=[0x7fc00001]*1024:
            errors.append(f"MB{bank} 初值镜像的哨兵不符")
    output=wd[count:]
    bad=[(i,f"{e:08x}",f"{v:08x}") for i,(e,(_,v)) in enumerate(zip(target,output)) if e!=v]
    unit=2.0**-24
    def gamma(k):
        return k*unit/(1-k*unit)
    input_scale=0.0
    max_ulp=0
    for i,(std,(_,got)) in enumerate(zip(standard,output)):
        input_scale+=abs(f32(original[i]))
        if got==std:
            continue
        dev_steps=block+8+len(rest)+1 if block else i+1
        bound=(gamma(i+1)+gamma(dev_steps))*input_scale
        if not abs(f32(got)-f32(std))<=bound:
            errors.append(f"前缀[{i}]超出向前舍入误差界")
        if (got & 0x7fffffff) or (std & 0x7fffffff):
            g=(~got & 0xffffffff) if got>>31 else got|0x80000000
            s=(~std & 0xffffffff) if std>>31 else std|0x80000000
            max_ulp=max(max_ulp,abs(g-s))
    passed=not errors and not bad and len(output)==n
    return {"name":"Chunked","upt":0,"upu_count":2,"expected":n,"actual":len(output),
            "bit_match":min(n,len(output))-len(bad),"mismatches":len(bad),"mismatch_detail":bad,
            "extra_beats":max(0,max(len(wa),len(wd))-count-n),
            "missing_beats":max(0,count+n-min(len(wa),len(wd))),
            "transaction_errors":errors,"write_data_log":"dsw_do49.log","write_stream":output,
            "write_addresses":wa[count:],"input_stream":mrd[:count]+(mrd[2*count:] if count else mrd),
            "writeback":{"pass":passed,"counts":{"write_address":len(wa[count:]),"write_data":len(output)},
                         "observation":"DSW DO48/49 同拍就绪，下一上升沿作为写接受"},
            "standard_bit_differences":sum(m!=s for m,s in zip(model,standard)),
            "upu_standard_bit_differences":sum(s!=v for s,(_,v) in zip(standard,output)),
            "max_abs_error_vs_standard":max((abs(f32(m)-f32(s)) for m,s in zip(model,standard)),default=0),
            "max_ulp_vs_standard":max_ulp,"scratch_written":count,
            "phase_raw_first":rd[0][0] if rd else None,
            "phase_scratch_end":wa[count-1][0]+1 if count and len(wa)>=count else None,
            "phase_final_read_first":rd[count][0] if len(rd)>count else None,"pass":passed}


def compute_performance(work: Path, impl: dict, result: dict) -> dict:
    prefix = log_prefix(impl)
    p = work / f"run/out/{prefix}uctl_inst.log"
    start = next((int(line.split()[0]) for line in p.read_text().splitlines()
                  if line.strip() and not line.startswith("#")), None)
    wd, wa, inputs = result["write_stream"], result["write_addresses"], result["input_stream"]
    ig = [b[0]-a[0] for a, b in zip(inputs, inputs[1:])]
    og = [b[0]-a[0] for a, b in zip(wd, wd[1:])]
    arrival = max([c for c, _ in wa + wd], default=None)
    end = arrival + impl["accept_offset"] if arrival is not None and result["pass"] else None
    delay = end-start if end is not None and start is not None else None
    return {
        "input_ii": ig[0] if ig and len(set(ig)) == 1 else None,
        "output_ii": og[0] if og and len(set(og)) == 1 else None,
        "mean_cycles_per_input": sum(ig)/len(ig) if ig else None,
        "mean_cycles_per_output": sum(og)/len(og) if og else None,
        "first_output": wd[0][0] if wd else None, "last_output": wd[-1][0] if wd else None,
        "write_request_arrival_end": arrival, "write_accept_cycle_offset": impl["accept_offset"],
        "e2e_start_cycle": start, "e2e_end_cycle": end, "e2e_delay": delay,
        "e2e_throughput": delay/result["expected"] if delay is not None and result["expected"] else None,
    }


def metric(value: float | None, unit: str) -> str:
    return f"{value:.4g} {unit}" if value is not None else "N/A"


def print_report(result: dict, work: Path, *, show_perf: bool) -> None:
    label = f"{result['name']} / UPT{result['upt']}"
    print(f"=== cmodel / standard C vs UPU ({label}) ===")
    print(f"log : {work / 'run/out' / result['write_data_log']}")
    print(f"compare_len : {min(result['expected'], result['actual'])}")
    print(f"bit_match   : {result['bit_match']}")
    print(f"bit_mismatch: {result['mismatches']}")
    print(f"extra_beats : {result['extra_beats']}")
    print(f"missing_beats: {result['missing_beats']}")
    if result["name"] == "Full":
        print(f"内部前缀额外/缺失: {result['internal_extra_beats']}/{result['internal_missing_beats']} (单列，仍参与完整检查)")
    for error in result["transaction_errors"][:8]:
        print(f"  {error}")
    for i, a, b in result["mismatch_detail"][:8]:
        print(f"  [{i}] exp=0x{a} got=0x{b}")
    print(f"writeback      : {result['writeback']['pass']} / {result['writeback']['counts']}")
    print(f"写入观察       : {result['writeback']['observation']}")
    print(f"model vs C bits: {result['standard_bit_differences']} differences")
    print(f"UPU vs C bits  : {result['upu_standard_bit_differences']} differences")
    print(f"max abs error  : {result['max_abs_error_vs_standard']:.9g} (cmodel vs standard C)")
    if "max_ulp_vs_standard" in result:
        print(f"max ULP error  : {result['max_ulp_vs_standard']} (UPU vs standard C)")
    if show_perf:
        print(f"输入 II        : {result['input_ii'] if result['input_ii'] is not None else '非固定'} cyc/input")
        print(f"输出间隔       : {result['output_ii'] if result['output_ii'] is not None else '非固定'} cyc/result")
        print(f"\n=== PERFORMANCE ({label}) ===")
        print("dtype          : fp32")
        heavy_n, medm_n = {"Full":(4,4),"Chunked":(2,0)}.get(result["name"],(1,1))
        alu_n = heavy_n + 2 * medm_n
        print(f"alu count      : {alu_n} ({heavy_n} Heavy + {medm_n} Medm; {result['upu_count']} UPU cores)")
        role = ("Heavy UPU0原始读址/顺序FADD，Medm UPU4辅助写址"
                if result["name"] == "Heavy" else
                "Medm UPU4 lane1顺序FADD、lane0写址，Heavy UPU0辅助读址")
        if result["name"] == "Full":
            role = "4 Heavy+4 Medm全部部署；H0写址，另外7核按区间重算原序前缀"
        elif result["name"] == "Chunked":
            role = "2 Heavy，读址、块内前缀与逐块偏移；短流顺序累加"
        print(f"核型与分工     : {role}")
        if result["name"] == "Full":
            print(f"物理输入/计算  : {result['physical_input_count']} / {result['fadd_count']}；重复前缀不扩大业务分母")
        print(f"input num      : {result['expected']} (本套原始输入数，不把另一套副本计入分母)")
        mean_in = result["mean_cycles_per_input"]
        print(f"net throughput : {metric(mean_in, 'cyc/input')} (原始下标首次接受的平均间隔，非固定II)" if result["name"] == "Full" else
              f"net throughput : {metric(mean_in, 'cyc/input')} (原始输入接受间隔)")
        print(f"per-alu ii     : {metric(mean_in * alu_n if mean_in is not None else None, 'alu*cyc/input')}")
        print(f"e2e start      : cyc={result['e2e_start_cycle']} (本UPT复位后UCTL首指令)")
        print(f"write arrival  : cyc={result['write_request_arrival_end']} (最后业务写请求沿后到达)")
        print(f"e2e end        : cyc={result['e2e_end_cycle']} (本地p8最后业务写接受)")
        print(f"e2e delay      : {metric(result['e2e_delay'], 'cycles')}")
        print(f"e2e throughput : {metric(result['e2e_throughput'], 'cyc/input')} (e2e delay / input num)")
        if result["e2e_throughput"] is not None:
            print(f"per-alu e2e    : {metric(result['e2e_throughput'] * alu_n, 'alu*cyc/input')}")
        if result["name"] == "Chunked" and result["e2e_delay"] is not None:
            start=result["e2e_start_cycle"]
            raw=result["phase_raw_first"]
            scratch=result["phase_scratch_end"]
            last_read_stage=result["phase_final_read_first"]
            done=result["e2e_end_cycle"]
            if scratch is not None:
                phases={"启动":raw-start,"块内扫描":scratch-raw,"两遍间隔":last_read_stage-scratch,
                        "逐块偏移与写回":done-last_read_stage}
            else:
                phases={"启动":raw-start,"顺序前缀与写回":done-raw}
            print("分阶段        : " + "，".join(f"{k} {v}拍 ({v/result['e2e_delay']:.1%})" for k,v in phases.items()))
    print()


def write_bitmatch_txt(work: Path, info: dict, results: list[dict], expected: list[int],
                       standard: list[int], reference_name: str, summary: str) -> None:
    rows = [summary.rstrip(), "", "CONFIGURATION", json.dumps(info, indent=2, ensure_ascii=False)]
    target = expected if reference_name == "cmodel" else standard
    def hx(value):
        return "NA" if value is None else f"{value:08x}"
    def value(bits):
        return "NA" if bits is None else f"{f32(bits):.9g}"
    def error(a, b):
        return "NA" if a is None or b is None else f"{abs(f32(a)-f32(b)):.9g}"
    def ulp(a, b):
        if a is None or b is None or (a & 0x7fffffff)>0x7f800000 or (b & 0x7fffffff)>0x7f800000:
            return "NA"
        if (a & 0x7fffffff)==0 and (b & 0x7fffffff)==0:
            return "0"
        aa=(~a & 0xffffffff) if a>>31 else a | 0x80000000
        bb=(~b & 0xffffffff) if b>>31 else b | 0x80000000
        return str(abs(aa-bb))
    for result in results:
        rows += ["", f"DETAIL ({result['name']} / UPT{result['upt']}; all valid output beats)",
                 "index\tcycle\tmodel_hex\tupu_hex\tstandard_hex\ttarget_match\tmodel_value\tupu_value\tstandard_value\tabs_model_C\tabs_UPU_C\tULP_model_C\tULP_UPU_C"]
        actual = result["write_stream"]
        for i in range(max(len(target), len(actual))):
            e = expected[i] if i < len(expected) else None
            s = standard[i] if i < len(standard) else None
            got = actual[i][1] if i < len(actual) else None
            status = "extra" if i >= len(target) else "missing" if got is None else "yes" if got == target[i] else "no"
            rows.append("\t".join([str(i), str(actual[i][0]) if i < len(actual) else "NA",
                                    hx(e), hx(got), hx(s), status, value(e), value(got), value(s),
                                    error(e,s), error(got,s), ulp(e,s), ulp(got,s)]))
    report = "\n".join(rows) + "\n"
    (work / "bitmatch.txt").write_text(report, encoding="utf-8")
    Path(__file__).with_name("bitmatch.txt").write_text(report, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=f"{CASE} FP32 bitmatch")
    ap.add_argument("root", nargs="?", help="指定已保存的本次运行；省略检查公共流程")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--c-model-root", type=Path, default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT / "app" / "c_model")
    ap.add_argument("-simulator", "--simulator", choices=["iverilog", "verilator"], default="iverilog")
    ap.add_argument("-defineHW", dest="define_hw", action="append", default=[])
    ap.add_argument("--distribution", choices=["regular", "random", "zero", "boundaries"], default="regular")
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel")
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要cbb_alul_ops_r0p4")
    if args.run:
        if not 3 <= args.n <= 512:
            ap.error("现有入口支持n=3..512")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work = (args.run_dir or ROOT / "run/compiler-ai/aihot" / CASE / stamp).resolve()
        work.mkdir(parents=True, exist_ok=False)
        (work / "run/in").mkdir(parents=True)
        (work / "run/out").mkdir(parents=True)
        a, b = inputs(args.n, args.distribution, args.seed)
        write_hex(work / "run/in/a.hex", a)
        write_hex(work / "run/in/b.hex", b)
        write_hex(work / "run/in/udm_mb0_init.hex", a + [0] * (1024-len(a)))
        write_hex(work / "run/in/udm_mb1_init.hex", b + [0] * (1024-len(b)))
        info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": args.n,
                "implementation_count": 1,
                "distribution": args.distribution, "seed": args.seed, "c_model_root": str(model),
                "model": "cbb_alul_ops_r0p4, RNE", "simulator": args.simulator, "define_hw": args.define_hw}
        (work / "inputs.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        for name in (f"{CASE}.v", f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}_check.py"):
            if (Path(__file__).with_name(name)).is_file(): shutil.copy2(Path(__file__).with_name(name), work / name)
        try:
            expected, standard = reference(model, work, a, b, args.n)
            simulate(work, args.n, args.simulator, args.define_hw)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            report=f"root : {work}\nRESULT: FAIL before output comparison\n{error}\n"
            (work / "bitmatch.txt").write_text(report,encoding="utf-8")
            Path(__file__).with_name("bitmatch.txt").write_text(report,encoding="utf-8")
            raise
    elif args.root or args.run_dir:
        work = (args.run_dir or Path(args.root)).resolve()
        info = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
        if info["case"] != CASE:
            raise ValueError("运行目录用例身份不符")
        expected = read_hex(work / "run/out/cmodel.hex")
        standard = read_hex(work / "run/out/standard.hex")
        print("重放该目录保存的输入、参考和日志，不代表重新验证当前源码。")
    else:
        work, info, expected, standard = public_run(model)
    original = read_hex(work / "run/in/a.hex")
    target = expected if args.reference == "cmodel" else standard
    results = []
    for impl in implementation_layout(info):
        if impl["name"]=="Chunked":
            if read_hex(work/"run/out/ah07_parameters.txt")!=[len(original),0,1,1]:
                raise ValueError("未装载本轮分块前缀镜像")
            result=check_chunked(work,target,expected,standard,original)
        else:
            result = check_function(work, impl, target, expected, standard, original)
        result.update(compute_performance(work, impl, result))
        results.append(result)
    totals = {k: sum(r[k] for r in results)
              for k in ["expected", "actual", "bit_match", "mismatches", "extra_beats", "missing_beats"]}
    totals["pass"] = all(r["pass"] for r in results)
    report = io.StringIO()
    with redirect_stdout(report):
        print(f"{CASE}：同次运行，各实现分别检查")
        print(f"root           : {work}")
        print(f"reference      : {args.reference}; 各版本使用对应的 FADD/RNE 计算次序")
        for result in results:
            print_report(result, work, show_perf=not args.no_perf)
        print("=== SUMMARY ===")
        for label, key in [("bit_match", "bit_match"), ("bit_mismatch", "mismatches"),
                           ("extra_beats", "extra_beats"), ("missing_beats", "missing_beats")]:
            print(f"{label:<14}: {totals[key]}")
        print(f"RESULT        : {'PASS' if totals['pass'] else 'FAIL'}")
    print(report.getvalue(), end="")
    write_bitmatch_txt(work, info, results, expected, standard, args.reference, report.getvalue())
    saved = [{k: v for k, v in r.items() if k not in ["write_stream", "write_addresses", "input_stream"]}
             for r in results]
    summary = {"case": CASE, "writeback_profile": info["writeback_profile"], "reference": args.reference,
               "implementations": saved, **totals}
    (work / "result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    return 0 if totals["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}")
        print("RESULT        : FAIL")
        raise SystemExit(1)
