#!/usr/bin/env python3
"""ah09_rewards FP32 运行与检查，模型源码根目录由参数或环境提供。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-12-10：UPT0 使用七路归约参考，UPT1 继续使用顺序参考。
修订 2026-11-06：Heavy/UPT0与Medm/UPT1分别完整检查；限64项配对写回及连续输出。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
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
CASE = "ah09_rewards"
WRITEBACK_PROFILE = "udm_dual_parallel_upt0"
LEGACY_PROFILE = "udm_dual_write_only_v3"
LEGACY_IMPLEMENTATIONS = (
    {"label": "Heavy / UPT0", "prefix": "", "upu_count": 4, "heavy_count": 3, "medm_count": 1,
     "cores": "3 Heavy + 1 Medm，统计核分时复用，包含读写地址核",
     "address_di": 9, "data_di": 5, "reads": ((0, 0, 1), (8, 1, 2)),
     "internal_counts": ((1, 2), (3, 128), (4, 64))},
    {"label": "Medm / UPT1", "prefix": "upt1_", "upu_count": 3, "heavy_count": 0, "medm_count": 3,
     "cores": "3 Medm，包含统计、标量和读写地址计算",
     "address_di": 12, "data_di": 11, "reads": ((8, 0, 3),),
     "internal_counts": ((9, 128), (10, 65), (13, 1))},
)
IMPLEMENTATIONS = (
    {"label": "Heavy + Medm / UPT0", "prefix": "", "upu_count": 2,
     "heavy_count": 1, "medm_count": 1, "cores": "Heavy 负责读写地址，Medm 负责计算",
     "address_di": 1, "data_di": 9, "reads": ((0, 0, 3),),
     "internal_counts": ((20, 192),), "parallel": True},
    LEGACY_IMPLEMENTATIONS[1],
)


def inspect_output(work: Path, specs: list[dict], targets: list[list[int]],
                   read_beats, *, prefix: str = "") -> dict:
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
        out.write("+ " + " ".join(map(str, argv)) + "\n")
        out.flush()
        result = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                timeout=180)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def inputs(n: int, distribution: str, seed: int) -> tuple[list[int], list[int]]:
    if distribution == "regular":
        a = [u32((i % 17 - 8) * 0.125) for i in range(n)]
        b = [u32((i % 11 - 5) * 0.125) for i in range(n)]
    elif distribution in {"zero", "constant", "offset"}:
        value = 0.0 if distribution == "zero" else 3.5
        a = [u32(1000.0 + (i % 17 - 8) * 0.125 if distribution == "offset" else value)
             for i in range(n)]
        b = a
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
    model_fn = lib.rewards_fp32_cmodel_rsqrt
    model_fn.argtypes = [ct.POINTER(ct.c_uint32)] * 2 + [ct.c_int,ct.c_uint32]
    model_fn.restype = None
    model_fn(aa, yy, n, u32(1e-8))
    expected = list(yy)
    parallel_model = lib.rewards_fp32_cmodel_parallel
    parallel_model.argtypes = model_fn.argtypes
    parallel_model.restype = None
    parallel_model(aa, yy, n, u32(1e-8))
    write_hex(work / "run/out/cmodel_parallel.hex", list(yy))
    standard_fn = lib.rewards_fp32
    floats = ct.c_float * len(a)
    fa, fb = floats(*map(f32, a)), floats(*map(f32, b))
    fy = (ct.c_float * count)()
    standard_fn.restype = None
    standard_fn.argtypes = [ct.POINTER(ct.c_float)] * 2 + [ct.c_int,ct.c_float]
    standard_fn(fa, fy, n, 1e-8)
    standard = list(ct.cast(fy, ct.POINTER(ct.c_uint32 * count)).contents)
    write_hex(work / "run/out/cmodel.hex", expected)
    write_hex(work / "run/out/standard.hex", standard)
    return expected, standard


def simulate(work: Path, n: int, simulator: str, define_hw: list[str]) -> Path:
    # 只复用公共 runner 的镜像名和尺寸；不调用其全局目录清空或硬件编译。
    spec = importlib.util.spec_from_file_location("run_sim", ROOT / "run/scripts/run_sim.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    # 用公共入口的宏打包和镜像命名规则，按显式参数选择相应模型。
    case_define = f"{CASE}_fp32"
    hw_args = ["-case", case_define, "-simulator", simulator]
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
    # 使用交付源码的已登记公共装配顶层；独立目录隔离运行产物。
    binary = work / "uasm.vvp"
    command(["/usr/bin/iverilog", "-g2012", "-I", str(ROOT), f"-D{case_define}",
             "-DAIHOT_EXTERNAL_INPUTS", "-s", "UASM_run", "-o", str(binary),
             str(ROOT / "sw/design/uasm/UASM_run.v")], work, work / "assemble-build.log")
    command(["/usr/bin/vvp", str(binary)], work, work / "assemble.log")
    if "WAVE_VCD_DISABLE" in args.define_hw:
        with tempfile.TemporaryDirectory(prefix="codex_ah09_") as tmp:
            sim_work = Path(tmp)
            (sim_work / "run").mkdir()
            (sim_work / "run/in").symlink_to(in_dir, target_is_directory=True)
            out_dir = sim_work / "run/out"
            out_dir.mkdir()
            command(sim_command, sim_work, work / "simulation.log")
            for path in out_dir.iterdir():
                if "dsw_" in path.name or path.name.endswith("uctl_inst.log"):
                    shutil.copy2(path, work / "run/out" / path.name)
    else:
        command(sim_command, work, work / "simulation.log")
    return sim_binary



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



def validate_simulation(path: Path) -> None:
    console = path.read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
            console, re.IGNORECASE):
        raise ValueError("本次模型未正常启动/结束或输入装载出错")


def read_inputs(work: Path) -> list[int]:
    if read_hex(work / "run/out/ah09_parameters.txt") not in ([64, 0, 0], [64, 0, 1]):
        raise ValueError("装配参数不符，需要64项、两套本地bank0输入")
    images = [read_hex(work / f"run/in/{p}udm_mb0_init.hex") for p in ("", "upt1_")]
    if any(len(words) != 1024 for words in images) or images[0][:64] != images[1][:64]:
        raise ValueError("两套本次输入镜像必须各1024字，且64项scores相同")
    return images[0][:64]


def archive_sources(work: Path) -> None:
    for name in (f"{CASE}.v", f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}_check.py"):
        if (Path(__file__).with_name(name)).is_file(): shutil.copy2(Path(__file__).with_name(name), work / name)


def public_run(model: Path) -> tuple[Path, dict, list[int], list[int]]:
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir() or not (public_root / "run/out").is_dir():
        public_root = ROOT
    log = Path(os.environ.get("PUT_CASE_LOG") or public_root / "run/out/run_sim.log").resolve()
    if not log.is_relative_to(public_root):
        raise ValueError(f"模型日志不属于本次运行目录：{log}")
    validate_simulation(log)
    read_inputs(public_root)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f-public")
    work = ROOT / "run/compiler-ai/aihot" / CASE / stamp
    work.mkdir(parents=True, exist_ok=False)
    shutil.copytree(public_root / "run/in", work / "run/in")
    (work / "run/out").mkdir()
    # 保存本例实际检查的完整观察窗，不复制其他核的无关日志和波形。
    names = {"ah09_parameters.txt", "dsw_do48.log", "dsw_do49.log"}
    for impl in IMPLEMENTATIONS:
        p = impl["prefix"]
        names.add(f"{p}uctl_inst.log")
        for di in {impl["address_di"], impl["data_di"],
                   *(row[0] for row in impl["reads"]),
                   *(row[0] for row in impl["internal_counts"])}:
            names.add(f"{p}dsw_di{di}.log")
    for name in names:
        shutil.copy2(public_root / "run/out" / name, work / "run/out" / name)
    shutil.copy2(log, work / "simulation.log")
    archive_sources(work)
    a = read_inputs(work)
    write_hex(work / "run/in/a.hex", a)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": 64,
            "entry": "public", "eps_hex": "322bcc77", "public_root": str(public_root),
            "public_log": str(log), "c_model_root": str(model),
            "model": "cbb_alul_ops_r0p4, RNE, FMUL-FADD-native-RSQRT"}
    (work / "inputs.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        expected, standard = reference(model, work, a, a, 64)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        failure = f"Run: {work}\nRESULT: FAIL before output comparison\n{error}\n"
        (work / "bitmatch.txt").write_text(failure, encoding="utf-8")
        Path(__file__).with_name("bitmatch.txt").write_text(failure, encoding="utf-8")
        raise
    print(f"case artifacts : {work}")
    return work, info, expected, standard


def inspect_reads(work: Path, impl: dict) -> list[str]:
    p = impl["prefix"]
    words = read_hex(work / f"run/in/{p}dsw_iram_init.hex")
    route = sum((word & 0xffffffff) << (32*i) for i, word in enumerate(words[:14]))
    errors = []
    for di, port, passes in impl["reads"]:
        actual = beats(work / f"run/out/{p}dsw_di{di}.log")
        addresses = [1024+i for _ in range(passes) for i in range(64)]
        if [value for _, value in actual] != addresses:
            errors.append(f"DI{di}原始输入读地址数量/顺序不符：应{len(addresses)}项，实际{len(actual)}项")
        if (route >> (6*(26+3*port))) & 63 != di+1:
            errors.append(f"DI{di}未实际连接UDM p{port}.MRA")
    for di, count in impl["internal_counts"]:
        actual = beats(work / f"run/out/{p}dsw_di{di}.log")
        if len(actual) != count:
            errors.append(f"DI{di}阶段流数量不符：应{count}项，实际{len(actual)}项")
    if impl.get("parallel"):
        scores = read_hex(work / "run/in/udm_mb0_init.hex")[:64]
        requests = beats(work / "run/out/dsw_di0.log")
        returns = beats(work / "run/out/dsw_di20.log")
        if returns != [(t + 2, value) for (t, _), value in zip(requests, scores * 3)]:
            errors.append("UPT0 的真实 MB0 返回数据或相位不符")
        for source, dest in ((1, 48), (9, 49)):
            if beats(work / f"run/out/dsw_di{source}.log") != beats(work / f"run/out/dsw_do{dest}.log"):
                errors.append(f"DI{source} 与写口 DO{dest} 的实际事务不一致")
        for port in range(16):
            if port != 8 and (route >> (6*(24+3*port))) & 63:
                errors.append(f"额外 UDM 写地址端口 {port} 被启用")
    return errors


def check_implementation(work: Path, impl: dict, expected: list[int], standard: list[int],
                         reference_name: str) -> tuple[dict, list[tuple[int, int]]]:
    target = expected if reference_name == "cmodel" else standard
    spec = {"count": 64, "bank": 4, "port": 8,
            "address_di": impl["address_di"], "data_di": impl["data_di"]}
    wb = inspect_output(work, [spec], [target], beats, prefix=impl["prefix"])
    actual = wb.pop("write_stream")
    wb.pop("write_groups")
    errors = wb["errors"] + inspect_reads(work, impl)
    gaps = [b[0]-a[0] for a, b in zip(actual, actual[1:])]
    if len(actual) == 64 and any(gap != 1 for gap in gaps):
        errors.append("最终64项业务写流必须逐项间隔1拍")
    mismatches = [(i, e, value) for i, (e, (_, value)) in enumerate(zip(target, actual)) if e != value]
    error_vs_c = [abs(f32(value) - f32(s)) for (_, value), s in zip(actual, standard)]
    if impl.get("parallel") and any(
        not math.isclose(f32(value), f32(s), rel_tol=2e-5, abs_tol=5e-5)
        for (_, value), s in zip(actual, standard)
    ):
        errors.append("UPT0 相对独立标准 C 的数值误差超出验收范围")
    uctl_log = work / f"run/out/{impl['prefix']}uctl_inst.log"
    rows = [line.split() for line in uctl_log.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    start = int(rows[0][0]) if rows else None
    if start is None:
        errors.append("缺少本UPT的UCTL开始端点")
    passed = not errors and not mismatches and len(actual) == 64
    end = wb["write_last_cycle"] if passed else None
    delay = end-start if start is not None and end is not None else None
    return {"label": impl["label"], "prefix": impl["prefix"], "upu_count": impl["upu_count"],
            "heavy_count": impl["heavy_count"], "medm_count": impl["medm_count"],
            "cores": impl["cores"], "expected": 64, "actual": len(actual),
            "bit_match": min(64,len(actual))-len(mismatches), "bit_mismatch": len(mismatches),
            "extra_beats": wb["extra_beats"], "missing_beats": wb["missing_beats"],
            "mismatches": mismatches, "errors": errors, "writeback": wb,
            "net_throughput": sum(gaps)/len(gaps) if gaps else None,
            "output_intervals": sorted(set(gaps)), "e2e_start": start, "e2e_end": end,
            "e2e_delay": delay, "e2e_throughput": delay/64 if delay is not None else None,
            "upu_standard_bit_differences": sum(v != s for (_,v),s in zip(actual,standard)),
            "max_abs_error_vs_standard": max(error_vs_c, default=0),
            "max_ulp_vs_standard": max((ulp_distance(value, s) for (_, value), s in zip(actual, standard)), default=0),
            "pass": passed}, actual


def print_report(result: dict, work: Path, *, show_perf: bool = True) -> None:
    print(f"{CASE}：FP32 GRPO Rewards，单组64项；UPT0 与 UPT1 独立完整计算")
    print(f"root           : {work}")
    print(f"reference      : {result['reference']}")
    print("写入端点       : 本UPT实际UDM写路由 + MWA/MWD有效/就绪同拍接受")
    print("input num含义  : 每套64个原始scores，三遍读取不重复计入工作量")
    for impl in result["implementations"]:
        print(f"\n=== {result['reference']} vs UPU ({impl['label']}) ===")
        print(f"bit_match      : {impl['bit_match']}")
        print(f"bit_mismatch   : {impl['bit_mismatch']}")
        print(f"extra_beats    : {impl['extra_beats']}")
        print(f"missing_beats  : {impl['missing_beats']}")
        print(f"output intervals: {impl['output_intervals']} cyc/result")
        for error in impl["errors"][:8]:
            print(f"  {error}")
        for i, exp, got in impl["mismatches"][:8]:
            print(f"  [{i}] exp=0x{exp:08x} got=0x{got:08x}")
        print(f"UPU vs C bits  : {impl['upu_standard_bit_differences']} differences")
        print(f"max abs error  : {impl['max_abs_error_vs_standard']:.9g} (UPU vs standard C)")
        print(f"max ULP error  : {impl['max_ulp_vs_standard']} (UPU vs standard C)")
        if show_perf:
            heavy_n = impl["heavy_count"]
            medm_n = impl["medm_count"]
            alu_n = heavy_n + 2 * medm_n
            print(f"\n=== PERFORMANCE ({impl['label']}) ===")
            print("dtype          : fp32")
            print(f"alu count      : {alu_n} ({heavy_n} Heavy + {medm_n} Medm; {impl['upu_count']} UPU cores)")
            print(f"核型与分工     : {impl['cores']}")
            print("input num      : 64")
            net = impl["net_throughput"]
            print(f"net throughput : {net:.4g} cyc/result (最终业务写数据流)" if net is not None
                  else "net throughput : N/A")
            print(f"per-alu ii     : {net * alu_n:.4g} alu*cyc/result" if net is not None and alu_n > 0
                  else "per-alu ii     : N/A")
            print(f"e2e start      : cyc={impl['e2e_start']} (本UPT UCTL复位后的第一条指令)")
            end,delay,tp=impl["e2e_end"],impl["e2e_delay"],impl["e2e_throughput"]
            print(f"e2e end        : cyc={end} (最后业务写事务接受)" if end is not None else "e2e end        : N/A")
            print(f"e2e delay      : {delay} cycles" if delay is not None else "e2e delay      : N/A")
            print(f"e2e throughput : {tp:.4g} cyc/input" if tp is not None else "e2e throughput : N/A")
            if tp is not None:
                print(f"per-alu e2e    : {tp * alu_n:.4g} alu*cyc/input")
        print(f"STATUS         : {'PASS' if impl['pass'] else 'FAIL'}")
    print("\n=== NUMERICAL (cmodel / standard C) ===")
    print(f"model vs C bits: {result['standard_bit_differences']} differences")
    print(f"max abs error  : {result['max_abs_error_vs_standard']:.9g}")
    print("\n=== SUMMARY ===")
    for key in ("bit_match", "bit_mismatch", "extra_beats", "missing_beats"):
        print(f"{key:14}: {result[key]}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")


def ulp_distance(a: int, b: int) -> int:
    if (a & 0x7fffffff) == (b & 0x7fffffff) == 0:
        return 0
    oa = (~a & 0xffffffff) if a >> 31 else (a | 0x80000000)
    ob = (~b & 0xffffffff) if b >> 31 else (b | 0x80000000)
    return abs(oa - ob)


def write_bitmatch_txt(work: Path, info: dict, result: dict, references: list[list[int]],
                       standard: list[int], actuals: list[list[tuple[int,int]]], summary: str) -> None:
    def ulp(a: int | None, b: int | None) -> str:
        if a is None or b is None or (a & 0x7fffffff)>0x7f800000 or (b & 0x7fffffff)>0x7f800000:
            return "NA"
        return str(ulp_distance(a, b))

    rows=[summary.rstrip(), "", "CONFIGURATION", json.dumps(info,indent=2,ensure_ascii=False),
          "", "DETAIL (all valid business write beats; binary32 words)",
          "implementation\tindex\tcycle\tmodel_hex\tupu_hex\tstandard_hex\ttarget_match\tmodel_value\tupu_value\tstandard_value\tabs_model_C\tabs_UPU_C\tULP_model_C\tULP_UPU_C"]
    for impl, actual, expected in zip(result["implementations"], actuals, references):
        for i in range(max(len(expected),len(actual))):
            model=expected[i] if i<len(expected) else None
            std=standard[i] if i<len(standard) else None
            got=actual[i][1] if i<len(actual) else None
            target=model if result["reference"]=="cmodel" else std
            word=lambda v:"NA" if v is None else f"{v:08x}"
            value=lambda v:"NA" if v is None else f"{f32(v):.9g}"
            error=lambda a,b:"NA" if a is None or b is None else f"{abs(f32(a)-f32(b)):.9g}"
            status="extra" if target is None else "missing" if got is None else "yes" if got==target else "no"
            rows.append("\t".join([impl["label"],str(i),str(actual[i][0]) if i<len(actual) else "NA",
                                   word(model),word(got),word(std),status,value(model),value(got),value(std),
                                   error(model,std),error(got,std),ulp(model,std),ulp(got,std)]))
    text="\n".join(rows)+"\n"
    (work/"bitmatch.txt").write_text(text,encoding="utf-8")
    Path(__file__).with_name("bitmatch.txt").write_text(text,encoding="utf-8")


def main() -> int:
    ap=argparse.ArgumentParser(description=f"{CASE} dual FP32 bitmatch")
    ap.add_argument("root",nargs="?",help="重放保存的运行；省略则检查公共流程本次输出")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--run-dir",type=Path)
    ap.add_argument("--c-model-root",type=Path,
                    default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT/"app/c_model")
    ap.add_argument("-simulator","--simulator",choices=["iverilog","verilator"],default="iverilog")
    ap.add_argument("-defineHW",dest="define_hw",action="append",default=[])
    ap.add_argument("--distribution",choices=["regular","random","zero","constant","offset"],default="regular")
    ap.add_argument("--seed",type=int,default=20261102)
    ap.add_argument("--n",type=int,default=64)
    ap.add_argument("--reference",choices=["cmodel","standard"],default="cmodel")
    ap.add_argument("--no-perf",action="store_true")
    args=ap.parse_args()
    model=args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model/"README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要cbb_alul_ops_r0p4")
    if args.run:
        if args.n!=64:ap.error("本轮固定group_size=64")
        stamp=dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work=(args.run_dir or ROOT/"run/compiler-ai/aihot"/CASE/stamp).resolve()
        work.mkdir(parents=True,exist_ok=False)
        (work/"run/in").mkdir(parents=True);(work/"run/out").mkdir()
        a,_=inputs(64,args.distribution,args.seed)
        write_hex(work/"run/in/a.hex",a)
        write_hex(work/"run/in/udm_mb0_init.hex",a+[0]*(1024-64))
        info={"case":CASE,"writeback_profile":WRITEBACK_PROFILE,"n":64,"entry":"checker --run",
              "distribution":args.distribution,"seed":args.seed,"eps_hex":"322bcc77",
              "c_model_root":str(model),"model":"cbb_alul_ops_r0p4, RNE, FMUL-FADD-native-RSQRT",
              "simulator":args.simulator,"define_hw":args.define_hw}
        archive_sources(work)
        try:
            expected,standard=reference(model,work,a,a,64)
            info["sim_binary"]=str(simulate(work,64,args.simulator,args.define_hw))
            validate_simulation(work/"simulation.log")
            if read_inputs(work)!=a:raise ValueError("装配覆盖了调用方scores")
        except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
            failure=f"Run: {work}\nRESULT: FAIL before output comparison\n{error}\n"
            (work/"bitmatch.txt").write_text(failure,encoding="utf-8")
            Path(__file__).with_name("bitmatch.txt").write_text(failure,encoding="utf-8")
            (work/"inputs.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
            raise
        (work/"inputs.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    elif args.root or args.run_dir:
        work=(args.run_dir or Path(args.root)).resolve()
        info=json.loads((work/"inputs.json").read_text(encoding="utf-8"))
        if info.get("case")!=CASE or info.get("writeback_profile") not in (WRITEBACK_PROFILE, LEGACY_PROFILE):
            raise ValueError("历史输出/部署口径不同，请使用对应归档检查器")
        read_inputs(work)
        expected=read_hex(work/"run/out/cmodel.hex");standard=read_hex(work/"run/out/standard.hex")
        print("历史重放：使用该目录保存的输入、参考和观察流，不代表重新验证当前源码。")
    else:
        work,info,expected,standard=public_run(model)
    if len(expected)!=64 or len(standard)!=64:raise ValueError("独立参考必须各64项")
    profile = info["writeback_profile"]
    if profile == WRITEBACK_PROFILE:
        if read_hex(work / "run/out/ah09_parameters.txt") != [64, 0, 1]:
            raise ValueError("当前运行没有装载 UPT0 七路归约版本")
        impls = IMPLEMENTATIONS
        references = [read_hex(work / "run/out/cmodel_parallel.hex"), expected]
    else:
        impls = LEGACY_IMPLEMENTATIONS
        references = [expected, expected]
    if any(len(words) != 64 for words in references):
        raise ValueError("设备参考必须是64项")
    checked=[check_implementation(work,impl,ref,standard,args.reference) for impl,ref in zip(impls,references)]
    implementations=[x[0] for x in checked];actuals=[x[1] for x in checked]
    result={"case":CASE,"writeback_profile":profile,"reference":args.reference,
            "implementations":implementations,"pass":all(x["pass"] for x in implementations),
            "standard_bit_differences":sum(m!=s for ref in references for m,s in zip(ref,standard)),
            "max_abs_error_vs_standard":max(abs(f32(m)-f32(s)) for ref in references for m,s in zip(ref,standard))}
    for key in ("bit_match","bit_mismatch","extra_beats","missing_beats"):
        result[key]=sum(x[key] for x in implementations)
    report=io.StringIO()
    with redirect_stdout(report):print_report(result,work,show_perf=not args.no_perf)
    print(report.getvalue(),end="")
    write_bitmatch_txt(work,info,result,references,standard,actuals,report.getvalue())
    (work/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return 0 if result["pass"] else 1


if __name__=="__main__":
    try:raise SystemExit(main())
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}");print("RESULT        : FAIL");raise SystemExit(1)
