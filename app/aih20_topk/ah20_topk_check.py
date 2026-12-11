#!/usr/bin/env python3
"""ah20_topk FP32 运行与检查，模型源码根目录由参数或环境提供。

所有最终业务输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-12-10：核对短行单块以及比较描述表裁剪，保留原形状运行重放。
修订 2026-12-10：核内稳定选择，逐拍核对分时地址路由、直读和实际写口。
修订 2026-12-10：锦标赛树，逐核核对错拍读写、真实 MRD 和保留端口。
修订 2026-11-05：默认16行x16列，保留完整参考及缺失/额外项检查。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-09：检查256字真实UDM写回及值/下标配对，长窗口保留本例实际相关日志。
修订 2026-11-12：K<=32参数化，核对四路原始输入、工作状态和最终写回。Codex。
"""
from __future__ import annotations
import argparse
import ast
import ctypes as ct
import datetime as dt
import importlib.util
import json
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
CASE = "ah20_topk"
PROFILE = "heavy_local_stable_tournament"
SELECTION_PROFILE = "heavy_local_stable_selection"
NETWORK_PROFILE = "udm_topk_odd_even_v2"
LEGACY_PROFILE = "udm_topk_network_v1"
OUTPUT_SENTINEL = 0x7fc00001
SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
TRACE_FILES = ({f"dsw_di{i}.log" for i in range(38)}
               | {"dsw_do26.log", "dsw_do48.log", "dsw_do49.log",
                  "upu0_inst.log", "uctl_inst.log", "dsw_inst.log"})
MODEL_DO_PORTS = (0, 1, 4, 6, 26, 27, 28, 32, 38, 48, 49, 52, 55, 58)
TOURNAMENT_TRACE_FILES = (TRACE_FILES | {f"dsw_do{i}.log" for i in MODEL_DO_PORTS}
                          | {f"upu{i}_inst.log" for i in range(4)})


def u32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32(x):
    return struct.unpack("<f", struct.pack("<I", x))[0]


def read_hex(path):
    return [int(x, 16) for x in path.read_text(encoding="utf-8").split()]


def write_hex(path, data):
    path.write_text("".join(f"{v & 0xffffffff:08x}\n" for v in data), encoding="utf-8")


def command(argv, cwd, log, timeout=900):
    with log.open("w", encoding="utf-8") as out:
        out.write("cwd: " + str(cwd) + "\n+ " + " ".join(argv) + "\n")
        out.flush()
        r = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"命令失败：{log}")


def shape_check(rows, cols, k):
    if not (rows >= 1 and 1 <= k <= min(cols, 32)
            and rows * cols <= 1024 and 2 * rows * k <= 1024):
        raise ValueError("需要rows>=1、1<=k<=min(cols,32)、rows*cols<=1024、2*rows*k<=1024")


def snapshot(work):
    source = work / "src/app/aihot_fp32" / CASE
    source.mkdir(parents=True, exist_ok=False)
    for name in (f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}.v", f"{CASE}_check.py"):
        if (Path(__file__).parent / name).is_file(): shutil.copy2(Path(__file__).parent / name, source / name)
    return source


def reference(work, source, model, raw, rows, cols, k):
    so = work / "reference.so"
    command(["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-fno-fast-math",
             "-ffp-contract=off", "-DAIHOT_NO_MAIN", "-I", str(model / "include"),
             str(source / f"{CASE}.c"), str(source / f"{CASE}_cmodel.c"),
             *[str(model / "src" / name) for name in SOURCES], "-lm", "-o", str(so)],
            work, work / "reference-build.log")
    lib = ct.CDLL(str(so))
    aa = (ct.c_uint32 * len(raw))(*raw)
    count = rows * k
    cv, ci = (ct.c_uint32 * count)(), (ct.c_int32 * count)()
    sv, si = (ct.c_uint32 * count)(), (ct.c_int32 * count)()
    cm = lib.topk_fp32_cmodel
    cm.argtypes = [ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32),
                   ct.POINTER(ct.c_int32), ct.c_int, ct.c_int, ct.c_int]
    cm.restype = None
    cm(aa, cv, ci, rows, cols, k)
    std = lib.topk_fp32
    std.argtypes = [ct.POINTER(ct.c_float), ct.POINTER(ct.c_float),
                   ct.POINTER(ct.c_int32), ct.c_int, ct.c_int, ct.c_int]
    std.restype = None
    std(ct.cast(aa, ct.POINTER(ct.c_float)), ct.cast(sv, ct.POINTER(ct.c_float)),
        si, rows, cols, k)
    expected = [v for pair in zip(cv, (x & 0xffffffff for x in ci)) for v in pair]
    standard = [v for pair in zip(sv, (x & 0xffffffff for x in si)) for v in pair]
    write_hex(work / "run/out/cmodel.hex", expected)
    write_hex(work / "run/out/standard.hex", standard)
    return expected, standard


def simulate(work, rows, cols, k, simulator, defines):
    spec = importlib.util.spec_from_file_location("ah20_run_sim", ROOT / "run/scripts/run_sim.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    argv = ["-case", CASE, "-simulator", simulator]
    for name in defines:
        argv.extend(["-defineHW", name])
    cfg = mod.parse_args(argv)
    tag = mod.hw_artifact_tag(None, cfg.define_hw)
    binary = mod.verilator_bin_path(cfg.top, tag) if simulator == "verilator" else mod.hw_vvp_path(cfg.top, tag)
    if not binary.is_file():
        raise FileNotFoundError(f"所选模型不存在：{binary}")
    if simulator == "verilator":
        if not mod.native_sim_binary(binary):
            raise RuntimeError(f"模型与主机不匹配：{binary}")
        sim_argv = [str(binary)]
    else:
        mod.check_vvp_host(binary)
        sim_argv = [mod.resolve_ivl_tool("vvp"), str(binary)]
    tree = ast.parse((ROOT / "run/scripts/run_sim.py").read_text(encoding="utf-8-sig"))
    names = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "HEX_NAMES" for t in n.targets))
    for name in names:
        path = work / "run/in" / name
        if not path.exists():
            path.write_text("0\n" * 1024, encoding="utf-8")
    wrapper = work / "assemble.v"
    wrapper.write_text(
        'module UASM_run;\n'
        '`include "./hw/test/u2chip/u2chip_configure.v"\n'
        '`include "./hw/test/u2chip/u2chip_common.v"\n'
        '`include "./sw/design/uasm/UASM_lib.v"\n'
        '`include "./app/aih20_topk/ah20_topk.v"\n'
        'endmodule\n', encoding="utf-8")
    command(["/usr/bin/iverilog", "-g2012", "-I", str(work / "src"), "-I", str(ROOT),
             "-DAIHOT_EXTERNAL_INPUTS", f"-DAH20_ROWS={rows}", f"-DAH20_COLS={cols}",
             f"-DAH20_K={k}", "-s", "UASM_run", "-o", str(work / "uasm.vvp"),
             str(wrapper)], work, work / "assemble-build.log")
    command(["/usr/bin/vvp", str(work / "uasm.vvp")], work, work / "assemble.log")
    keep_inst = {"uctl_inst.log", "dsw_inst.log"} | {f"upu{i}_inst.log" for i in range(8)}
    keep_names = TOURNAMENT_TRACE_FILES
    if "WAVE_VCD_DISABLE" in defines:
        with tempfile.TemporaryDirectory(prefix="codex_ah20_network_", dir="/tmp") as tmp:
            sim = Path(tmp)
            (sim / "run").mkdir()
            (sim / "run/in").symlink_to(work / "run/in", target_is_directory=True)
            out = sim / "run/out"
            out.mkdir()
            for prefix in ("", "upt1_", "upt2_", "upt3_"):
                for family, count in (("di", 38), ("do", 74)):
                    for i in range(count):
                        name = f"{prefix}dsw_{family}{i}.log"
                        if name not in keep_names:
                            (out / name).symlink_to("/dev/null")
                if prefix:
                    for name in keep_inst:
                        (out / (prefix + name)).symlink_to("/dev/null")
            try:
                command(sim_argv, sim, work / "simulation.log")
            finally:
                for path in out.iterdir():
                    if path.name in keep_names and path.is_file() and not path.is_symlink():
                        shutil.copy2(path, work / "run/out" / path.name)
    else:
        command(sim_argv, work, work / "simulation.log")
    identity = {"simulator": simulator, "simulator_path": str(binary),
                "define_hw": defines, "continuous_ready": True}
    if simulator == "verilator":
        notes = subprocess.run(["/usr/bin/readelf", "-n", str(binary)],
                               check=True, text=True, capture_output=True).stdout
        found = re.search(r"Build ID:\s*(\w+)", notes)
        identity["simulator_build_id"] = found.group(1) if found else None
    return identity


def stream(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) != 4:
            raise ValueError(f"无效日志行：{path.name}: {line}")
        if fields[1] == "1":
            if fields[3] != "1":
                raise ValueError(f"本例需要连续ready：{path.name} cycle={fields[0]}")
            cycle = int(fields[0])
            if cycle in result:
                raise ValueError(f"重复日志周期：{path.name} cycle={cycle}")
            result[cycle] = int(fields[2], 16)
    return result


def check_local(work, info, expected, standard, reference_name):
    rows, cols, k = (info[key] for key in ("rows", "cols", "k"))
    shape_check(rows, cols, k)
    n = rows * cols
    tournament = info["writeback_profile"] == PROFILE
    workers = min(rows, 4) if tournament else 1
    params = read_hex(work / "run/out/ah20_parameters.txt")
    if len(params) != 11 or params[:7] != [rows, cols, k, workers, 0, 0, int(tournament)]:
        raise ValueError(f"本地 TopK 镜像的形状或核数不符：{params}")
    errors = []
    if (any(not 0 < words <= 1024 for words in (params[7], params[8]))
            or not 0 < params[10] <= (511 if tournament else 1024)
            or (not 0 < params[9] <= 511 if tournament else params[9] != 0)):
        errors.append("Heavy、DSW 或 UCTL 的有效程序长度不符")
    if tournament:
        images = {f"upu{w}_{kind}_iram_init.hex": params[index]
                  for w in range(workers) for kind, index in (("cp", 7), ("dp", 8))}
        images.update({"dsw_iram_init.hex": params[9], "uctl_iram_init.hex": params[10]})
        for name, used in images.items():
            image = read_hex(work / "run/in" / name)
            if used != max((i+1 for i, word in enumerate(image) if word), default=0):
                errors.append(f"{name} 的有效字数与声明不符")
    console = (work / "simulation.log").read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time", console, re.IGNORECASE):
        errors.append("模型未正常完成或输入装载错误")
    input_image = read_hex(work / "run/in/udm_mb0_init.hex")
    output_image = read_hex(work / "run/in/udm_mb1_init.hex")
    if len(input_image) != 1024 or output_image != [OUTPUT_SENTINEL] * 1024:
        errors.append("MB0 镜像长度或 MB1 初态哨兵不符")

    src = {i: stream(work / f"run/out/dsw_di{i}.log") for i in range(38)}
    sources = set(range(2*workers)) | set(range(20,20+workers))
    unexpected = [i for i, values in src.items() if values and i not in sources]
    if unexpected:
        errors.append(f"未使用的 DSW 输入存在事务：{unexpected}")
    reads = {}
    writes = stream(work / "run/out/dsw_do48.log")
    data = stream(work / "run/out/dsw_do49.log")
    allowed = {48: {2+2*w for w in range(workers)}, 49: {1+2*w for w in range(workers)}}
    destinations = {48: writes, 49: data}
    accounted_writes = set()
    bank_conflicts = 0
    for worker in range(workers):
        row_first, row_limit = rows*worker//workers, rows*(worker+1)//workers
        read_port, rx_port = 26+3*worker, 2*worker
        lane_data = src[2*worker]
        lane_addresses = src[2*worker+1]
        lane_writes = {cycle: writes[cycle] for cycle in lane_data if cycle in writes}
        lane_reads = {cycle: address for cycle, address in lane_addresses.items() if cycle not in lane_data}
        if list(lane_reads.values()) != list(range(0x400+row_first*cols,0x400+row_limit*cols)):
            errors.append(f"Heavy {worker} 的 MB0 地址有错序、重复或缺失")
        returned = {cycle+2: input_image[address-0x400] for cycle, address in lane_reads.items()
                    if 0 <= address-0x400 < len(input_image)}
        if returned != src[20+worker]:
            errors.append(f"Heavy {worker} 的 MB0 实际 MRD 数据、数量或相位错误")
        if ((lane_reads | lane_writes) != lane_addresses
                or any(data.get(cycle) != value for cycle, value in lane_data.items())):
            errors.append(f"Heavy {worker} 的 TX 发布与实际读写端口事务不对应")
        if list(lane_writes.values()) != list(range(0x800+2*row_first*k,0x800+2*row_limit*k)):
            errors.append(f"Heavy {worker} 的 MB1 地址有错序、重复、缺失或触及哨兵")
        overlaps = len(accounted_writes & lane_data.keys()) + len(reads.keys() & lane_reads.keys())
        if overlaps:
            errors.append(f"Heavy {worker} 在同一 Bank 发生同拍争用")
        bank_conflicts += overlaps
        accounted_writes.update(lane_data)
        reads.update(lane_reads)
        allowed.update({rx_port:{21+worker}, read_port:{2+2*worker}})
        destinations[read_port] = lane_reads
        if tournament:
            destinations[rx_port] = returned
    if tournament:
        for port in MODEL_DO_PORTS:
            if stream(work / f"run/out/dsw_do{port}.log") != destinations.get(port, {}):
                errors.append(f"DSW 目的端口 DO{port} 的实际事务不符")
    elif stream(work / "run/out/dsw_do26.log") != reads:
        errors.append("MB0 实际读口与 Heavy 发布不符")
    if writes.keys() != data.keys() or accounted_writes != writes.keys():
        errors.append("业务 MWA/MWD 存在不同拍、缺失或额外事务")

    route_image = read_hex(work / "run/in/dsw_iram_init.hex")
    route = 0
    executed = {port: {} for port in destinations}
    for line in (work / "run/out/dsw_inst.log").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        cycle, pc, code = line.split()
        cycle, pc, code = int(cycle), int(pc), int(code, 16)
        if pc >= len(route_image) or route_image[pc] != code:
            errors.append("实际执行的 DSW 指令与装配镜像不符")
            break
        if tournament:
            for port, transactions in executed.items():
                source = ((route >> (6*port)) & 63)-1
                if source in src and cycle in src[source]:
                    transactions[cycle] = src[source][cycle]
        dest = (code >> 32) & 31
        if not code >> 63 and (code >> 37) & 31 == 0 and 16 <= dest <= 29:
            shift = (dest-16)*32
            route = (route & ~(0xffffffff << shift)) | ((code & 0xffffffff) << shift)
            if any(((route >> (6*i)) & 63) not in ({0} | allowed.get(i, set())) for i in range(74)):
                errors.append("DSW 配置启用了未使用的目的端口")
                break
        if not tournament:
            for port, transactions in executed.items():
                source = ((route >> (6*port)) & 63)-1
                if source in src and cycle in src[source]:
                    transactions[cycle] = src[source][cycle]
    if executed != destinations:
        errors.append("实际执行的分时路由与端口日志不符")

    target = expected if reference_name == "cmodel" else standard
    if sorted(writes.values()) != list(range(0x800, 0x800+2*rows*k)):
        errors.append("MB1 业务区未完整交错写入或触及哨兵")
    actual = {}
    extra = 0
    for cycle, address in writes.items():
        offset = address-0x800
        if offset in actual or not 0 <= offset < len(target):
            extra += 1
        if cycle in data:
            actual[offset] = (cycle+1, data[cycle])
    extra += len(data.keys()-writes.keys())
    missing = sum(i not in actual for i in range(len(target)))
    mismatched = sum(i in actual and actual[i][1] != v for i, v in enumerate(target))
    if extra or missing or mismatched:
        errors.append(f"业务输出错 {mismatched}，缺 {missing}，多 {extra}")
    model_diffs = sum(a != b for a,b in zip(expected,standard))
    upu_diffs = sum(i in actual and actual[i][1] != v for i,v in enumerate(standard))
    if model_diffs or upu_diffs:
        errors.append(f"原位型或稳定列号与独立 C 不一致：cmodel {model_diffs}，UPU {upu_diffs}")
    uctl_cycles = [int(line.split()[0]) for line in (work / "run/out/uctl_inst.log").read_text().splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
    start = uctl_cycles[0] if uctl_cycles else None
    end = max(writes)+1 if writes else None
    first = min(writes)+1 if writes else None
    if end is not None and (not uctl_cycles or uctl_cycles[-1] < end+8 or
                            max(reads,default=0) > end or max(data,default=0) > end):
        errors.append("末写后的静默观察不足或仍有访存")
    delay = end-start if end is not None and start is not None else None
    per_word = delay/n if delay is not None else None
    limit = (45 if tournament else 79.5) if (rows,cols,k) == (16,16,8) else None
    if limit is not None and (per_word is None or per_word*workers >= limit):
        errors.append(f"默认规模等效单核周期未低于 {limit:g}")
    if tournament and (rows,cols,k) == (16,16,8) and (delay is None or delay > 4000):
        errors.append("默认规模端到端超过 4000 拍")
    numeric_errors = [abs(f32(a)-f32(b)) for a,b in zip(expected[::2],standard[::2]) if a != b]
    return {"pass": not errors, "errors": errors, "reference": reference_name,
            "bit_match": len(target)-missing-mismatched, "bit_mismatch": mismatched,
            "extra_beats": extra, "missing_beats": missing, "actual": actual,
            "raw_reads": len(reads), "memory_reads": len(reads), "memory_writes": len(writes),
            "bank_conflicts": bank_conflicts,
            "output_writes": len(writes), "model_vs_standard_differences": model_diffs,
            "upu_vs_standard_differences": upu_diffs, "max_abs_error": max(numeric_errors,default=0),
            "upu_count": workers, "heavy_count": workers, "medm_count": 0, "alu_count": workers,
            "input_num": n, "e2e_start": start, "e2e_end": end,
            "e2e_delay": delay, "e2e_throughput": per_word,
            "net_throughput": (end-first)/n if end is not None else None,
            "instruction_words": params[7:], "observation": "实际 DSW 输出及执行路由，写接受为下一拍"}


def check(work, info, expected, standard, reference_name):
    if info["writeback_profile"] in (PROFILE, SELECTION_PROFILE):
        return check_local(work, info, expected, standard, reference_name)
    rows, cols, k = (int(info[x]) for x in ("rows", "cols", "k"))
    shape_check(rows, cols, k)
    p, workers = 1 << (k - 1).bit_length(), min(rows, 4)
    legacy = info["writeback_profile"] == LEGACY_PROFILE
    if not legacy and p >= 8 and cols <= 2 * p:
        p = 1 << (cols - 1).bit_length()
    errors = []
    params = read_hex(work / "run/out/ah20_parameters.txt")
    if len(params) != 11 or params[:5] != [rows, cols, k, workers, p]:
        raise ValueError(f"实际装配参数不符：{params}")
    if any(x > 1024 for x in params[7:]):
        errors.append("指令镜像超出1024字")
    console = (work / "simulation.log").read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
            console, re.IGNORECASE):
        errors.append("模型未正常完成或输入装载错误")
    state = [read_hex(work / f"run/in/udm_mb{b}_init.hex") for b in range(10)]
    if any(len(bank) != 1024 for bank in state):
        raise ValueError("UDM镜像长度必须为1024字")
    if any(any(bank) for bank in state[2:]):
        errors.append("工作区初态应为零，不允许预置候选")
    if state[1] != [0 if legacy else OUTPUT_SENTINEL] * 1024:
        errors.append("输出区初态与此版本的空值约定不符")
    src = {i: stream(work / f"run/out/dsw_di{i}.log")
           for i in set(range(16)) | set(range(22, 30))}
    route = sum((v & 0xffffffff) << (32 * i) for i, v in
                enumerate(read_hex(work / "run/in/dsw_iram_init.hex")[:14]))
    wanted = {}
    for w in range(4):
        port = 2 + 2 * w
        wanted.update({24 + 3 * port + 2: 2 * w, 24 + 3 * port: 2 * w + 1,
                       24 + 3 * port + 1: 8 + 2 * w, 8 + 2 * w: 20 + port,
                       9 + 2 * w: 21 + port, 1 + 2 * w: 9 + 2 * w})
    for dest in range(74):
        if (route >> (6 * dest)) & 63 != (wanted[dest] + 1 if dest in wanted else 0):
            errors.append(f"DSW DO{dest}路由不符")
    events = {}
    for w in range(4):
        for cycle, addr in src[2 * w].items():
            events.setdefault(cycle + 1, []).append(("read", w, addr, None, cycle))
        for cycle, addr in src[2 * w + 1].items():
            events.setdefault(cycle + 1, []).append(("write", w, addr, src[8 + 2 * w].get(cycle), cycle))
    raw_reads, output_writes = [], []
    row_writes = {r: [] for r in range(rows)}
    want_mrd = {i: {} for i in range(22, 30)}
    memory_reads = memory_writes = 0
    for accepted, entries in sorted(events.items()):
        uses, decoded = {}, []
        for kind, w, addr, value, original in entries:
            mode, offset = (addr >> 26) & 3, addr & 1023
            banks = [b for b in range(16) if addr & (1 << (10 + b))]
            if addr >> 28 or not banks:
                errors.append(f"无效地址0x{addr:08x} @{original}")
                continue
            if kind == "write":
                memory_writes += 1
                if mode != 0 or len(banks) != 1:
                    errors.append(f"写事务必须为单播 @{original}")
                    continue
                if value is None:
                    errors.append(f"写地址无同拍数据 @{original} worker={w}")
            else:
                memory_reads += 1
                if mode == 0 and banks == [0]:
                    if offset >= rows * cols or (offset // cols) % 4 != w:
                        errors.append(f"原始读取地址/分工错误 @{original}: {offset}")
                    raw_reads.append((offset, original, w))
                elif not (mode == 3 and banks == [2 + 2 * w, 3 + 2 * w] and offset < 2 * p):
                    errors.append(f"非约定读取 @{original}: 0x{addr:08x}")
            for bank in banks:
                uses.setdefault(bank, []).append((kind, w))
            decoded.append((kind, w, banks, offset, value, original))
        for bank, requests in uses.items():
            if len(requests) > 1:
                errors.append(f"同bank请求冲突 cycle={accepted} bank={bank}: {requests}")
        for kind, w, banks, offset, value, original in decoded:
            if kind == "write":
                bank = banks[0]
                if bank >= len(state) or (bank != 1 and
                        not (bank in (2 + 2 * w, 3 + 2 * w) and offset < 2 * p)):
                    errors.append(f"越界写 bank={bank} offset={offset}")
                    continue
                if value is not None:
                    state[bank][offset] = value
                if bank == 1:
                    output_writes.append((accepted, offset, value, w))
                    row = offset // (2 * k)
                    if offset >= 2 * rows * k or row % 4 != w:
                        errors.append(f"输出地址/分工错误 offset={offset} worker={w}")
                    elif row in row_writes:
                        row_writes[row].append(offset)
            else:
                for bank in banks:
                    if bank < len(state):
                        port = 2 + 2 * w if banks == [0] else bank
                        want_mrd[20 + port][original + 2] = state[bank][offset]
    for port, want in want_mrd.items():
        got = src[port]
        missing, extra = set(want) - set(got), set(got) - set(want)
        wrong = [c for c in want.keys() & got.keys() if want[c] != got[c]]
        if missing or extra or wrong:
            errors.append(f"DI{port}实际存储返回不符：缺{len(missing)} 多{len(extra)} 错{len(wrong)} 首错{wrong[:4]}")
    counts = {}
    for offset, _, _ in raw_reads:
        counts[offset] = counts.get(offset, 0) + 1
    if set(counts) != set(range(rows * cols)) or any(x != 1 for x in counts.values()):
        errors.append("原始输入未恰好读取一次")
    target = expected if reference_name == "cmodel" else standard
    actual, extra = {}, 0
    for cycle, offset, value, _ in output_writes:
        if offset >= len(target) or offset in actual:
            extra += 1
        actual[offset] = (cycle, value)
    missing = sum(i not in actual for i in range(len(target)))
    mismatches = sum(i in actual and actual[i][1] != v for i, v in enumerate(target))
    for row in range(rows):
        if row_writes[row] != list(range(row * 2 * k, (row + 1) * 2 * k)):
            errors.append(f"第{row}行输出顺序或数量不符")
    if mismatches or missing or extra:
        errors.append(f"最终输出错{mismatches} 缺{missing} 多{extra}")
    model_diffs = sum(a != b for a, b in zip(expected, standard))
    upu_diffs = sum(i in actual and actual[i][1] != v for i, v in enumerate(standard))
    if model_diffs or upu_diffs:
        errors.append(f"正常输入与独立C不一致：cmodel差{model_diffs} UPU差{upu_diffs}")
    end = max((c for c, _, _, _ in output_writes), default=None)
    first = min((c for c, _, _, _ in output_writes), default=None)
    start = next((int(s.split()[0]) for s in (work / "run/out/uctl_inst.log").read_text().splitlines()
                  if s.strip() and not s.lstrip().startswith("#")), None)
    if end is not None:
        if max(events, default=end) > end:
            errors.append("最后业务写回后仍有访存")
        for w in range(workers):
            if any(c > end + 8 for c in src[8 + 2 * w]):
                errors.append(f"Medm{w+4}未排空")
    complete = missing == 0 and extra == 0 and len(output_writes) == len(target)
    delay = end - start if complete and end is not None and start is not None else None
    error = max((abs(f32(expected[i]) - f32(standard[i])) for i in range(0, len(expected), 2)), default=0)
    return {"pass": not errors, "errors": errors, "reference": reference_name,
            "bit_match": len(target) - missing - mismatches, "bit_mismatch": mismatches,
            "extra_beats": extra, "missing_beats": missing, "actual": actual,
            "raw_reads": len(raw_reads), "memory_reads": memory_reads, "memory_writes": memory_writes,
            "output_writes": len(output_writes), "model_vs_standard_differences": model_diffs,
            "upu_vs_standard_differences": upu_diffs, "max_abs_error": error,
            "upu_count": 2 * workers, "heavy_count": workers, "medm_count": workers,
            "alu_count": 3 * workers, "input_num": rows * cols, "e2e_start": start,
            "e2e_end": end, "e2e_delay": delay,
            "e2e_throughput": delay / (rows * cols) if delay is not None else None,
            "net_throughput": (end - first) / (rows * cols)
                if end is not None and first is not None and rows * cols > 0 else None,
            "instruction_words": params[7:],
            "observation": "源DI配对、静态路由、实际MRD；UDM写接受=源DI+1"}


def report_text(work, info, result, expected, standard):
    lines = [f"{CASE}：FP32 {info['rows']}x{info['cols']} TopK k={info['k']}",
             f"root : {work}", f"reference : {result['reference']}", "",
             "=== NUMERICAL ===",
             f"model vs C bits: {result['model_vs_standard_differences']} differences",
             f"UPU vs C bits  : {result['upu_vs_standard_differences']} differences",
             f"max abs error : {result['max_abs_error']:.9g} (cmodel vs standard C)", "",
             ("=== PERFORMANCE (Heavy / UPT0) ===" if info["writeback_profile"] in (PROFILE, SELECTION_PROFILE)
              else "=== PERFORMANCE (Heavy + Medm / UPT0) ==="),
             "dtype          : fp32",
             f"alu count      : {result['alu_count']} ({result['heavy_count']} Heavy + {result['medm_count']} Medm; {result['upu_count']} UPU cores)",
             f"input num      : {result['input_num']} FP32 elements; {len(expected)//2} output pairs",
             f"net throughput : {result['net_throughput']:.4g} cyc/input (最终输出区间，按原始输入数归一化)"
                 if result["net_throughput"] is not None else "net throughput : N/A",
             f"per-alu ii     : {result['net_throughput'] * result['alu_count']:.4g} alu*cyc/input"
                 if result["net_throughput"] is not None and result["alu_count"] > 0 else "per-alu ii     : N/A",
             f"e2e start      : cyc={result['e2e_start']} (UCTL first inst)",
             f"e2e end        : cyc={result['e2e_end']} (last bank1 write accepted; source DI+1)",
             f"e2e delay      : {result['e2e_delay']} cycles",
             f"e2e throughput : {result['e2e_throughput']:.4g} cyc/input"
                 if result["e2e_throughput"] is not None else "e2e throughput : N/A",
             f"per-alu e2e    : {result['e2e_throughput'] * result['alu_count']:.4g} alu*cyc/input"
                 if result["e2e_throughput"] is not None else "per-alu e2e    : N/A",
             f"raw reads      : {result['raw_reads']}",
             f"output writes  : {result['output_writes']}", "",
             "=== SUMMARY ===", f"bit_match     : {result['bit_match']}",
             f"bit_mismatch  : {result['bit_mismatch']}", f"extra_beats   : {result['extra_beats']}",
             f"missing_beats : {result['missing_beats']}", f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}"]
    if result["errors"]:
        lines += ["", "检查错误：", *result["errors"]]
    lines += ["", "RUN CONFIG: " + json.dumps(info, ensure_ascii=False, sort_keys=True),
              "", "word\tkind\tcycle\tmodel_hex\tUPU_hex\tstandard_hex"]
    for i, (m, std) in enumerate(zip(expected, standard)):
        cycle, value = result["actual"].get(i, (None, None))
        lines.append(f"{i}\t{'value' if i%2==0 else 'index'}\t{cycle}\t{m:08x}\t"
                     + ("NA" if value is None else f"{value:08x}") + f"\t{std:08x}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="参数化Top-K，正常有限FP32输入")
    ap.add_argument("root", nargs="?", help="重放已有运行")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--cols", type=int, default=16)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, help="兼容总输入数，必须等于rows*cols")
    ap.add_argument("--distribution", choices=["regular", "random", "ties", "ascending", "edges"], default="regular")
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel")
    ap.add_argument("--c-model-root", type=Path, default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT / "app/c_model")
    ap.add_argument("-simulator", "--simulator", choices=["iverilog", "verilator"], default="iverilog")
    ap.add_argument("-defineHW", dest="define_hw", action="append", default=[])
    ap.add_argument("--no-perf", action="store_true")
    ap.add_argument("--keep-case-report", action="store_true",
                    help="只保存本次运行报告，不覆盖用例目录bitmatch.txt，供独立并行运行使用")
    args = ap.parse_args()
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("需要cbb_alul_ops_r0p4原语模型")
    if args.run:
        rows, cols, k = args.rows, args.cols, args.k
        shape_check(rows, cols, k)
        if args.n is not None and args.n != rows * cols:
            raise ValueError("--n与rows*cols不符")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work = (args.run_dir or ROOT / "run/compiler-ai/aihot" / CASE / stamp).resolve()
        work.mkdir(parents=True, exist_ok=False)
        (work / "run/in").mkdir(parents=True)
        (work / "run/out").mkdir()
        source = snapshot(work)
        rng = random.Random(args.seed)
        if args.distribution == "ties":
            tied = [u32(3.0), u32(3.0), u32(-0.0), u32(0.0), u32(-2.0)]
            raw = [tied[j % len(tied)] for _ in range(rows) for j in range(cols)]
        elif args.distribution == "edges":
            words = [0xff800000, 0xff7fffff, 0x80000001, 0x80000000, 0, 1,
                     0x7f7fffff, 0x7f800000, 0, 0x80000000, 0xc0400000]
            raw = [words[(j + r*4) % len(words)] for r in range(rows) for j in range(cols)]
        elif args.distribution == "ascending":
            raw = [u32(float(j - cols // 2)) for _ in range(rows) for j in range(cols)]
        elif args.distribution == "regular":
            raw = [u32((i % 17 - 8) * 0.125) for i in range(rows * cols)]
        else:
            raw = [u32(rng.uniform(-8, 8)) for _ in range(rows * cols)]
        write_hex(work / "run/in/udm_mb0_init.hex", raw + [0] * (1024 - len(raw)))
        for bank in range(1, 10):
            fill = OUTPUT_SENTINEL if bank == 1 else 0
            write_hex(work / f"run/in/udm_mb{bank}_init.hex", [fill] * 1024)
        info = {"case": CASE, "writeback_profile": PROFILE, "rows": rows, "cols": cols, "k": k,
                "n": rows * cols, "distribution": args.distribution, "seed": args.seed,
                "c_model_root": str(model), "source": str(source), "entry": "case --run"}
        expected, standard = reference(work, source, model, raw, rows, cols, k)
        print(f"case artifacts : {work}", flush=True)
        (work / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        info.update(simulate(work, rows, cols, k, args.simulator, args.define_hw))
        (work / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif args.root or args.run_dir:
        work = (args.run_dir or Path(args.root)).resolve()
        info = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
        if info.get("case") != CASE or info.get("writeback_profile") not in (
                PROFILE, SELECTION_PROFILE, NETWORK_PROFILE, LEGACY_PROFILE):
            raise ValueError("旧运行请使用原归档检查器，保留原身份")
        expected = read_hex(work / "run/out/cmodel.hex")
        standard = read_hex(work / "run/out/standard.hex")
        print("重放原运行输入、参考和日志，不代表重新运行当前源码。")
    else:
        public_root = Path.cwd().resolve()
        if not (public_root / "run/in").is_dir():
            public_root = ROOT
        params = read_hex(public_root / "run/out/ah20_parameters.txt")
        if len(params) != 11:
            raise ValueError("公共装配参数格式不符")
        rows, cols, k = params[:3]
        shape_check(rows, cols, k)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work = ROOT / "run/compiler-ai/aihot" / CASE / (stamp + "-public")
        work.mkdir(parents=True, exist_ok=False)
        shutil.copytree(public_root / "run/in", work / "run/in")
        (work / "run/out").mkdir()
        profile = PROFILE if params[6] == 1 else SELECTION_PROFILE
        traces = TOURNAMENT_TRACE_FILES if profile == PROFILE else TRACE_FILES
        for name in traces | {"ah20_parameters.txt"}:
            shutil.copy2(public_root / "run/out" / name, work / "run/out" / name)
        log = Path(os.environ.get("PUT_CASE_LOG") or public_root / "run/out/run_sim.log").resolve()
        if not log.is_relative_to(public_root):
            raise ValueError("公共日志不属于本次运行目录")
        shutil.copy2(log, work / "simulation.log")
        source = snapshot(work)
        raw = read_hex(work / "run/in/udm_mb0_init.hex")[:rows * cols]
        expected, standard = reference(work, source, model, raw, rows, cols, k)
        info = {"case": CASE, "writeback_profile": profile, "rows": rows, "cols": cols,
                "k": k, "n": rows * cols, "entry": "public", "public_root": str(public_root),
                "execution_root": str(public_root), "source": str(source), "c_model_root": str(model)}
        existing_info = public_root / "inputs.json"
        if existing_info.is_file():
            execution = json.loads(existing_info.read_text(encoding="utf-8"))
            if execution.get("case") == CASE:
                for name in ("simulator", "simulator_path", "simulator_build_id", "define_hw", "continuous_ready"):
                    if name in execution:
                        info[name] = execution[name]
        print(f"公共checker核对实际运行：{public_root}；本步骤不重新仿真。")
        (work / "inputs.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = check(work, info, expected, standard, args.reference)
    text = report_text(work, info, result, expected, standard)
    (work / "check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (work / "bitmatch.txt").write_text(text, encoding="utf-8")
    if not args.keep_case_report:
        Path(__file__).with_name("bitmatch.txt").write_text(text, encoding="utf-8")
    visible = text.split("\nRUN CONFIG:")[0]
    if args.no_perf:
        visible = re.sub(r"=== PERFORMANCE.*?=== SUMMARY ===", "=== SUMMARY ===", visible, flags=re.S)
    print(visible, end="")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}\nRESULT        : FAIL")
        raise SystemExit(1)
