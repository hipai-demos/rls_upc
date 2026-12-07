#!/usr/bin/env python3
"""ah17 FP32 MaxPool运行与检查，模型源码根目录由参数或环境提供。

修订 2026-11-10：默认仅UPT1七核II1，完整16窗；旧II60仅用归档源码与checker重放。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-05：默认规模调整为8行×8列，同步参考、镜像与全量检查。
修订 2026-11-09：供数间隔调整为60拍，运行身份记录对应参数。Codex。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-09：Heavy/UPT0和Medm/UPT1分别验收，核对原值镜像、全部写事务和实际输入II。
修订 2026-11-03：检查真实 UDM 写回/读回，观察使用 DI；完整算子尚未运行。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
修订 2026-11-05：net 按原始输入工作量归一化，使用 cyc/input。
"""
from __future__ import annotations
import prog_hex

import atexit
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

def _scratch(name):
    base = Path(tempfile.mkdtemp(prefix="u2-"))
    atexit.register(shutil.rmtree, base, True)
    return base / str(name)

def _release_or_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parent, *here.parents):
        if (p / "run_all.py").is_file() and (p / "run").is_dir():
            return p
    return here.parents[2]

ROOT = _release_or_repo_root()
SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
CASE = "ah17_maxpool2d"
WRITEBACK_PROFILE = "udm_single_ii1_maxpool_v5"
ROWS = 8
COLS = 8
INPUTS = ROWS * COLS
OUTPUTS = (ROWS // 2) * (COLS // 2)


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
    route_words = prog_hex.words(work, "dsw", upt=prog_hex.upt_index(prefix))[:14]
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
                                timeout=900)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def inputs(n: int, distribution: str, seed: int) -> tuple[list[int],list[int]]:
    rng=random.Random(seed)
    a=[u32((i%17-8)*0.125) for i in range(INPUTS)] if distribution=="regular" else [u32(rng.uniform(-8,8)) for _ in range(INPUTS)]
    if distribution=="random":
        windows=[
            [0x7fc12345,u32(0.0),u32(1.0),0x7f800000],
            [0xff800000]*4,
            [0x80000000,0,0x80000000,0],
            [u32(-4.0),u32(-1.0),u32(-1.0),u32(-2.0)],
            [u32(2.0),0x7fc23456,u32(3.0),u32(3.0)],
            [u32(1.0),0x7f800000,0x7f800000,0xff800000],
            [0x80000001,1,2,0x80000002],
            [0xffc12345,u32(2.0),u32(3.0),u32(4.0)]]
        for wi,values in enumerate(windows):
            row,col=(wi//(COLS//2))*2,(wi%(COLS//2))*2
            positions=[row*COLS+col,row*COLS+col+1,(row+1)*COLS+col,(row+1)*COLS+col+1]
            for p,v in zip(positions,values):a[p]=v
    return a,[0]*INPUTS

def reference(model: Path, work: Path, a: list[int], b: list[int], n: int) -> tuple[list[int],list[int]]:
    case_dir=Path(__file__).resolve().parent;so=work/"reference.so"
    command(["/usr/bin/gcc","-std=c11","-O2","-shared","-fPIC","-fno-fast-math","-ffp-contract=off",
             "-DAIHOT_NO_MAIN","-I",str(model/"include"),str(case_dir/f"{CASE}.c"),
             str(case_dir/f"{CASE}_cmodel.c"),*[str(model/"src"/src) for src in SOURCES],"-lm","-o",str(so)],
            work,work/"reference-build.log")
    lib=ct.CDLL(str(so));aa=(ct.c_uint32*INPUTS)(*a);yy=(ct.c_uint32*OUTPUTS)()
    fn=lib.maxpool2d_fp32_cmodel;fn.argtypes=[ct.POINTER(ct.c_uint32)]*2+[ct.c_int]*8;fn.restype=None
    fn(aa,yy,1,1, ROWS, COLS,2,2,2,2);expected=list(yy)
    fy=(ct.c_uint32*OUTPUTS)();fn=lib.maxpool2d_fp32;fn.argtypes=[ct.POINTER(ct.c_float)]*2+[ct.c_int]*8;fn.restype=None
    fn(ct.cast(aa,ct.POINTER(ct.c_float)),ct.cast(fy,ct.POINTER(ct.c_float)),1,1, ROWS, COLS,2,2,2,2)
    standard=list(fy);write_hex(work/"run/out/cmodel.hex",expected);write_hex(work/"run/out/standard.hex",standard)
    return expected,standard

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
        f'`include "./app/aihot/{CASE}/{CASE}.v"\n'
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
                if "Reached max sim time" in (work/"simulation.log").read_text(encoding="utf-8"):
                    raise RuntimeError("模型达到全局时间上限，未由UCTL自主结束")
            finally:
                for p in out_dir.iterdir():
                    base_name=p.name
                    for prefix in ("upt1_","upt2_","upt3_"):
                        if base_name.startswith(prefix):base_name=base_name[len(prefix):];break
                    if p.is_file() and p.name in {base_name, "upt1_"+base_name} and (base_name in {"upu0_inst.log","upu1_inst.log","upu2_inst.log","upu3_inst.log","upu4_inst.log","upu5_inst.log","upu6_inst.log","upu7_inst.log","uctl_inst.log","dsw_inst.log"} or
                                        base_name in {f"dsw_di{x}.log" for x in (*range(16),20,21,30)} or
                                        base_name in {f"dsw_do{x}.log" for x in (2,4,6,7,26,29,51,52)}):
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


def public_run(model: Path) -> tuple[Path, dict, list[int], list[int]]:
    """公共入口已完成装配和仿真；读取实际镜像，调用本用例独立 C/cmodel。"""
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir() or not (public_root / "run/out").is_dir():
        public_root = ROOT
    parameters = read_hex(public_root / "run/out/ah17_parameters.txt")
    if len(parameters) != 4 or parameters != [INPUTS,0,1,1]:
        raise ValueError(f"ah17 本次装配参数不符：{parameters}")
    n = parameters[0]
    log = Path(os.environ.get("PUT_CASE_LOG") or public_root / "run/out/run_sim.log").resolve()
    if not log.is_relative_to(public_root):
        raise ValueError(f"模型日志不属于本次运行目录：{log}")
    console = log.read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time", console, re.IGNORECASE):
        raise ValueError("本次模型未正常启动/结束或输入装载出错")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    work = _scratch(stamp)
    work.mkdir(parents=True, exist_ok=False)
    for relative in ("run/in", "run/out"):
        shutil.copytree(public_root / relative, work / relative,
                        ignore=shutil.ignore_patterns("*.vcd"))
    shutil.copy2(log, work / "simulation.log")
    case_dir = Path(__file__).resolve().parent
    for name in (f"{CASE}.v", f"{CASE}.c", f"{CASE}_cmodel.c", f"{CASE}_check.py"):
        shutil.copy2(case_dir / name, work / name)
    images = {}
    for index in [0,1]:
        images[index] = prog_hex.words(work, "udm", upt=0, index=index)
        if len(images[index]) != 1024:
            raise ValueError(f"本次 UDM bank{index} 镜像长度应为 1024")
    a = [0] * INPUTS
    for q in range(OUTPUTS):
        row, col = 2 * (q // (COLS // 2)), 2 * (q % (COLS // 2))
        positions = [row * COLS + col, row * COLS + col + 1, (row + 1) * COLS + col, (row + 1) * COLS + col + 1]
        for j, position in enumerate(positions):
            a[position] = images[0][4 * q + j]
    b = [0] * n
    if images[0] != images[1]:
        raise ValueError("MaxPool 的原始窗口副本不一致")
    write_hex(work / "run/in/a.hex", a)
    write_hex(work / "run/in/b.hex", b)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": n, "entry": "public",
            "rows": ROWS, "cols": COLS, "kh": 2, "kw": 2, "sh": 2, "sw": 2, "upt_count": 1, "active_upt": 1,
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


def inspect_implementation(work: Path, target: list[int], standard: list[int], upt: int) -> dict:
    if upt!=1:raise ValueError("旧Heavy方案只保留历史，当前默认入口仅验收UPT1/II1")
    prefix="upt1_"
    spec=dict(count=OUTPUTS,bank=4,port=9,address_di=7,data_di=21)
    routes=((6,13),(7,1),(29,6))
    wb = inspect_output(work, [spec], [target], beats, extra_routes=routes, prefix=prefix)
    actual = wb["write_stream"]
    mismatches = [(i, f"{e:08x}", f"{v:08x}")
                  for i, (e, (_,v)) in enumerate(zip(target, actual)) if e != v]
    requests = beats(work / f"run/out/{prefix}dsw_di0.log")
    intervals = sorted({b[0]-a[0] for a,b in zip(requests,requests[1:])})
    target_ii = 1
    input_ok = len(requests) == INPUTS and intervals == [target_ii]
    uctl = work / f"run/out/{prefix}uctl_inst.log"
    start = next((int(line.split()[0]) for line in uctl.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.startswith("#")), None)
    function_ok = wb["pass"] and not mismatches and len(actual) == OUTPUTS
    end = wb["write_last_cycle"] if function_ok else None
    delay = end-start if start is not None and end is not None else None
    interval = wb["mean_cycles_per_write_output"]
    return {"name": "Medm / UPT1", "upt": upt,
            "upu_count": 7,
            "resources": "4 Heavy + 3 Medm，原值读取直接业务写回",
            "input_count": len(requests), "input_intervals": intervals, "target_ii": target_ii,
            "function_pass": function_ok, "performance_pass": input_ok,
            "pass": function_ok and input_ok, "expected": OUTPUTS, "actual": len(actual),
            "bit_match": min(OUTPUTS,len(actual))-len(mismatches), "mismatches": len(mismatches),
            "extra_beats": max(0,len(actual)-OUTPUTS), "missing_beats": max(0,OUTPUTS-len(actual)),
            "upu_standard_bit_differences": sum(v!=s for (_,v),s in zip(actual,standard)),
            "e2e_start_cycle": start, "e2e_end_cycle": end, "e2e_delay": delay,
            "e2e_throughput": delay/INPUTS if delay is not None else None,
            "net_throughput": interval*OUTPUTS/INPUTS if interval is not None else None,
            "writeback": {k:v for k,v in wb.items() if k not in ("write_stream","write_groups")},
            "write_stream": actual, "mismatch_details": mismatches}


def print_report(result: dict, work: Path, mismatches: list[tuple[int, str, str]],
                 *, show_perf: bool = True) -> None:
    print(f"{CASE}：FP32 8x8 2x2 MaxPool，默认仅Medm/UPT1、七核、II=1")
    print(f"root           : {work}")
    print(f"reference      : {result['reference']}")
    for impl in result["implementations"]:
        print()
        print(f"=== {result['reference']} vs UPU ({impl['name']}) ===")
        print(f"compare_len : {min(OUTPUTS,impl['actual'])}")
        print(f"bit_match   : {impl['bit_match']}")
        print(f"bit_mismatch: {impl['mismatches']}")
        print(f"extra_beats : {impl['extra_beats']}")
        print(f"missing_beats: {impl['missing_beats']}")
        print(f"writeback   : {impl['writeback']['pass']} / {impl['writeback']['counts']}")
        print(f"input count : {impl['input_count']} / {INPUTS}")
        print(f"input II    : {impl['input_intervals']} cyc/value，target={impl['target_ii']}")
        for error in impl["writeback"]["errors"][:6]:
            print(f"  writeback error: {error}")
        if not impl["performance_pass"]:
            print("  input error: 原始输入数量或输入间隔未达本方案目标")
        for i,e,g in impl["mismatch_details"][:6]:
            print(f"  [{i}] exp=0x{e} got=0x{g}")
        if show_perf:
            print(f"=== PERFORMANCE ({impl['name']}) ===")
            print(f"upu count      : {impl['upu_count']}")
            print(f"核型与分工     : {impl['resources']}，包含供址、比较、原值读取和业务写回")
            print("input num      : 64 values (16 windows)")
            net=impl["net_throughput"]
            print(f"net throughput : {net:.4g} cyc/input (结果流按64个原始输入归一化)"
                  if net is not None else "net throughput : N/A")
            print(f"e2e start      : cyc={impl['e2e_start_cycle']} (本UPT UCTL首指令)")
            print(f"e2e end        : cyc={impl['e2e_end_cycle']} (沿既有业务写源接受端点)"
                  if impl["e2e_end_cycle"] is not None else "e2e end        : N/A")
            delay,tp=impl["e2e_delay"],impl["e2e_throughput"]
            print(f"e2e delay      : {delay} cycles" if delay is not None else "e2e delay      : N/A")
            print(f"e2e throughput : {tp:.4g} cyc/input" if tp is not None else "e2e throughput : N/A")
    print()
    print("=== NUMERICAL (cmodel / standard C) ===")
    print(f"model vs C bits: {result['standard_bit_differences']} differences")
    print(f"UPU vs C bits  : {result['upu_standard_bit_differences']} differences")
    print(f"max abs error  : {result['max_abs_error_vs_standard']:.9g} (cmodel vs standard C)")
    print()
    print("=== SUMMARY ===")
    for key in ("bit_match","mismatches","extra_beats","missing_beats"):
        print(f"{'bit_mismatch' if key=='mismatches' else key:14}: {result[key]}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")



def write_bitmatch_txt(work: Path, info: dict, result: dict, expected: list[int],
                       standard: list[int], streams: list[list[tuple[int,int]]], summary: str) -> None:
    """每UPT独立对齐，缺失/额外输出原样记录，不拼移到下一UPT冒充数值差异。"""
    def val(x):return "NA" if x is None else f"{f32(x):.9g}"
    def hx(x):return "NA" if x is None else f"{x:08x}"
    def err(x,y):return "NA" if x is None or y is None or not math.isfinite(f32(x)) or not math.isfinite(f32(y)) else "0" if x==y else f"{abs(f32(x)-f32(y)):.9g}"
    rows=[summary.rstrip(),"","CONFIGURATION",json.dumps(info,indent=2,ensure_ascii=False),
          "","upt\tlocal_index\tglobal_index\tcycle\tmodel_hex\tupu_hex\tstandard_hex\ttarget_match\tmodel_value\tupu_value\tstandard_value\tabs_model_C\tabs_UPU_C"]
    for impl,stream in zip(result["implementations"],streams):
        upt=impl["upt"]
        for j in range(max(OUTPUTS,len(stream))):
            i=j if j<OUTPUTS else None
            m=expected[i] if i is not None else None
            s=standard[i] if i is not None else None
            g=stream[j][1] if j<len(stream) else None
            t=m if result["reference"]=="cmodel" else s
            status="extra" if t is None else "missing" if g is None else "yes" if g==t else "no"
            rows.append("\t".join([str(upt),str(j),str(i) if i is not None else "NA",
                        str(stream[j][0]) if j<len(stream) else "NA",hx(m),hx(g),hx(s),status,
                        val(m),val(g),val(s),err(m,s),err(g,s)]))
    text="\n".join(rows)+"\n"
    (work/"bitmatch.txt").write_text(text,encoding="utf-8")
    Path(__file__).with_name("bitmatch.txt").write_text(text,encoding="utf-8")

def main() -> int:
    ap = argparse.ArgumentParser(description=f"{CASE} FP32 bitmatch",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("root", nargs="?", help="重放已有运行目录；省略则检查公共流程的本次业务写入")
    ap.add_argument("--run", action="store_true")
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
    ap.add_argument("--n", type=int, default=INPUTS, help="固定8x8输入、2x2/stride2")
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel",
                    help="UPU 输出逐位比较的参考；同时报告模型与标准 C 的差异")
    ap.add_argument("--no-perf", action="store_true", help="省略性能明细输出")
    args = ap.parse_args()
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要 cbb_alul_ops_r0p4")
    if args.run:
        if args.n!=INPUTS:
            ap.error("本轮固定H=W=8, kh=kw=sh=sw=2")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work = (args.run_dir or _scratch(stamp)).resolve()
        work.mkdir(parents=True, exist_ok=False)
        (work / "run/in").mkdir(parents=True)
        (work / "run/out").mkdir(parents=True)
        a, b = inputs(args.n, args.distribution, args.seed)
        write_hex(work / "run/in/a.hex", a)
        write_hex(work / "run/in/b.hex", b)
        packed=[]
        for oh in range(ROWS // 2):
            for ow in range(ROWS // 2):
                row,col=2*oh,2*ow
                packed.extend([a[row*COLS+col],a[row*COLS+col+1],a[(row+1)*COLS+col],a[(row+1)*COLS+col+1]])
        prog_hex.put(work, "udm", packed, upt=0)
        prog_hex.put(work, "udm", packed, upt=0, index=1)
        info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": args.n,
                "distribution": args.distribution, "seed": args.seed, "rows":ROWS,"cols":COLS,"kh":2,"kw":2,"sh":2,"sw":2,"upt_count":1,"active_upt":1,
                "output_layout":"UPT1 Medm only; 16 windows; packed64 original values, no CPU max",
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
        if info["case"] != CASE or info.get("upt_count")!=1 or info.get("active_upt")!=1 or (info.get("n"), info.get("rows"), info.get("cols")) != (INPUTS, ROWS, COLS):
            raise ValueError("运行身份不符：本checker只重放本轮UPT1/II1单实现结果，不重标旧报告")
        expected = read_hex(work / "run/out/cmodel.hex")
        standard = read_hex(work / "run/out/standard.hex")
        print("重放该目录保存的本次输入和参考，不代表重新验证当前源码。")
    else:
        work, info, expected, standard = public_run(model)
    if info.get("writeback_profile") != WRITEBACK_PROFILE:
        raise ValueError("旧运行的输出/计时口径不同，请使用原归档检查器；当前入口仅检查业务写回")
    target = expected if args.reference == "cmodel" else standard
    source = prog_hex.words(work, "udm", upt=0)[:INPUTS]
    for bank in (0,6):
        mirror = prog_hex.words(work, "udm", upt=1, index=bank)
        if mirror[:INPUTS] != source:
            raise ValueError("UPT1窗口原值镜像与本次原始输入不符")
    if beats(work/"run/out/dsw_di0.log"):
        raise ValueError("默认入口不应执行旧UPT0/II60方案")
    implementations = [inspect_implementation(work,target,standard,upt) for upt in (1,)]
    streams = [impl["write_stream"] for impl in implementations]
    mismatches = [(i,e,g)
                  for upt,impl in enumerate(implementations) for i,e,g in impl["mismatch_details"]]
    diffs = [abs(f32(m)-f32(s)) for m,s in zip(expected,standard)
             if math.isfinite(f32(m)) and math.isfinite(f32(s))]
    result = {"case":CASE,"writeback_profile":WRITEBACK_PROFILE,"reference":args.reference,
              "expected":OUTPUTS,"actual":sum(impl["actual"] for impl in implementations),
              "bit_match":sum(impl["bit_match"] for impl in implementations),
              "mismatches":sum(impl["mismatches"] for impl in implementations),
              "extra_beats":sum(impl["extra_beats"] for impl in implementations),
              "missing_beats":sum(impl["missing_beats"] for impl in implementations),
              "standard_bit_differences":sum(m!=s for m,s in zip(expected,standard)),
              "upu_standard_bit_differences":sum(impl["upu_standard_bit_differences"] for impl in implementations),
              "max_abs_error_vs_standard":max(diffs,default=0),
              "implementations":implementations,"pass":all(impl["pass"] for impl in implementations)}
    report=io.StringIO()
    with redirect_stdout(report):
        print_report(result, work, mismatches, show_perf=not args.no_perf)
    print(report.getvalue(),end="")
    write_bitmatch_txt(work,info,result,expected,standard,streams,report.getvalue())
    (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}")
        print("RESULT        : FAIL")
        raise SystemExit(1)
