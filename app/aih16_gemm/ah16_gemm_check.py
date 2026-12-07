#!/usr/bin/env python3
"""ah16_gemm FP32 运行与检查，模型源码根目录由参数或环境提供。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-05：M=N=8、K=16，完整检查两路共64项。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：按用户要求改为16x16x16，单UPT启动一次、两路各8列，完整核对256项。
修订 2026-11-03：无参数读取公共流程的实际矩阵与输出；--run 保留独立输入。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
修订 2026-11-05：net 按完整乘积数归一化，与端到端统计统一使用 cyc/product。
"""
from __future__ import annotations
import prog_hex

import atexit
import argparse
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
import shutil
import tempfile
import sys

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
CASE = "ah16_gemm"
WRITEBACK_PROFILE = "udm_write_only_v2"
GEMM_M = GEMM_N = 8
GEMM_K = 16
OUTPUTS = GEMM_M * GEMM_N
PRODUCTS = OUTPUTS * GEMM_K
PIPE_COLS = GEMM_N // 2
PIPE_DOTS = GEMM_M * PIPE_COLS
TILE_COUNT = 1
TABLE_START = 512
BANK_WORDS = 1024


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
    route_words = prog_hex.words(work, "dsw", upt=0)[:14]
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
        indices = spec.get("indices", list(range(cursor, cursor + len(target))))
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
    a=[u32((i%17-8)*0.125) for i in range(GEMM_M*GEMM_K)] if distribution=="regular" else [u32(rng.uniform(-2,2)) for _ in range(GEMM_M*GEMM_K)]
    b=[u32((i%7-3)*0.125) for i in range(GEMM_K*GEMM_N)] if distribution=="regular" else [u32(rng.uniform(-2,2)) for _ in range(GEMM_K*GEMM_N)]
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
    model_fn = lib.gemm_fp32_cmodel
    model_fn.argtypes = [ct.c_int]*3+[ct.POINTER(ct.c_uint32)]*3
    model_fn.restype = None
    model_fn(GEMM_M,GEMM_N,GEMM_K,aa,bb,yy)
    expected = list(yy)
    standard_fn = lib.gemm_fp32
    floats = ct.c_float * len(a)
    fa, fb = floats(*map(f32, a)), floats(*map(f32, b))
    fy = (ct.c_float * count)()
    standard_fn.restype = None
    standard_fn.argtypes = [ct.c_int]*3+[ct.POINTER(ct.c_float)]*3
    standard_fn(GEMM_M,GEMM_N,GEMM_K,fa,fb,fy)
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
                    if p.is_file() and p.name==base_name and (base_name in {*[f"upu{x}_inst.log" for x in range(8)],"uctl_inst.log","dsw_inst.log"} or
                                        base_name in {f"dsw_di{x}.log" for x in (0,1,2,3,4,5,6,7,8,9,10,12,14,15,20,21,22,23,30)} or
                                        base_name in {f"dsw_do{x}.log" for x in (0,1,2,4,5,6,8,10,12,14,26,29,32,35)}):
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



ARCHITECTURE="single_upt_dual_mac_8x8x16"

def groups_for(work: Path, tile: int, target):
    base=work if (work/"run/out/ah16_parameters.txt").is_file() else work/f"tile{tile}"
    log=(base/"simulation.log")
    ok=log.is_file() and ">> Simulation End" in log.read_text(encoding="utf-8") and "Reached max sim time" not in log.read_text(encoding="utf-8")
    indices = [[(tile*GEMM_M+q//PIPE_COLS)*GEMM_N+p*PIPE_COLS+q%PIPE_COLS
                for q in range(PIPE_DOTS)] for p in range(2)]
    specs = [dict(count=PIPE_DOTS,bank=4+p,port=8+p,address_di=2+4*p,data_di=3+4*p,
                  indices=indices[p]) for p in range(2)]
    wb = inspect_output(base, specs, [[target[i] for i in group] for group in indices],
                        beats)
    streams = wb["write_groups"]
    uctl=base/"run/out/uctl_inst.log"
    clocks=[int(s[0]) for line in uctl.read_text(encoding="utf-8").splitlines()
            if (s:=line.split()) and s[0].isdigit()] if uctl.is_file() else []
    summary = {k:v for k,v in wb.items() if k not in ("write_stream","write_groups")}
    return streams,ok and wb["pass"],(wb["write_last_cycle"] if ok and wb["pass"] else None),summary

def public_run(model: Path) -> tuple[Path, dict, list[int], list[int]]:
    """公共入口已完成装配和仿真；读取实际镜像，调用本用例独立 C/cmodel。"""
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir() or not (public_root / "run/out").is_dir():
        public_root = ROOT
    parameters = read_hex(public_root / "run/out/ah16_parameters.txt")
    if len(parameters) != 8 or parameters != [OUTPUTS, 0, 1, 2, 3, GEMM_M, GEMM_N, GEMM_K]:
        raise ValueError(f"ah16 本次装配参数不符：{parameters}")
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
    for name in (f"{CASE}.v", "ah16_gemm.c", "ah16_gemm_cmodel.c", f"{CASE}_check.py"):
        shutil.copy2(case_dir / name, work / name)
    images = {}
    for index in [0,1,2,3]:
        images[index] = prog_hex.words(work, "udm", upt=0, index=index)
        if len(images[index]) != 1024:
            raise ValueError(f"本次 UDM bank{index} 镜像长度应为 1024")
    a = images[0][:GEMM_M * GEMM_K]
    b = [images[1 + 2 * (j // PIPE_COLS)][(j % PIPE_COLS) * GEMM_K + k]
         for k in range(GEMM_K) for j in range(GEMM_N)]
    if images[2][:GEMM_M * GEMM_K] != a:
        raise ValueError("GEMM 的 A 副本不一致")
    for pipe, (a_base, b_base) in enumerate([(0x400, 0x800), (0x1000, 0x2000)]):
        if (images[2 * pipe][TABLE_START:TABLE_START + PIPE_DOTS] !=
                [a_base + (q // PIPE_COLS) * GEMM_K - 1 for q in range(PIPE_DOTS)]
                or images[2 * pipe + 1][TABLE_START:TABLE_START + PIPE_DOTS] !=
                [b_base + (q % PIPE_COLS) * GEMM_K - 1 for q in range(PIPE_DOTS)]):
            raise ValueError("GEMM 地址表与 8x8x16 布局不符")
    write_hex(work / "run/in/A.hex", a)
    write_hex(work / "run/in/B.hex", b)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": n, "entry": "public",
            "architecture": ARCHITECTURE, "M": GEMM_M, "N": GEMM_N, "K": GEMM_K,
            "tile_count": TILE_COUNT, "tile_rows": GEMM_M, "macs": PRODUCTS,
            "upt_count": 1, "heavy_count": 4, "medm_count": 4,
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


def write_report(work,info,expected,standard,streams,finished,ends,errors,reference_name,show_perf,writebacks):
    target=expected if reference_name=="cmodel" else standard
    records=[];counts={};matches=bad=extra=missing=upu_std=0
    offset=0;first=None;last=None
    for tile in range(TILE_COUNT):
        for pipe in range(2):
            a=streams[tile][pipe]
            counts[f"tile{tile}/pipe{pipe}"]=len(a)
            extra+=max(0,len(a)-PIPE_DOTS);missing+=max(0,PIPE_DOTS-len(a))
            for q in range(max(PIPE_DOTS,len(a))):
                i=(tile*GEMM_M+q//PIPE_COLS)*GEMM_N+pipe*PIPE_COLS+q%PIPE_COLS if q<PIPE_DOTS else None
                c,g=a[q] if q<len(a) else (None,None)
                t=target[i] if i is not None else None
                m=expected[i] if i is not None else None;s=standard[i] if i is not None else None
                if t is not None and g is not None:
                    if t==g:matches+=1
                    else:bad+=1
                    if g!=s:upu_std+=1
                if c is not None:
                    ac=offset+c;first=ac if first is None else min(first,ac);last=ac if last is None else max(last,ac)
                else:ac=None
                records.append((i,tile,pipe,q,c,ac,m,g,s))
        if ends[tile] is not None:offset+=ends[tile]
    extra=sum(w.get("extra_beats", 0) for w in writebacks)
    missing=sum(w.get("missing_beats", 0) for w in writebacks)
    complete=not errors and all(finished) and matches==OUTPUTS and not bad and not extra and not missing
    cycle_end=offset if complete and last is not None else None
    diffs=[abs(f32(m)-f32(s)) for m,s in zip(expected,standard) if math.isfinite(f32(m)) and math.isfinite(f32(s))]
    source_first=min((w["write_data_first_cycle"] for w in writebacks if w.get("write_data_first_cycle") is not None),default=None)
    source_last=max((w["write_data_last_cycle"] for w in writebacks if w.get("write_data_last_cycle") is not None),default=None)
    result={"case": CASE, "writeback_profile": WRITEBACK_PROFILE,"architecture":ARCHITECTURE,"reference":reference_name,
            "expected":OUTPUTS,"actual":sum(counts.values()),"bit_match":matches,"mismatches":bad,
            "extra_beats":extra,"missing_beats":missing,"outputs_per_tile_pipeline":counts,
            "tile_finished":finished,"tile_completion_cycles":ends,"execution_errors":errors,
            "standard_bit_differences":sum(m!=s for m,s in zip(expected,standard)),
            "upu_standard_bit_differences":upu_std,"max_abs_error_vs_standard":max(diffs,default=0),
            "first_output":first,"last_output":last,"e2e_start_cycle":0,"e2e_end_cycle":cycle_end,
            "e2e_delay":cycle_end,"e2e_throughput":cycle_end/PRODUCTS if cycle_end is not None else None,
            "writeback":writebacks,
            "mean_cycles_per_output":(source_last-source_first)/(OUTPUTS-1) if complete and source_first is not None else None,"pass":complete}
    output_interval = result["mean_cycles_per_output"]
    result.update(input_num=PRODUCTS, net_unit="cyc/product",
                  net_throughput=output_interval * OUTPUTS / PRODUCTS
                  if output_interval is not None else None)
    lines=[f"{CASE}：FP32完整8x8x16 GEMM，单UPT启动一次、两路各4列",
           f"root           : {work}",
           "hardware       : 1 UPT, 4 Heavy + 4 Medm; one launch",
           f"scope          : all {PRODUCTS} products / {OUTPUTS} outputs; host copies raw layouts, no CPU MAC",
           f"outputs / tile : {counts}",f"reference      : {reference_name}",
           "writeback      : bank4/5; WA DI2/6 + data DI3/7; accepted UDM MWA/MWD",
           f"writeback check: {[{'pass':w['pass'],'counts':w.get('counts',{}),'errors':w['errors'][:8]} for w in writebacks]}","",
           f"=== {reference_name} vs UPU ===",
           f"bit_match     : {matches}",f"bit_mismatch  : {bad}",f"extra_beats   : {extra}",f"missing_beats : {missing}","",
           "=== NUMERICAL (cmodel / standard C) ===",
           f"model vs C bits: {result['standard_bit_differences']}",
           f"UPU vs C bits  : {upu_std}",
           f"max abs error : {result['max_abs_error_vs_standard']:.9g}"]
    if errors:lines+=["execution errors: "+repr(errors)]
    if show_perf:
        lines+=["","=== PERFORMANCE (Heavy / UPT0) ===","upu count      : 8",
                f"input num      : {PRODUCTS} products","e2e start      : cyc=0",
                f"tile completion: {ends}",
                "执行端点为业务写入收齐；net 为写数据平均间隔按完整乘积数归一化；不含额外观察和主机布局墙钟时间。"]
        if complete:
            lines += [f"net throughput : {result['net_throughput']:.4g} cyc/product",
                      f"e2e end        : cyc={cycle_end}",
                      f"e2e delay      : {cycle_end} cycles",
                      f"e2e throughput : {result['e2e_throughput']:.4g} cyc/product"]
        else:lines+=["net throughput : N/A","e2e end        : N/A","e2e delay      : N/A","e2e throughput : N/A"]
    lines += ["","=== SUMMARY ===",f"bit_match     : {matches}",f"bit_mismatch  : {bad}",
              f"extra_beats   : {extra}",f"missing_beats : {missing}",f"RESULT        : {'PASS' if complete else 'FAIL'}"]
    summary="\n".join(lines)+"\n";print(summary,end="")
    def hx(x):return "NA" if x is None else f"{x:08x}"
    def val(x):return "NA" if x is None else f"{f32(x):.9g}"
    def err(x,y):return "NA" if x is None or y is None or not math.isfinite(f32(x)) or not math.isfinite(f32(y)) else f"{abs(f32(x)-f32(y)):.9g}"
    def ulp(x,y):
        if x is None or y is None or not math.isfinite(f32(x)) or not math.isfinite(f32(y)):return "NA"
        key=lambda z:(~z&0xffffffff) if z>>31 else (z|0x80000000)
        return str(abs(key(x)-key(y)))
    rows=[summary.rstrip(),"","CONFIGURATION",json.dumps(info,indent=2,ensure_ascii=False),
          "","global_index\ttile\tpipeline\tlocal_index\tlocal_cycle\taccumulated_cycle\tmodel_hex\tupu_hex\tstandard_hex\tmodel\tUPU\tstandard\tabs_model_C\tabs_UPU_C\tULP_model_C\tULP_UPU_C"]
    for i,t,p,q,c,ac,m,g,s in sorted(records,key=lambda x:OUTPUTS+x[1]*OUTPUTS+x[2]*PIPE_DOTS+x[3] if x[0] is None else x[0]):
        rows.append("\t".join([str(i) if i is not None else "NA",str(t),str(p),str(q),str(c),str(ac),
                              hx(m),hx(g),hx(s),val(m),val(g),val(s),err(m,s),err(g,s),ulp(m,s),ulp(g,s)]))
    report="\n".join(rows)+"\n"
    (work/"bitmatch.txt").write_text(report,encoding="utf-8")
    Path(__file__).with_name("bitmatch.txt").write_text(report,encoding="utf-8")
    (work/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return complete

def main():
    ap=argparse.ArgumentParser(description=f"{CASE} FP32 single-UPT full GEMM")
    ap.add_argument("root",nargs="?");ap.add_argument("--run",action="store_true");ap.add_argument("--run-dir",type=Path)
    ap.add_argument("--c-model-root",type=Path,default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT/"app"/"c_model")
    ap.add_argument("-simulator","--simulator",choices=["iverilog","verilator"],default="iverilog")
    ap.add_argument("-defineHW",dest="define_hw",action="append",default=[])
    ap.add_argument("--distribution",choices=["regular","random"],default="regular")
    ap.add_argument("--seed",type=int,default=20261102);ap.add_argument("--n",type=int,default=OUTPUTS,help="输出项数，固定为8*8=64")
    ap.add_argument("--reference",choices=["cmodel","standard"],default="cmodel");ap.add_argument("--no-perf",action="store_true")
    args=ap.parse_args();model=args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model/"README.md").read_text(encoding="utf-8"):raise ValueError("模型身份不符")
    errors=[]
    if args.run:
        if args.n!=OUTPUTS:ap.error("完整目标固定M=N=8,K=16、64项参考")
        work=(args.run_dir or _scratch(dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))).resolve()
        work.mkdir(parents=True,exist_ok=False);(work/"run/in").mkdir(parents=True);(work/"run/out").mkdir()
        a,b=inputs(OUTPUTS,args.distribution,args.seed);write_hex(work/"run/in/A.hex",a);write_hex(work/"run/in/B.hex",b)
        info={"case": CASE, "writeback_profile": WRITEBACK_PROFILE,"architecture":ARCHITECTURE,"M":GEMM_M,"N":GEMM_N,"K":GEMM_K,"n":OUTPUTS,"macs":PRODUCTS,
              "tile_rows":GEMM_M,"tile_count":TILE_COUNT,"upt_count":1,"heavy_count":4,"medm_count":4,
              "distribution":args.distribution,"seed":args.seed,"c_model_root":str(model),
              "model":"cbb_alul_ops_r0p4/RNE","simulator":args.simulator,"define_hw":args.define_hw,
              "layout":"one launch on one UPT; raw A duplicated, B columns 0..7 and 8..15; address tables start at word512"}
        (work/"inputs.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        pending=f"Run: {work}\nArchitecture: {ARCHITECTURE}\nFull UPU bitmatch: RUNNING, target{OUTPUTS}, not yet verified\n"
        Path(__file__).with_name("bitmatch.txt").write_text(pending,encoding="utf-8")
        expected,standard=reference(model,work,a,b,OUTPUTS)
        for tile in range(TILE_COUNT):
            tw=work/f"tile{tile}";(tw/"run/in").mkdir(parents=True);(tw/"run/out").mkdir()
            rows=a[tile*GEMM_M*GEMM_K:(tile+1)*GEMM_M*GEMM_K]
            left=[b[k*GEMM_N+j] for j in range(PIPE_COLS) for k in range(GEMM_K)]
            right=[b[k*GEMM_N+j+PIPE_COLS] for j in range(PIPE_COLS) for k in range(GEMM_K)]
            for pipe,base in enumerate([0x400,0x1000]):
                data=rows+[0]*(TABLE_START-len(rows))+[base+(q//PIPE_COLS)*GEMM_K-1 for q in range(PIPE_DOTS)]+[0]*(BANK_WORDS-TABLE_START-PIPE_DOTS)
                prog_hex.put(tw, "udm", data, upt=0, index=pipe*2)
            for pipe,(base,data) in enumerate([(0x800,left),(0x2000,right)]):
                image=data+[0]*(TABLE_START-len(data))+[base+(q%PIPE_COLS)*GEMM_K-1 for q in range(PIPE_DOTS)]+[0]*(BANK_WORDS-TABLE_START-PIPE_DOTS)
                prog_hex.put(tw, "udm", image, upt=0, index=pipe*2+1)
            ti={**info,"tile":tile,"global_rows":[tile*GEMM_M,(tile+1)*GEMM_M-1],"outputs":OUTPUTS,"outputs_per_pipeline":PIPE_DOTS}
            (tw/"inputs.json").write_text(json.dumps(ti,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
            try:simulate(tw,OUTPUTS,args.simulator,args.define_hw)
            except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
                errors.append(f"tile{tile}: {error}");break
    elif args.root or args.run_dir:
        work=(args.run_dir or (Path(args.root) if args.root else ROOT)).resolve()
        info=json.loads((work/"inputs.json").read_text(encoding="utf-8"))
        if (info.get("case")!=CASE or info.get("architecture")!=ARCHITECTURE or
                (info.get("M"),info.get("N"),info.get("K"))!=(GEMM_M,GEMM_N,GEMM_K)):
            raise ValueError("运行架构或规模不符；旧32x32x32报告保留原身份，不以新8x8x16方案重标")
        expected=read_hex(work/"run/out/cmodel.hex");standard=read_hex(work/"run/out/standard.hex")
        print("重放保存的输入/输出，不代表重新验证当前源码。")
    else:
        work, info, expected, standard = public_run(model)
    if len(expected)!=OUTPUTS or len(standard)!=OUTPUTS:
        raise ValueError("参考长度不符，8x8x16必须包含全部64项")
    streams=[];finished=[];ends=[];writebacks=[]
    if info.get("writeback_profile") != WRITEBACK_PROFILE:
        raise ValueError("旧运行的输出/计时口径不同，请使用原归档检查器；当前入口仅检查业务写回")
    target = expected if args.reference=="cmodel" else standard
    for tile in range(TILE_COUNT):
        try:s,ok,end,wb=groups_for(work,tile,target)
        except (OSError,ValueError) as error:
            s=[[],[]];ok=False;end=None;wb={"pass":False,"errors":[str(error)]};errors.append(f"tile{tile} output: {error}")
        streams.append(s);finished.append(ok);ends.append(end);writebacks.append(wb)
    passed=write_report(work,info,expected,standard,streams,finished,ends,errors,args.reference,not args.no_perf,writebacks)
    return 0 if passed else 1

if __name__=="__main__":
    try:raise SystemExit(main())
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}");print("RESULT        : FAIL");raise SystemExit(1)
