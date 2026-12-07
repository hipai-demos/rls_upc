#!/usr/bin/env python3
"""ah06_argmax FP32 运行与检查，模型源码根目录由参数或环境提供。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-05：默认规模调整为8行×8列，同步参考、镜像与全量检查。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-10：旧Heavy退出默认，只验收六核UPT1的完整II1实现。
修订 2026-11-03：检查 UDM 写回和实际回读，所有事务观察均使用 DI；新路径尚未运行。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
修订 2026-11-05：net 按原始输入工作量归一化，使用 cyc/input。
修订 2026-11-06：保留Heavy/UPT0对照，新增6核Medm/UPT1；参数、完整写回及固定II分别验收。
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
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import struct
import subprocess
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
CASE = "ah06_argmax"
WRITEBACK_PROFILE = "argmax_single_ii1_v4"
ROWS = 8
COLS = 8
INPUTS = ROWS * COLS


def inspect_output(work: Path, specs: list[dict], targets: list[list[int]],
                   read_beats, prefix: str = "") -> dict:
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
                                timeout=900)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def inputs(n: int, distribution: str, seed: int, rows: int = ROWS,
           cols: int = COLS) -> tuple[list[int], list[int]]:
    rng=random.Random(seed)
    if distribution=="regular":
        a=[u32((i%17-8)*0.25) for i in range(n)]
    elif distribution=="random":
        a=[u32(rng.uniform(-8,8)) for _ in range(n)]
    else:
        patterns=[
            [u32(float(i-cols)) for i in range(max(1,cols))],
            [0x80000000 if i%2==0 else 0 for i in range(max(1,cols))],
            [u32(-3.0),0x7f800000,u32(-3.0),0x7f800000]+[u32(-3.0)]*max(0,cols-4),
            [0x7fc12345]+[u32(float(i)) for i in range(max(0,cols-1))],
            [0xff800000,0x7fc00001,u32(-1.0)]+[0xff800000]*max(0,cols-3),
            [0xffc12345]+[0x7f800000]*max(0,cols-1),
            [0x80000001,1,2,0x80000002,0,0x80000000,1,0x80000001],
            [0x7fc00001,0x7f800001,0xffc12345,0xff800001,
             0x7fc12345,0xffc00001,0x7f800002,0xff800002]]
        a=[patterns[r%8][c%len(patterns[r%8])] for r in range(rows) for c in range(cols)]
    return a,[0]*n

def reference(model: Path, work: Path, a: list[int], b: list[int], n: int,
              rows: int = ROWS, cols: int = COLS) -> tuple[list[int],list[int]]:
    case_dir=Path(__file__).resolve().parent
    so=work/"reference.so"
    command(["/usr/bin/gcc","-std=c11","-O2","-shared","-fPIC","-fno-fast-math",
             "-ffp-contract=off","-DAIHOT_NO_MAIN","-I",str(model/"include"),
             str(case_dir/f"{CASE}.c"),str(case_dir/f"{CASE}_cmodel.c"),
             *[str(model/"src"/src) for src in SOURCES],"-lm","-o",str(so)],
            work,work/"reference-build.log")
    lib=ct.CDLL(str(so))
    aa=(ct.c_uint32*n)(*a)
    yy=(ct.c_int*rows)()
    fn=lib.argmax_fp32_cmodel
    fn.argtypes=[ct.POINTER(ct.c_uint32),ct.POINTER(ct.c_int),ct.c_int,ct.c_int]
    fn.restype=None
    fn(aa,yy,rows,cols)
    expected=[int(x)&0xffffffff for x in yy]
    fy=(ct.c_int*rows)()
    fn=lib.argmax_fp32
    fn.argtypes=[ct.POINTER(ct.c_float),ct.POINTER(ct.c_int),ct.c_int,ct.c_int]
    fn.restype=None
    fn(ct.cast(aa,ct.POINTER(ct.c_float)),fy,rows,cols)
    standard=[int(x)&0xffffffff for x in fy]
    write_hex(work/"run/out/cmodel.hex",expected)
    write_hex(work/"run/out/standard.hex",standard)
    return expected,standard

def simulate(work: Path, n: int, simulator: str, define_hw: list[str],
             rows: int = ROWS, cols: int = COLS, medm_only: bool = False) -> None:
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
    allowed = {
        (ROOT / "upc_noVCD.vrl").resolve(),
        (ROOT / "upc_rls_noVCD.vvp").resolve(),
        (ROOT / "hw" / "upc_rls_noVCD.vvp").resolve(),
    }
    if sim_binary.resolve() not in allowed and sim_binary.suffix not in (".vvp", ".vrl"):
        raise ValueError("新增UPT1当前绑定工作树upc_noVCD.vrl或release upc_rls_noVCD.vvp")
    if sim_binary.suffix == ".vrl":
        identity = subprocess.check_output(["/usr/bin/readelf", "-n", str(sim_binary)], text=True)
        if "04e767bedceb46a9da7561d26a07af4b3bf7eaeb" not in identity:
            raise ValueError("UPT1模型Build ID与已确认部署不符")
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
             f"-DAH06_ROWS={rows}",f"-DAH06_COLS={cols}",f"-DAH06_MEDM_ONLY={int(medm_only)}",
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
            result.append((int(cycle), int(data, 16)))
    return result


def public_run(model: Path) -> tuple[Path, dict, list[int], list[int]]:
    """公共入口已完成装配和仿真；读取实际镜像，调用本用例独立 C/cmodel。"""
    public_root = Path.cwd().resolve()
    if not (public_root / "run/in").is_dir() or not (public_root / "run/out").is_dir():
        public_root = ROOT
    parameters = read_hex(public_root / "run/out/ah06_parameters.txt")
    if len(parameters)!=3 or parameters[1:]!=[0,1]:
        raise ValueError(f"ah06 本次装配参数不符：{parameters}")
    p=read_hex(public_root / "run/out/ah06_variant_parameters.txt")
    if len(p)!=6 or p[0]!=2 or p[3]!=p[1]*p[2] or p[4]!=0 or p[5]!=0x77 or parameters[0]!=p[3]:
        raise ValueError(f"新增方案的本次装配参数不符：{p}")
    rows,cols,n,heavy=p[1:5]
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
    a, b = images[0][:n], images[1][:n]
    write_hex(work / "run/in/a.hex", a)
    write_hex(work / "run/in/b.hex", b)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": n, "entry": "public",
            "rows":rows,"cols":cols,"heavy_enabled":bool(heavy),
            "input_source": "本次装配的 UDM bank 镜像",
            "public_root": str(public_root), "public_log": str(log),
            "c_model_root": str(model), "model": "cbb_alul_ops_r0p4, RNE"}
    (work / "inputs.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    try:
        expected, standard = reference(model,work,a,b,n,rows,cols)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        report = f"Run: {work}\nRESULT: FAIL before output comparison\n{error}\n"
        (work / "bitmatch.txt").write_text(report, encoding="utf-8")
        Path(__file__).with_name("bitmatch.txt").write_text(report, encoding="utf-8")
        raise
    print(f"case artifacts : {work}")
    return work, info, expected, standard


def print_report(result: dict, work: Path, mismatches: list[tuple[int, str, str]],
                 *, show_perf: bool = True) -> None:
    label=result["label"]
    prefix=result["prefix"]
    print(f"{CASE}：FP32 {result['rows']}x{result['cols']}行Argmax（{label}）")
    print(f"root           : {work}")
    print(f"reference      : {result['reference']}")
    print("写入端点       : 业务写口地址/数据接受；不添加输出核验回读")
    print(f"writeback      : {result['writeback']['pass']} / {result['writeback']['counts']}")
    for error in result["writeback"]["errors"][:8]:
        print(f"  {error}")
    print(f"input/core II  : {result['input_ii']} / {result['core_ii']} cyc/input")
    for error in result["flow_errors"][:8]:
        print(f"  {error}")
    for error in result["performance_errors"]:
        print(f"  {error}")
    print()
    reference_name = "cmodel.hex" if result["reference"] == "cmodel" else "standard.hex"
    print(f"=== {result['reference']} vs UPU ({label}) ===")
    print(f"ref : {work / 'run/out' / reference_name} ({result['expected']} words)")
    print(f"log : {work / ('run/out/'+prefix+'dsw_di'+str(result['data_di'])+'.log')} ({result['actual']} vld=1 beats)")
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
    print()
    if show_perf:
        print(f"=== PERFORMANCE ({label}) ===")
        print(f"upu count      : {result['upu_count']}")
        print("核型与分工     : "+("4 Heavy + 1 Medm" if result["upt"]==0 else "3 Heavy + 3 Medm"))
        print(f"input num      : {result['input_num']} ({result['rows']}x{result['cols']} -> {result['expected']} indices)")
        net = result["net_throughput"]
        print(f"net throughput : {net:.4g} cyc/input (write-data DI，按原始输入数归一化)" if net is not None
              else "net throughput : N/A (need >=2 vld beats)")
        start, end = result["e2e_start_cycle"], result["e2e_end_cycle"]
        print(f"e2e start      : cyc={start} (uctl first inst after reset)" if start is not None
              else "e2e start      : N/A")
        print(f"e2e end        : cyc={end} (last vld beat cyc={result['last_output']} 最后业务写事务接受)"
              if end is not None else "e2e end        : N/A")
        delay, throughput = result["e2e_delay"], result["e2e_throughput"]
        print(f"e2e delay      : {delay} cycles" if delay is not None else "e2e delay      : N/A")
        print(f"e2e throughput : {throughput:.4g} cyc/input (e2e_delay / input_num)"
              if throughput is not None else "e2e throughput : N/A")
        print()
    print("=== SUMMARY ===")
    print(f"bit_match     : {result['bit_match']}")
    print(f"bit_mismatch  : {result['mismatches']}")
    print(f"extra_beats   : {result['extra_beats']}")
    print(f"missing_beats : {result['missing_beats']}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")



def write_bitmatch_txt(work: Path, info: dict, result: dict, expected: list[int],
                       standard: list[int], actual: list[tuple[int, int]], summary: str) -> str:
    """保留全部输出，不裁拍；逐项同时记录模型、UPU、标准 C 及误差。"""
    def value(bits: int | None) -> str:
        return "NA" if bits is None else str(bits)

    def error(a: int | None, b: int | None) -> str:
        return "NA" if a is None or b is None else str(abs(a-b))

    def ulp(a: int | None, b: int | None) -> str:
        return "NA"  # 整数下标不使用浮点ULP。


    rows=[summary.rstrip(), "", "CONFIGURATION", json.dumps(info,indent=2,ensure_ascii=False),
          "", "DETAIL (all valid output beats; hex words are uint32 index values)",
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
    (work/f"bitmatch_upt{result['upt']}.txt").write_text(report_text,encoding="utf-8")
    return report_text


def check_flow(work: Path, prefix: str, info: dict, raw: list[int], upt: int) -> dict:
    errors=[]
    count=info["n"]
    read=beats(work/f"run/out/{prefix}dsw_di0.log")
    returned=beats(work/f"run/out/{prefix}dsw_di20.log")
    if [v for _,v in read]!=[(1<<10)|i for i in range(count)]:
        errors.append("真实读地址的数量、范围或顺序不符")
    if [v for _,v in returned]!=raw:
        errors.append("bank0实际读返回与本次原始输入不符")
    intervals=[b[0]-a[0] for a,b in zip(read,read[1:])]
    expected_ii=1
    if any(x!=expected_ii for x in intervals):
        errors.append(f"原始输入间隔不全为{expected_ii}拍：{sorted(set(intervals))}")
    core_ii=None
    if upt==1:
        for di,required in [(4,count),(5,count),(9,count),(10,count+bool(count))]:
            stream=beats(work/f"run/out/{prefix}dsw_di{di}.log")
            if len(stream)!=required:
                errors.append(f"内部DI{di}应{required}个有效字，实际{len(stream)}")
            gaps=[b[0]-a[0] for a,b in zip(stream,stream[1:])]
            if any(x!=1 for x in gaps):
                errors.append(f"内部DI{di}未连续逐拍处理：{sorted(set(gaps))}")
            if di==9 and gaps:
                core_ii=gaps[0] if len(set(gaps))==1 else None
        mask=beats(work/f"run/out/{prefix}dsw_di5.log")
        expected_mask=[0 if (x&0x7fffffff)>0x7f800000 else 0xffffffff for x in raw]
        if [v for _,v in mask]!=expected_mask:
            errors.append("逐项非NaN掩码的数据或数量不符")
        columns=beats(work/f"run/out/{prefix}dsw_di10.log")
        want=[j%info["cols"] for j in range(count)]+([0] if count else [])
        if [v for _,v in columns]!=want:
            errors.append("列号流或唯一末项排空标记不符")
    return {"flow_errors":errors,"input_ii":intervals[0] if intervals and len(set(intervals))==1 else None,
            "core_ii":core_ii,"input_count":len(read),"return_count":len(returned)}


def check_implementation(work: Path, info: dict, expected: list[int], standard: list[int],
                         reference_name: str, upt: int) -> tuple[dict,list,list]:
    if upt!=1:
        raise ValueError("旧Heavy已退出默认，请用历史源码和checker回放")
    prefix="upt1_"
    address_di,data_di=1,13
    target=expected if reference_name=="cmodel" else standard
    wb=inspect_output(work,[{"count":len(target),"bank":4,"port":8,
                            "address_di":address_di,"data_di":data_di}],[target],beats,prefix)
    actual=wb["write_stream"]
    mismatches=[(i,f"{e:08x}",f"{v:08x}") for i,(e,(_,v)) in enumerate(zip(target,actual)) if e!=v]
    raw=prog_hex.words(work, "udm", upt=prog_hex.upt_index(prefix))[:info["n"]]
    if raw!=prog_hex.words(work, "udm", upt=0)[:info["n"]]:
        raise ValueError("两套实现未使用同一逻辑输入")
    flow=check_flow(work,prefix,info,raw,upt)
    gaps=[b[0]-a[0] for a,b in zip(actual,actual[1:])]
    wanted=info["cols"]
    if any(x!=wanted for x in gaps):
        flow["flow_errors"].append(f"最终结果间隔不全为{wanted}拍：{sorted(set(gaps))}")
    uctl=work/f"run/out/{prefix}uctl_inst.log"
    start=next((int(s.split()[0]) for s in uctl.read_text(encoding="utf-8").splitlines()
                if s.strip() and not s.startswith("#")),None)
    passed=not mismatches and len(actual)==len(target) and wb["pass"] and not flow["flow_errors"]
    end=wb["write_last_cycle"] if passed else None
    delay=end-start if end is not None and start is not None else None
    performance_errors=[]
    if upt==1 and (info["rows"],info["cols"])==(8,8) and delay is not None and delay>114:
        performance_errors.append(f"默认8x8端到端{delay}拍，超过已确认的114拍目标")
    functional_pass=passed
    passed=passed and not performance_errors
    interval=wb["mean_cycles_per_write_output"]
    result={"case":CASE,"writeback_profile":WRITEBACK_PROFILE,"reference":reference_name,
            "upt":upt,"prefix":prefix,"label":f"Medm / UPT{upt}",
            "upu_count":6,"data_di":data_di,"rows":info["rows"],"cols":info["cols"],
            "input_num":info["n"],"expected":len(target),"actual":len(actual),"mismatches":len(mismatches),
            "bit_match":min(len(target),len(actual))-len(mismatches),
            "extra_beats":wb["extra_beats"],"missing_beats":wb["missing_beats"],
            "max_abs_error_vs_standard":max([abs(m-s) for m,s in zip(expected,standard)],default=0),
            "standard_bit_differences":sum(m!=s for m,s in zip(expected,standard)),
            "upu_standard_bit_differences":sum(s!=v for s,(_,v) in zip(standard,actual)),
            "first_output":wb["write_data_first_cycle"],"last_output":wb["write_data_last_cycle"],
            "e2e_start_cycle":start,"e2e_end_cycle":end,"e2e_delay":delay,
            "e2e_throughput":delay/info["n"] if delay is not None and info["n"] else None,
            "net_throughput":interval*len(target)/info["n"] if interval is not None and info["n"] else None,
            "net_unit":"cyc/input","result_intervals":sorted(set(gaps)),
            "writeback":{k:v for k,v in wb.items() if k not in ("write_stream","write_groups")},
            **flow,"functional_pass":functional_pass,"performance_errors":performance_errors,"pass":passed}
    return result,mismatches,actual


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
                    default="verilator", help="本次UPT1按已确认的无波形Verilator模型验收")
    ap.add_argument("-defineHW", dest="define_hw", action="append", default=None,
                    help="硬件宏，可重复；WAVE_VCD_DISABLE 显式选择无波形镜像")
    ap.add_argument("--distribution", choices=["regular", "random", "edges"], default="regular",
                    help="输入分布")
    ap.add_argument("--seed", type=int, default=20261102, help="随机输入种子")
    ap.add_argument("--n",type=int,help="可选的一致性核对，须等于rows*cols")
    ap.add_argument("--rows",type=int,default=ROWS)
    ap.add_argument("--cols",type=int,default=COLS)
    ap.add_argument("--medm-only",action="store_true",help="兼容参数；当前默认只启动II1的UPT1")
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel",
                    help="UPU 输出逐位比较的参考；同时报告模型与标准 C 的差异")
    ap.add_argument("--no-perf", action="store_true", help="省略性能明细输出")
    args = ap.parse_args()
    args.define_hw=args.define_hw or ["WAVE_VCD_DISABLE"]
    if args.rows<0 or args.cols<0 or (args.rows and not args.cols) or args.rows*args.cols>1024:
        ap.error("需要rows>=0、cols>=1（rows=0可为空调用），且rows*cols<=1024")
    if args.n is not None and args.n!=args.rows*args.cols:
        ap.error("n须等于rows*cols")
    args.n=args.rows*args.cols
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要 cbb_alul_ops_r0p4")
    if args.run:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work = (args.run_dir or _scratch(stamp)).resolve()
        work.mkdir(parents=True, exist_ok=False)
        (work / "run/in").mkdir(parents=True)
        (work / "run/out").mkdir(parents=True)
        a,b=inputs(args.n,args.distribution,args.seed,args.rows,args.cols)
        write_hex(work / "run/in/a.hex", a)
        write_hex(work / "run/in/b.hex", b)
        prog_hex.put(work, "udm", a + [0] * (1024 - len(a, upt=0)))
        prog_hex.put(work, "udm", b + [0] * (1024 - len(b, upt=0, index=1)))
        info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": args.n,
                "distribution":args.distribution,"seed":args.seed,"rows":args.rows,"cols":args.cols,
                "heavy_enabled":False,
                "c_model_root": str(model), "model": "cbb_alul_ops_r0p4, RNE",
                "simulator": args.simulator, "define_hw": args.define_hw}
        (work / "inputs.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        for suffix in (".v",".c","_cmodel.c","_check.py"):
            shutil.copy2(Path(__file__).with_name(CASE+suffix),work/(CASE+suffix))
        try:
            expected,standard=reference(model,work,a,b,args.n,args.rows,args.cols)
            simulate(work,args.n,args.simulator,args.define_hw,args.rows,args.cols,args.medm_only)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            report_text=("Run: "+str(work)+"\nRESULT: FAIL before output comparison\n"+
                         str(error)+"\n"+json.dumps(info,indent=2,ensure_ascii=False)+"\n")
            (work/"bitmatch.txt").write_text(report_text,encoding="utf-8")
            Path(__file__).with_name("bitmatch.txt").write_text(report_text,encoding="utf-8")
            raise
    elif args.root or args.run_dir:
        work = (args.run_dir or (Path(args.root) if args.root else ROOT)).resolve()
        info = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
        if info["case"]!=CASE or info.get("n")!=info.get("rows",-1)*info.get("cols",-1):
            raise ValueError("运行目录的用例或规模不符")
        expected = read_hex(work / "run/out/cmodel.hex")
        standard = read_hex(work / "run/out/standard.hex")
        print("重放该目录保存的本次输入和参考，不代表重新验证当前源码。")
    else:
        work, info, expected, standard = public_run(model)
    if info.get("writeback_profile") != WRITEBACK_PROFILE:
        raise ValueError("旧运行的输出/计时口径不同，请使用原归档检查器；当前入口仅检查业务写回")
    p=read_hex(work/"run/out/ah06_variant_parameters.txt")
    if p!=[2,info["rows"],info["cols"],info["n"],0,0x77] or info["heavy_enabled"]:
        raise ValueError(f"运行参数与实际装配映像不符：{p}")
    console=(work/"simulation.log").read_text(encoding="utf-8")
    if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",console,re.IGNORECASE):
        raise ValueError("本次模型启动/结束或装载不完整")
    if beats(work/"run/out/dsw_di0.log"):
        raise ValueError("UPT0不应执行旧Heavy原始读取")
    results=[];reports=[]
    for upt in [1]:
        result,mismatches,actual=check_implementation(work,info,expected,standard,args.reference,upt)
        report=io.StringIO()
        with redirect_stdout(report):
            print_report(result,work,mismatches,show_perf=not args.no_perf)
        print(report.getvalue(),end="")
        reports.append(write_bitmatch_txt(work,info,result,expected,standard,actual,report.getvalue()))
        results.append(result)
    total={key:sum(r[key] for r in results) for key in ("bit_match","mismatches","extra_beats","missing_beats")}
    total.update(case=CASE,writeback_profile=WRITEBACK_PROFILE,implementations=results,
                 pass_=all(r["pass"] for r in results))
    total["pass"]=total.pop("pass_")
    summary=(f"=== SUMMARY ===\nbit_match     : {total['bit_match']}\n"
             f"bit_mismatch  : {total['mismatches']}\nextra_beats   : {total['extra_beats']}\n"
             f"missing_beats : {total['missing_beats']}\nRESULT        : {'PASS' if total['pass'] else 'FAIL'}\n")
    print(summary,end="")
    combined="\n\n".join(reports)+"\n"+summary
    (work/"bitmatch.txt").write_text(combined,encoding="utf-8")
    Path(__file__).with_name("bitmatch.txt").write_text(combined,encoding="utf-8")
    (work/"result.json").write_text(json.dumps(total,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return 0 if total["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}")
        print("RESULT        : FAIL")
        raise SystemExit(1)
