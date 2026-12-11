#!/usr/bin/env python3
"""ah14_index_add FP32 运行与检查，模型源码根目录由参数或环境提供。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-11-05：默认规模调整为16行×16列，同步参考、镜像与全量检查。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-03：检查实际 UDM 更新地址/数据 DI 及最终回读，避免重复添加写回路径。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
修订 2026-11-10：四核独立列连续流水，逐次核对旧值/FADD/更新，分开行内II和行间间隔。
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
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "run_all.py").is_file())
SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
CASE = "ah14_index_add"
WRITEBACK_PROFILE = "udm_two_heavy_direct_rows"
LEGACY_PROFILE = "udm_column_pipeline_v3"
ROWS = 16
COLS = 16
INPUTS = ROWS * COLS


def inspect_output(work: Path, specs: list[dict], targets: list[list[int]],
                   read_beats, *, extra_routes: tuple = ()) -> dict:
    """按本用例写事务还原原位更新后的输出，并与独立参考比较。"""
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
        addresses = spec["addresses"]
        if len(addresses) != count:
            raise ValueError(f"输出{k}的写地址合同与事务数不符")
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

        # 初值来自本次真实输入镜像；按已接受的业务写事务覆盖，不使用 C 参考生成 actual。
        image = [int(x, 16) for x in (work / f"run/in/udm_mb{bank}_init.hex").read_text(
            encoding="utf-8").split()]
        if len(image) != 1024:
            raise ValueError(f"输出{k}初始 bank 镜像应为1024字")
        last_cycles = [0] * len(image)
        for (ac, address), (dc, value) in zip(wa, wd):
            index = address - base
            if 0 <= index < len(image):
                image[index] = value
                last_cycles[index] = max(ac, dc)
            else:
                errors.append(f"输出{k}写地址不属于 bank{bank}：0x{address:08x}")
        group = [(last_cycles[i], image[i]) for i in range(len(target))]
        for i, (_, value) in enumerate(group):
            if value != target[i]:
                errors.append(f"输出{k}最终存储值[{i}]与独立参考不符")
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
        out.write("+ " + " ".join(map(str, argv)) + "\n")
        out.flush()
        result = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                timeout=600)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def inputs(n: int, distribution: str, seed: int) -> tuple[list[int],list[int]]:
    rng=random.Random(seed)
    initial=[0]*INPUTS if distribution=="regular" else [u32(rng.uniform(-2,2)) for _ in range(INPUTS)]
    vals=[u32((i%17-8)*0.125) for i in range(INPUTS)] if distribution=="regular" else [u32(rng.uniform(-2,2)) for _ in range(INPUTS)]
    idx=[i%7 for i in range(ROWS)] if distribution=="regular" else [rng.randrange(ROWS) for _ in range(ROWS)]
    if distribution=="random":idx[1]=idx[0];idx[2]=idx[0]
    if distribution=="same":
        idx=[2]*ROWS
    elif distribution=="order":
        idx=[3,0,3]+[2]*(ROWS-3)
        initial[3*COLS]=u32(2**25)
        vals[0],vals[2*COLS]=u32(1.0),u32(-(2**25))
    return initial+vals,idx

def reference(model: Path, work: Path, a: list[int], b: list[int], n: int) -> tuple[list[int],list[int]]:
    case_dir=Path(__file__).resolve().parent;so=work/"reference.so"
    stage_source=work/"index_add_stage_reference.c"
    stage_source.write_text(
        f'#include "{case_dir / (CASE+"_cmodel.c")}"\n'
        'void index_add_stages(cm_f32*out,const int*idx,const cm_f32*val,int n,int d,'
        'cm_f32*before,cm_f32*updates){for(int i=0;i<n;i++)for(int j=0;j<d;j++){'
        'int k=i*d+j,p=idx[i]*d+j;before[k]=out[p];'
        'out[p]=cm_add(out[p],val[k]);updates[k]=out[p];}}\n',
        encoding="utf-8")
    command(["/usr/bin/gcc","-std=c11","-O2","-shared","-fPIC","-fno-fast-math",
             "-ffp-contract=off","-DAIHOT_NO_MAIN","-I",str(model/"include"),
             str(case_dir/f"{CASE}.c"),str(stage_source),
             *[str(model/"src"/src) for src in SOURCES],"-lm","-o",str(so)],work,work/"reference-build.log")
    lib=ct.CDLL(str(so));yy=(ct.c_uint32*INPUTS)(*a[:INPUTS]);vv=(ct.c_uint32*INPUTS)(*a[INPUTS:]);ii=(ct.c_int*ROWS)(*b)
    fn=lib.index_add_fp32_cmodel;fn.argtypes=[ct.POINTER(ct.c_uint32),ct.POINTER(ct.c_int),ct.POINTER(ct.c_uint32),ct.c_int,ct.c_int];fn.restype=None
    fn(yy,ii,vv, ROWS, COLS);expected=list(yy)
    state=(ct.c_uint32*INPUTS)(*a[:INPUTS])
    before=(ct.c_uint32*INPUTS)();updates=(ct.c_uint32*INPUTS)()
    stage=lib.index_add_stages
    stage.argtypes=[ct.POINTER(ct.c_uint32),ct.POINTER(ct.c_int),ct.POINTER(ct.c_uint32),
                    ct.c_int,ct.c_int,ct.POINTER(ct.c_uint32),ct.POINTER(ct.c_uint32)]
    stage.restype=None;stage(state,ii,vv,ROWS,COLS,before,updates)
    if list(state)!=expected:
        raise ValueError("阶段参考未保持原cmodel的逐地址累加顺序")
    write_hex(work/"run/out/old_ref.hex",list(before))
    write_hex(work/"run/out/update_ref.hex",list(updates))
    fy=(ct.c_uint32*INPUTS)(*a[:INPUTS]);fn=lib.index_add_fp32;fn.argtypes=[ct.POINTER(ct.c_float),ct.POINTER(ct.c_int),ct.POINTER(ct.c_float),ct.c_int,ct.c_int];fn.restype=None
    fn(ct.cast(fy,ct.POINTER(ct.c_float)),ii,ct.cast(vv,ct.POINTER(ct.c_float)), ROWS, COLS);standard=list(fy)
    write_hex(work/"run/out/cmodel.hex",expected);write_hex(work/"run/out/standard.hex",standard)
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
        f'`include "./app/aihot_fp32/{CASE}/{CASE}.v"\n'
        'endmodule\n', encoding="utf-8")
    binary = work / "uasm.vvp"
    command(["/usr/bin/iverilog", "-g2012", "-I", str(ROOT), f"-DAIHOT_N={n}",
             "-DAIHOT_EXTERNAL_INPUTS",
             "-s", "UASM_run", "-o", str(binary), str(wrapper)], work, work / "assemble-build.log")
    command(["/usr/bin/vvp", str(binary)], work, work / "assemble.log")
    if "WAVE_VCD_DISABLE" in args.define_hw:
        with tempfile.TemporaryDirectory(prefix="codex_ah14_") as tmp:
            sim=Path(tmp)
            (sim/"run").mkdir()
            (sim/"run/in").symlink_to(in_dir,target_is_directory=True)
            (sim/"run/out").mkdir()
            command(sim_command,sim,work/"simulation.log")
            names=[*(f"dsw_di{i}.log" for i in (*range(16),20,21,22)),
                   "dsw_do26.log","dsw_do48.log","dsw_do49.log","dsw_inst.log","uctl_inst.log"]
            for name in names:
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
    parameters = read_hex(public_root / "run/out/ah14_parameters.txt")
    if parameters != [ROWS,0,1,2,1]:
        raise ValueError(f"ah14 本次装配参数不符：{parameters}")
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
    for index in [0,1,2]:
        images[index] = read_hex(work / f"run/in/udm_mb{index}_init.hex")
        if len(images[index]) != 1024:
            raise ValueError(f"本次 UDM bank{index} 镜像长度应为 1024")
    a, b = images[1][:INPUTS] + images[2][:INPUTS], images[0][:ROWS]
    if any(i >= ROWS for i in b):
        raise ValueError("Index Add 的索引超出目标行范围")
    write_hex(work / "run/in/a.hex", a)
    write_hex(work / "run/in/b.hex", b)
    info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": n, "entry": "public",
            "rows": ROWS, "dim": COLS, "a_layout": "initial_out[256],values[256]",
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


def check_flow(work: Path) -> dict:
    """独立C阶段参考核对真实间接寻址、每一次更新和行内吞吐。"""
    errors=[]
    idx=read_hex(work/"run/in/b.hex")
    a=read_hex(work/"run/in/a.hex")
    old=read_hex(work/"run/out/old_ref.hex")
    updates=read_hex(work/"run/out/update_ref.hex")
    streams={di:beats(work/f"run/out/dsw_di{di}.log")
             for di in (0,2,3,5,6,7,20,21,22,23)}
    addresses=[0x800+idx[i]*COLS+j for i in range(ROWS) for j in range(COLS)]
    want={
        0:[x for i in range(ROWS) for x in
           [0x0c002400+i]+[0x0c001000+i*COLS+j for j in range(COLS)]],
        2:[x for i in range(ROWS) for x in
           [0x400+64+idx[i]]+[0x800+idx[i]*COLS+j for j in range(COLS)]],
        3:[0x800+k*COLS for k in idx],5:updates,6:addresses,7:updates,20:idx,
        21:[x for i in range(ROWS) for x in
            [0x800+idx[i]*COLS]+old[i*COLS:(i+1)*COLS]],
        22:a[INPUTS:],23:[0x0c001000+i*COLS for i in range(ROWS)]}
    for di,expected in want.items():
        if [v for _,v in streams[di]]!=expected:
            errors.append(f"DI{di}的完整数量、顺序或阶段值不符")
    phase_ii={}
    row_intervals={}
    for name,di,width,skip in (("val读取",0,COLS+1,1),("out读取",2,COLS+1,1),
                              ("val返回",22,COLS,0),("out返回",21,COLS+1,1),
                              ("FADD结果",5,COLS,0),("写地址",6,COLS,0),("写数据",7,COLS,0)):
        source=streams[di];heads=[];gaps=[]
        for row in range(ROWS):
            block=source[row*width+skip:(row+1)*width]
            if len(block)!=COLS:
                errors.append(f"{name}第{row}行不是完整{COLS}项")
                continue
            heads.append(block[0][0])
            gaps.extend(right[0]-left[0] for left,right in zip(block,block[1:]))
        phase_ii[name]=sorted(set(gaps))
        row_intervals[name]=sorted({y-x for x,y in zip(heads,heads[1:])})
        if len(gaps)!=ROWS*(COLS-1) or phase_ii[name]!=[1]:
            errors.append(f"{name}行内必须完整固定II1，实际{phase_ii[name]}")
    last_write={};hazard_gaps=[]
    for k,address in enumerate(addresses):
        row,j=divmod(k,COLS)
        read_index=row*(COLS+1)+1+j
        if read_index>=len(streams[2]) or k>=len(streams[6]):
            continue
        read_cycle=streams[2][read_index][0]
        write_cycle=streams[6][k][0]+1
        if address in last_write:
            gap=read_cycle-last_write[address];hazard_gaps.append(gap)
            if gap<=0:
                errors.append(f"同地址0x{address:x}读取未晚于前次UDM写接受")
        last_write[address]=write_cycle
    for di in range(8,16):
        if beats(work/f"run/out/dsw_di{di}.log"):
            errors.append(f"未启动的Medm DI{di}不应有事务")
    return {"errors":errors,"phase_ii":phase_ii,"row_intervals":row_intervals,
            "read_after_write_min_gap":min(hazard_gaps) if hazard_gaps else None,
            "counts":{str(di):len(x) for di,x in streams.items()}}


def check_direct(work: Path, target: list[int], rows: list[int]) -> tuple[dict,dict]:
    """检查实际 DSW 写对并从初值重放，保持每地址独立的最新值。"""
    def read_signal(name):
        return beats(work/"run/out"/f"dsw_{name}.log")

    errors=[]
    flat_addresses=[0x800+row*COLS+j for row in rows for j in range(COLS)]
    initial=read_hex(work/"run/in/udm_mb1_init.hex")
    values=read_hex(work/"run/in/udm_mb2_init.hex")[:INPUTS]
    requests=read_signal("di0")
    idx_requests=read_signal("do26")
    old_requests=read_signal("di1")
    val_requests=read_signal("di2")
    writes=read_signal("do48")
    write_data=read_signal("do49")
    exact={
        "索引地址": (idx_requests, [0x400+i for i in range(ROWS)]),
        "原矩阵读址": (old_requests, flat_addresses),
        "增量读址": (val_requests, [0x1000+i for i in range(INPUTS)]),
        "写地址": (writes, flat_addresses),
        "FADD 写数据": (write_data, read_hex(work/"run/out/update_ref.hex")),
    }
    for label,(stream,expected) in exact.items():
        if [v for _,v in stream]!=expected:
            errors.append(f"{label}的完整数量、顺序或数据不符")
    for label,di,addrs,expected in (
        ("索引",20,idx_requests,rows),
        ("旧值",21,old_requests,read_hex(work/"run/out/old_ref.hex")),
        ("增量",22,val_requests,values),
    ):
        if read_signal(f"di{di}") != [(t+2,v) for (t,_),v in zip(addrs,expected)]:
            errors.append(f"{label}的实际读回数量、相位或数据不符")
    if sorted(idx_requests+writes)!=requests or read_signal("di3")!=write_data:
        errors.append("DSW 分时路由与实际发送和接收不一致")
    route=0
    route_image=read_hex(work/"run/in/dsw_iram_init.hex")
    for line in (work/"run/out/dsw_inst.log").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        _,pc,encoded=line.split()
        pc,word=int(pc),int(encoded,16)
        if pc>=len(route_image) or route_image[pc]!=word:
            errors.append("实际 DSW 指令与装配镜像不符")
            break
        dest=(word>>32)&31
        if not word>>63 and ((word>>37)&31)==0 and 16<=dest<=29:
            shift=(dest-16)*32
            route=(route & ~(0xffffffff<<shift)) | ((word & 0xffffffff)<<shift)
            if any((route>>(6*(24+3*port)))&63 for port in range(16) if port!=8):
                errors.append("DSW 启用了额外的 UDM 写地址端口")
                break
    if set(t for t,_ in old_requests) & set(t for t,_ in writes):
        errors.append("同一拍同时请求读写 MB1")
    unexpected=[di for di in range(4,16) if read_signal(f"di{di}")]
    if unexpected:
        errors.append(f"未启用的核存在发送事务 {unexpected}")
    paired=len(writes)==len(write_data) and all(a[0]==b[0] for a,b in zip(writes,write_data))
    if not paired:
        errors.append("真实写地址和写数据发生错拍")
    updated=initial.copy()
    last_by_address={}
    for (t,address),(_,value) in zip(writes,write_data):
        if 0x800<=address<0x800+INPUTS:
            updated[address-0x800]=value
            last_by_address[address]=t+1
    if len(updated)!=1024 or updated[:INPUTS]!=target or updated[INPUTS:]!=initial[INPUTS:]:
        errors.append("重放实际写对所得 MB1 终态或保护区不符")
    hazard_gaps=[]
    previous={}
    for (read_time,address),(write_time,_) in zip(old_requests,writes):
        if address in previous:
            hazard_gaps.append(read_time-previous[address])
        previous[address]=write_time+1
    if any(gap<=0 for gap in hazard_gaps):
        errors.append("有同地址读未晚于前一次提交")
    phase_ii,row_intervals={},{}
    for name,stream in (("val读取",val_requests),("out读取",old_requests),("写地址",writes),("写数据",write_data)):
        heads=stream[::COLS]
        row_intervals[name]=sorted({b[0]-a[0] for a,b in zip(heads,heads[1:])})
        gaps={b[0]-a[0] for i,(a,b) in enumerate(zip(stream,stream[1:]),1) if i%COLS}
        phase_ii[name]=sorted(gaps)
    t_w=[t+1 for t,_ in write_data]
    count=len(writes)
    first,last=(t_w[0],t_w[-1]) if t_w else (None,None)
    flow={"errors":errors,"phase_ii":phase_ii,"row_intervals":row_intervals,
          "read_after_write_min_gap":min(hazard_gaps) if hazard_gaps else None}
    wb={"pass":not errors,"writeback_verified":not errors,"errors":errors,
        "counts":{"output0/write_address":count,"output0/write_data":len(write_data)},
        "write_last_cycle":last,"write_data_first_cycle":first,"write_data_last_cycle":last,
        "mean_cycles_per_write_output":(last-first)/(len(t_w)-1) if len(t_w)>1 else None,
        "missing_beats":max(0,INPUTS-min(count,len(write_data))),
        "extra_beats":max(0,max(count,len(write_data))-INPUTS),
        "write_stream":[(last_by_address.get(0x800+i,0),v) for i,v in enumerate(updated[:INPUTS])]}
    return wb,flow


def print_report(result: dict, work: Path, mismatches: list[tuple[int, str, str]],
                 *, show_perf: bool = True) -> None:
    print(f"{CASE}：FP32 16x16 IndexAdd（Heavy / UPT0）")
    print(f"root           : {work}")
    print(f"reference      : {result['reference']}")
    print("写入端点       : 业务写口地址/数据接受；不添加输出核验回读")
    print(f"writeback      : {result['writeback']['pass']} / {result['writeback']['counts']}")
    for error in result["writeback"]["errors"][:8]:
        print(f"  {error}")
    print(f"行内II         : {result['flow']['phase_ii']} cyc/element")
    print(f"行首间隔       : {result['flow']['row_intervals']} cyc/row")
    print(f"同地址写后再读 : 最小{result['flow']['read_after_write_min_gap']}拍（UDM写接受到后次读源）")
    print()
    reference_name = "cmodel.hex" if result["reference"] == "cmodel" else "standard.hex"
    print(f"=== {result['reference']} vs UPU (Heavy / UPT0) ===")
    print(f"ref : {work / 'run/out' / reference_name} ({result['expected']} words)")
    data_log = "dsw_do49.log" if result["alu_count"]==2 else "dsw_di7.log"
    print(f"log : {work / 'run/out' / data_log} ({result['actual']} reconstructed final output words)")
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
        print("=== PERFORMANCE (Heavy / UPT0) ===")
        print("dtype          : fp32")
        alu_count=result["alu_count"]
        print(f"alu count      : {alu_count} ({alu_count} Heavy + 0 Medm; {alu_count} UPU cores)")
        print(f"input num      : {result['expected']}")
        net = result["mean_cycles_per_output"]
        print(f"net throughput : {net:.4g} cyc/result (write-data DI)" if net is not None
              else "net throughput : N/A (need >=2 vld beats)")
        print(f"per-alu ii     : {net * alu_count:.4g} alu*cyc/result" if net is not None
              else "per-alu ii     : N/A")
        start, end = result["e2e_start_cycle"], result["e2e_end_cycle"]
        print(f"e2e start      : cyc={start} (uctl first inst after reset)" if start is not None
              else "e2e start      : N/A")
        print(f"e2e end        : cyc={end} (末笔 UDM 写对接受)"
              if end is not None else "e2e end        : N/A")
        delay, throughput = result["e2e_delay"], result["e2e_throughput"]
        print(f"e2e delay      : {delay} cycles" if delay is not None else "e2e delay      : N/A")
        print(f"e2e throughput : {throughput:.4g} cyc/input (e2e_delay / input_num)"
              if throughput is not None else "e2e throughput : N/A")
        if throughput is not None:
            print(f"per-alu e2e    : {throughput * alu_count:.4g} alu*cyc/input")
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
        if (a & 0x7fffffff)==0 and (b & 0x7fffffff)==0:
            return "0"
        oa=(~a & 0xffffffff) if a>>31 else (a | 0x80000000)
        ob=(~b & 0xffffffff) if b>>31 else (b | 0x80000000)
        return str(abs(oa-ob))

    rows=[summary.rstrip(), "", "CONFIGURATION", json.dumps(info,indent=2,ensure_ascii=False),
          "", "DETAIL (final UDM view reconstructed from initial y and accepted writes; cycle 0 means untouched)",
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
    ap.add_argument("--distribution", choices=["regular", "random", "same", "order"], default="regular",
                    help="输入分布")
    ap.add_argument("--seed", type=int, default=20261102, help="随机输入种子")
    ap.add_argument("--n", type=int, default=ROWS, help="固定16次行更新，每行16维")
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel",
                    help="UPU 输出逐位比较的参考；同时报告模型与标准 C 的差异")
    ap.add_argument("--no-perf", action="store_true", help="省略性能明细输出")
    args = ap.parse_args()
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要 cbb_alul_ops_r0p4")
    if args.run:
        if args.n!=ROWS:
            ap.error("本轮固定n=16,d=16,out_rows=16")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work = (args.run_dir or ROOT / "run/compiler-ai/aihot" / CASE / stamp).resolve()
        work.mkdir(parents=True, exist_ok=False)
        (work / "run/in").mkdir(parents=True)
        (work / "run/out").mkdir(parents=True)
        a, b = inputs(args.n, args.distribution, args.seed)
        write_hex(work / "run/in/a.hex", a)
        write_hex(work / "run/in/b.hex", b)
        write_hex(work/"run/in/udm_mb0_init.hex",b+[0]*(1024-ROWS))
        write_hex(work/"run/in/udm_mb1_init.hex",a[:INPUTS]+[0x7fc00001]*(1024-INPUTS))
        write_hex(work/"run/in/udm_mb2_init.hex",a[INPUTS:]+[0]*(1024-INPUTS))
        info = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "n": args.n,
                "distribution": args.distribution, "seed": args.seed, "rows":ROWS,"dim":COLS,
                "a_layout":"initial_out[256],values[256]",
                "c_model_root": str(model), "model": "cbb_alul_ops_r0p4, RNE",
                "simulator": args.simulator, "define_hw": args.define_hw}
        (work / "inputs.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        try:
            for suffix in (".v", ".c", "_cmodel.c", "_check.py"):
                shutil.copy2(Path(__file__).with_name(CASE+suffix), work/(CASE+suffix))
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
        if info["case"] != CASE or (info.get("n"), info.get("rows"), info.get("dim")) != (ROWS, ROWS, COLS):
            raise ValueError("运行目录的用例或规模不符；旧规模请使用原运行检查器")
        expected = read_hex(work / "run/out/cmodel.hex")
        standard = read_hex(work / "run/out/standard.hex")
        print("重放该目录保存的本次输入和参考，不代表重新验证当前源码。")
    else:
        work, info, expected, standard = public_run(model)
    profile=info.get("writeback_profile")
    if profile not in (WRITEBACK_PROFILE,LEGACY_PROFILE):
        raise ValueError("旧运行的输出/计时口径不同，请使用原归档检查器；当前入口仅检查业务写回")
    target = expected if args.reference == "cmodel" else standard
    update_indices = read_hex(work / "run/in/b.hex")
    if len(update_indices) != ROWS or any(i >= ROWS for i in update_indices):
        raise ValueError("本次 index_add 索引不符")
    if profile==WRITEBACK_PROFILE:
        if read_hex(work/"run/out/ah14_parameters.txt")!=[ROWS,0,1,2,1]:
            raise ValueError("未装载两颗 Heavy 的直算版本")
        wb,flow=check_direct(work,target,update_indices)
        if expected!=standard:
            wb["errors"].append("独立标准 C 与保序 FADD 参考的终态不一致")
            wb["pass"]=wb["writeback_verified"]=False
    else:
        spec = {"count": INPUTS, "bank": 1, "port": 3, "address_di": 6, "data_di": 7,
                "addresses": [0x800 + update_indices[i // COLS] * COLS + i % COLS for i in range(INPUTS)],
                "check_values": False, "final_image": True}
        wb = inspect_output(work, [spec], [target], beats, extra_routes=((29, 2), (5, 21)))
        flow=check_flow(work)
        wb["errors"].extend(flow["errors"])
        wb["pass"]=wb["writeback_verified"]=not wb["errors"]
    actual = wb["write_stream"]
    mismatches = [(i, f"{e:08x}", f"{v:08x}")
                  for i, (e, (_, v)) in enumerate(zip(target, actual)) if e != v]
    diffs = [abs(f32(m) - f32(s)) for m, s in zip(expected, standard)]
    uctl_log = work / "run/out/uctl_inst.log"
    start = next((int(line.split()[0]) for line in uctl_log.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.lstrip().startswith("#")), None) if uctl_log.is_file() else None
    end = wb["write_last_cycle"] if wb["pass"] and not mismatches and len(actual) == len(target) else None
    if end is not None and profile==LEGACY_PROFILE:
        end+=1
    delay = end - start if start is not None and end is not None else None
    result = {"case": CASE, "writeback_profile": profile, "alu_count": 2 if profile==WRITEBACK_PROFILE else 4,
              "reference": args.reference, "expected": len(target),
              "flow":flow,
              "actual": len(actual), "mismatches": len(mismatches),
              "bit_match": min(len(target), len(actual)) - len(mismatches),
              "extra_beats": wb["extra_beats"],
              "missing_beats": wb["missing_beats"],
              "max_abs_error_vs_standard": max(diffs, default=0),
              "standard_bit_differences": sum(m != s for m, s in zip(expected, standard)),
              "upu_standard_bit_differences": sum(s != value for s, (_, value) in zip(standard, actual)),
              "first_output": wb["write_data_first_cycle"],
              "last_output": wb["write_data_last_cycle"],
              "mean_cycles_per_output": wb["mean_cycles_per_write_output"],
              "e2e_start_cycle": start, "e2e_end_cycle": end,
              "e2e_delay": delay, "e2e_throughput": delay / len(target) if delay is not None and target else None,
              "writeback": {k: v for k, v in wb.items() if k not in ("write_stream", "write_groups")},
              "pass": not mismatches and len(actual) == len(target) and wb["pass"]}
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
