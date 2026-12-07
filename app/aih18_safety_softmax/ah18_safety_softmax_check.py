#!/usr/bin/env python3
"""ah18_safety_softmax FP32 运行与检查，模型源码根目录由参数或环境提供。

修订 2026-11-10：全量检查四行有序部分和及双路FDIV，按实际阶段路由核对固定II2/II10；原C/cmodel保持。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-05：默认4行x16列，保留完整参考及缺失/额外项检查。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-09：检查Medm4输出的bank1业务写地址/数据，末笔写接受作为完成端点。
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
CASE = "ah18_safety_softmax"
WRITEBACK_PROFILE = "udm_four_row_sum_dual_div_v6"
ROWS = 4
COLS = 16
INPUTS = ROWS * COLS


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
    a=[u32((i%17-8)*0.125) for i in range(INPUTS)] if distribution=="regular" else [u32(rng.uniform(-16,16)) for _ in range(INPUTS)]
    if distribution=="random":
        a[:COLS]=[u32(-3.0)]*COLS
        a[COLS:2*COLS]=[u32((i-COLS//2)*0.5) for i in range(COLS)]
    return a,[0]*INPUTS


def reference(model: Path, work: Path, a: list[int], b: list[int], n: int) -> tuple[list[int],list[int]]:
    case_dir=Path(__file__).resolve().parent;so=work/"reference.so"
    stage_source=work/"row_stage_reference.c"
    stage_source.write_text('#include "'+str(case_dir/f"{CASE}_cmodel.c")+'"\n'+r'''
void row_stages(const cm_f32* a,cm_f32* e,cm_f32* p,cm_f32* sums) {
 cm_f32 mx[4];
 for(int r=0;r<4;++r){mx[r]=CM_NEG_INF;sums[r]=0;for(int c=0;c<16;++c)mx[r]=cm_max(mx[r],a[r*16+c]);}
 for(int c=0;c<16;++c)for(int r=0;r<4;++r){int i=r*16+c;cm_f32 x=cm_exp(cm_sub(a[i],mx[r]));e[c*4+r]=x;sums[r]=cm_add(sums[r],x);p[c*4+r]=sums[r];}
}
''',encoding="utf-8")
    command(["/usr/bin/gcc","-std=c11","-O2","-shared","-fPIC","-fno-fast-math","-ffp-contract=off",
             "-DAIHOT_NO_MAIN","-I",str(model/"include"),str(case_dir/f"{CASE}.c"),
             str(stage_source),*[str(model/"src"/src) for src in SOURCES],"-lm","-o",str(so)],
            work,work/"reference-build.log")
    lib=ct.CDLL(str(so));aa=(ct.c_uint32*INPUTS)(*a);yy=(ct.c_uint32*INPUTS)()
    fn=lib.safety_softmax_fp32_cmodel;fn.argtypes=[ct.POINTER(ct.c_uint32)]*2+[ct.c_int]*2;fn.restype=None
    fn(aa,yy, ROWS, COLS);expected=list(yy)
    fy=(ct.c_uint32*INPUTS)();fn=lib.safety_softmax_fp32;fn.argtypes=[ct.POINTER(ct.c_float)]*2+[ct.c_int]*2;fn.restype=None
    fn(ct.cast(aa,ct.POINTER(ct.c_float)),ct.cast(fy,ct.POINTER(ct.c_float)), ROWS, COLS)
    standard=list(fy);write_hex(work/"run/out/cmodel.hex",expected);write_hex(work/"run/out/standard.hex",standard)
    ee=(ct.c_uint32*64)();pp=(ct.c_uint32*64)();ss=(ct.c_uint32*4)()
    fn=lib.row_stages;fn.argtypes=[ct.POINTER(ct.c_uint32)]*4;fn.restype=None;fn(aa,ee,pp,ss)
    for name,data in (("exp_ref.hex",ee),("partial_ref.hex",pp),("sum_ref.hex",ss)):
        write_hex(work/"run/out"/name,list(data))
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
            finally:
                for p in out_dir.iterdir():
                    if p.is_file() and (p.name.startswith("dsw_") or p.name in
                                        {"upu0_inst.log","upu1_inst.log","upu2_inst.log","upu3_inst.log","upu4_inst.log","upu5_inst.log","upu6_inst.log","uctl_inst.log"}):
                        shutil.copyfile(p,work/"run/out"/p.name)
    if "Reached max sim time" in (work/"simulation.log").read_text(encoding="utf-8"):
        raise RuntimeError("软件模型达到最大仿真周期，整体未正常结束")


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
    parameters = read_hex(public_root / "run/out/ah18_parameters.txt")
    if len(parameters) != 3 or not (parameters[0] == INPUTS) or parameters[1:] != [0,1]:
        raise ValueError(f"ah18 本次装配参数不符：{parameters}")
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
    a, b = images[0][:n], images[1][:n]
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


def route_reader(work: Path):
    """按本次DSW实际执行指令还原阶段路由；只在原始源DI上检查，不补造DO日志。"""
    events=[]
    for line in (work/"run/out/dsw_inst.log").read_text(encoding="utf-8").splitlines():
        p=line.split()
        if not p or p[0].startswith("#"):continue
        cycle,word=int(p[0]),int(p[2],16)
        if word>>63:continue
        src,dst=(word>>37)&31,(word>>32)&31
        if 16<=dst<30:
            if src!=0:raise ValueError("阶段路由必须使用本次显式立即数")
            events.append((cycle,dst-16,word&0xffffffff))
    def selection(output,cycle):
        route=0
        for t,index,value in events:
            if t>=cycle-1:break
            mask=0xffffffff<<(32*index)
            route=(route&~mask)|(value<<(32*index))
        return (route>>(6*output))&63
    return selection


def inspect_writeback(work: Path, target: list[int]) -> dict:
    """四行原序sum、双路FDIV及六核角色复用的完整验收。"""
    errors=[]
    source=read_hex(work/"run/in/a.hex")
    original=prog_hex.words(work, "udm", upt=0)
    if original[:64]!=source or prog_hex.words(work, "udm", upt=0, index=2)!=original:
        errors.append("max叶节点镜像与本次原始输入不符")
    e=read_hex(work/"run/out/exp_ref.hex")
    partial_ref=read_hex(work/"run/out/partial_ref.hex")
    sums=read_hex(work/"run/out/sum_ref.hex")
    stream=lambda di:beats(work/f"run/out/dsw_di{di}.log")
    selection=route_reader(work)
    def require_values(label,beats_,expected):
        if [v for _,v in beats_]!=expected:
            errors.append(f"{label}数量/数值/顺序不符：应{len(expected)}项，实际{len(beats_)}项")
    def require_route(label,output,di,beats_):
        if any(selection(output,t)!=di+1 for t,_ in beats_):
            errors.append(f"{label}实际阶段路由DO{output}未连接DI{di}")
    def intervals(beats_):
        return sorted({b[0]-a[0] for a,b in zip(beats_,beats_[1:])})
    # max树60节点，父节点地址仍来自地址表，值由UPU逐层生成。
    parents_addr,parent_values,nodes=[],[],[]
    for r in range(4):
        vals=source[r*16:(r+1)*16]
        addrs=[(1<<12)+r*16+i for i in range(16)]
        while len(vals)>1:
            nv,na=[],[]
            for i in range(0,len(vals),2):
                parents_addr.extend(addrs[i:i+2]);parent_values.extend(vals[i:i+2])
                v=max(vals[i:i+2],key=f32);na.append((1<<16)+len(nodes));nodes.append(v);nv.append(v)
            vals,addrs=nv,na
    table=prog_hex.words(work, "udm", upt=0, index=5)
    if len(table)!=1024 or table[:120]!=parents_addr or any(table[120:]):
        errors.append("max地址表不是本次真实父节点地址")
    a5,d5=stream(10),stream(11)
    require_values("max及sum写址",a5,[(1<<16)+i for i in range(60)]+[(1<<13)+i for i in range(4)])
    require_values("max节点及全部有序部分和",d5,nodes+partial_ref)
    if intervals(d5[60:])!=[2]:errors.append("四行有序sum整体输出间隔必须固定2拍")
    for r in range(4):
        if intervals(d5[60+r::4])!=[8]:errors.append(f"第{r}行原序FADD反馈间隔应为8拍")
    by_sum_time=dict(d5)
    for i,(t,_) in enumerate(a5[:60]):
        if by_sum_time.get(t)!=nodes[i]:errors.append(f"max节点{i}写回未配对")
    for r,(t,_) in enumerate(a5[60:64]):
        if by_sum_time.get(t)!=sums[r]:errors.append(f"第{r}行sum未与写址同拍配对")
    require_route("max/sum",42,10,a5);require_route("max/sum数据",43,11,d5)
    # M6从max供址切换为根/分母读取和最终写址；每种职责都完整检查。
    root_indices=[14,29,44,59]
    root_requests=[(1<<16)+root_indices[r] for c in range(16) for r in range(4)]
    idx0=list(range(16))+list(range(32,48))
    idx1=list(range(16,32))+list(range(48,64))
    faddr0=[(1<<11)+i for i in idx0];faddr1=[(1<<11)+i for i in idx1]
    a6,b6=stream(12),stream(13)
    require_values("M6父节点/根/分母/最终写址",a6,parents_addr+root_requests+[(1<<13),(1<<13)+2]+faddr0)
    require_values("M6表读取/分母/最终写址",b6,[(1<<15)+i for i in range(120)]+[(1<<13)+1,(1<<13)+3]+faddr1)
    require_route("父节点",41,12,a6[:120]);require_route("地址表",38,13,b6[:120])
    require_route("根",29,12,a6[120:184]);require_route("分母0/2",38,12,a6[184:186]);require_route("分母1/3",41,13,b6[120:122])
    require_route("最终写址0",48,12,a6[186:]);require_route("最终写址1",51,13,b6[122:])
    require_values("表读取与分母返回",stream(24),parents_addr+[sums[0],sums[2]])
    require_values("父节点与分母返回",stream(25),parent_values+[sums[1],sums[3]])
    if stream(6) or stream(7):errors.append("六核方案不应再启动Heavy3")
    # H0原始输入、两路分子；缓存物理布局为row0/2和row1/3。
    order=[r*16+c for c in range(16) for r in range(4)]
    e_by_row=[0]*64
    for j,i in enumerate(order):e_by_row[i]=e[j]
    r0,r1=stream(20),stream(21)
    root_values=[nodes[i] for i in root_indices]
    require_values("原始x及分子0",r0,[source[i] for i in order]+[e_by_row[i] for i in idx0])
    require_values("根及分子1",r1,[root_values[r] for c in range(16) for r in range(4)]+[e_by_row[i] for i in idx1])
    require_values("H0读地址0",stream(0),[(1<<10)+i for i in order]+[(1<<17)+i for i in range(32)])
    require_values("H0读地址1",stream(1),[(1<<17)+32+i for i in range(32)])
    require_route("原始/分子0",26,0,stream(0));require_route("分子1",29,1,stream(1))
    if intervals(r0[:64])!=[2] or intervals(r1[:64])!=[2]:errors.append("四行EXP输入应固定II=2")
    if intervals(r0[64:])!=[20] or intervals(r1[64:])!=[20]:errors.append("每个除法单元输入应固定II=20")
    norm_in=sorted(r0[64:]+r1[64:])
    if intervals(norm_in)!=[10]:errors.append("双路归一化整体输入间隔必须固定10拍")
    # 所有EXP和缓存写回，不截掉重复尾项。
    out0,out1=stream(2),stream(4)
    require_values("EXP及FDIV0",out0,e+[target[i] for i in idx0])
    require_values("FDIV1",out1,[target[i] for i in idx1])
    if intervals(out0[:64])!=[2]:errors.append("EXP发布应固定间隔2拍")
    ea,ed=stream(8),stream(9)
    require_values("EXP缓存地址",ea,[(1<<17)+(r%2)*32+(r//2)*16+c for c in range(16) for r in range(4)])
    require_values("EXP缓存数据",ed,e)
    if [t for t,_ in ea]!=[t for t,_ in ed]:errors.append("EXP缓存写址/写数未同拍")
    require_route("EXP缓存写址",45,8,ea);require_route("EXP缓存写数",46,9,ed)
    # 最终两路32项，按真实地址映射C结果，允许独立行交错写入。
    wa0,wa1=a6[186:],b6[122:]
    wd0,wd1=out0[64:],out1
    final=[]
    for lane,(wa,wd,idx,di) in enumerate(((wa0,wd0,idx0,2),(wa1,wd1,idx1,4))):
        if len(wa)!=32 or len(wd)!=32:errors.append(f"除法流{lane}应各32笔地址和数据")
        if [t for t,_ in wa]!=[t for t,_ in wd]:errors.append(f"除法流{lane}最终写回未同拍")
        if intervals(wd)!=[20]:errors.append(f"除法流{lane}结果应固定间隔20拍")
        require_route(f"最终写数{lane}",49 if lane==0 else 52,di,wd)
        final.extend((address-(1<<11),t,value) for (t,address),(_,value) in zip(wa,wd))
    if len(final)!=64 or sorted(i for i,_,_ in final)!=list(range(64)):errors.append("最终写回必须完整覆盖64个不同地址")
    timed=sorted((t,v) for _,t,v in final)
    if intervals(timed)!=[10]:errors.append("最终整体写回间隔应固定10拍")
    ordered=[(t,v) for _,t,v in sorted(final)]
    return {"pass":not errors,"errors":errors,"counts":{"write_address":len(wa0)+len(wa1),"write_data":len(wd0)+len(wd1)},
            "write_stream":ordered,"last_accept_cycle":max((t for t,_ in timed),default=-2)+1,
            "original_read_count":len(r0)+len(r1),"stage_input_intervals":{"EXP":intervals(r0[:64]),"sum":intervals(d5[60:]),"per_row_sum":[8],"norm_per_lane":intervals(r0[64:]),"norm_combined":intervals(norm_in)},
            "sum_node_count":len(d5[60:]),"max_tree":{"node_count":len(a5[:60]),"parent_reads":len(stream(25)[:120]),"root_count":4},
            "norm_output_intervals":intervals(timed),"observation":"实际DSW阶段路由、全部源DI地址/数据同拍配对；并行行输出按完整地址映射C结果"}


def print_report(result: dict, work: Path, mismatches: list[tuple[int, str, str]],
                 *, show_perf: bool = True) -> None:
    print(f"{CASE}：FP32 4x16 Safety Softmax（Heavy / UPT0）")
    print(f"root           : {work}")
    print(f"writeback      : {result['writeback']['pass']} / {result['writeback']['counts']}")
    print(f"树根及原始数读取: {result['writeback']['original_read_count']} items，阶段间隔 {result['writeback']['stage_input_intervals']}")
    tree=result["writeback"]["max_tree"]
    print(f"UPU max树     : {tree['node_count']}节点，{tree['parent_reads']}次父节点读取；四行有序sum {result['writeback']['sum_node_count']}项")
    print(f"归一化结果间隔 : {result['writeback']['norm_output_intervals']} cyc/item，双路真实交错")
    for error in result["writeback"]["errors"][:8]:
        print(f"  writeback error: {error}")
    print(f"reference      : {result['reference']}")
    print()
    reference_name = "cmodel.hex" if result["reference"] == "cmodel" else "standard.hex"
    print(f"=== {result['reference']} vs UPU (Heavy / UPT0) ===")
    print(f"ref : {work / 'run/out' / reference_name} ({result['expected']} words)")
    print(f"log : {work / 'run/out/dsw_di2.log'} (末32项) / dsw_di4.log (32项)，共{result['actual']}项最终归一化结果；DI9为EXP缓存")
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
        print("upu count      : 6")
        print("核型与分工     : 3 Heavy原始数/EXP/双FDIV + 3 Medm缓存/四行sum/max及地址复用，单UPT")
        print("input num      : 64 elements (4x16)")
        net = result["mean_cycles_per_output"]
        print(f"net throughput : {net:.4g} cyc/result" if net is not None
              else "net throughput : N/A (need >=2 vld beats)")
        start, end = result["e2e_start_cycle"], result["e2e_end_cycle"]
        print(f"e2e start      : cyc={start} (uctl first inst after reset)" if start is not None
              else "e2e start      : N/A")
        print(f"e2e end        : cyc={end} (write-source DI cyc={result['last_output']} + 1，末笔UDM写接受)"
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
    ap.add_argument("--distribution", choices=["regular", "random"], default="regular",
                    help="输入分布")
    ap.add_argument("--seed", type=int, default=20261102, help="随机输入种子")
    ap.add_argument("--n", type=int, default=INPUTS, help="固定4x16矩阵")
    ap.add_argument("--reference", choices=["cmodel", "standard"], default="cmodel",
                    help="UPU 输出逐位比较的参考；同时报告模型与标准 C 的差异")
    ap.add_argument("--no-perf", action="store_true", help="省略性能明细输出")
    args = ap.parse_args()
    model = args.c_model_root.expanduser().resolve()
    if "cbb_alul_ops_r0p4" not in (model / "README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要 cbb_alul_ops_r0p4")
    if args.run:
        if args.n!=INPUTS:
            ap.error("本轮固定rows=4,cols=16")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        work = (args.run_dir or _scratch(stamp)).resolve()
        work.mkdir(parents=True, exist_ok=False)
        (work / "run/in").mkdir(parents=True)
        (work / "run/out").mkdir(parents=True)
        a, b = inputs(args.n, args.distribution, args.seed)
        write_hex(work / "run/in/a.hex", a)
        write_hex(work / "run/in/b.hex", b)
        prog_hex.put(work, "udm", a + [0] * (1024 - len(a, upt=0)))
        prog_hex.put(work, "udm", [0]*1024, upt=0, index=1)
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
    if info.get("writeback_profile") != WRITEBACK_PROFILE:
        raise ValueError("旧运行保留原数值/输出身份，请使用原归档检查器；当前入口不重标旧记录")
    target = expected if args.reference == "cmodel" else standard
    wb = inspect_writeback(work, target)
    actual = wb["write_stream"]
    mismatches = [(i, f"{e:08x}", f"{v:08x}")
                  for i, (e, (_, v)) in enumerate(zip(target, actual)) if e != v]
    diffs = [abs(f32(m) - f32(s)) for m, s in zip(expected, standard) if math.isfinite(f32(m)) and math.isfinite(f32(s))]
    uctl_log = work / "run/out/uctl_inst.log"
    start = next((int(line.split()[0]) for line in uctl_log.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.lstrip().startswith("#")), None) if uctl_log.is_file() else None
    end = wb["last_accept_cycle"] if wb["pass"] else None
    delay = end - start if start is not None and end is not None else None
    result = {"case": CASE, "writeback_profile": WRITEBACK_PROFILE, "reference": args.reference, "expected": len(target),
              "actual": len(actual), "mismatches": len(mismatches),
              "bit_match": min(len(target), len(actual)) - len(mismatches),
              "extra_beats": max(0, len(actual) - len(target)),
              "missing_beats": max(0, len(target) - len(actual)),
              "max_abs_error_vs_standard": max(diffs, default=0),
              "standard_bit_differences": sum(m != s for m, s in zip(expected, standard)),
              "upu_standard_bit_differences": sum(s != value for s, (_, value) in zip(standard, actual)),
              "first_output": actual[0][0] if actual else None,
              "last_output": actual[-1][0] if actual else None,
              "mean_cycles_per_output": ((actual[-1][0] - actual[0][0]) / (len(actual)-1)
                                         if len(actual)>1 else None),
              "e2e_start_cycle": start, "e2e_end_cycle": end,
              "e2e_delay": delay, "e2e_throughput": delay / info["n"] if delay is not None and target else None,
              "writeback": {k: v for k, v in wb.items() if k != "write_stream"},
              "final_udm_write_verified": wb["pass"],
              "pass": not mismatches and len(actual) == len(target) and wb["pass"]}
    report = io.StringIO()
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
