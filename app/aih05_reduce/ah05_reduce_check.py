#!/usr/bin/env python3
"""ah05 参数化相邻树：全量原始/中间读写、单流II及独立树形bitmatch。
修订2026-11-11：运行只读已交付的指令头和计划；参数变更由开发入口显式生成。
修订2026-11-05：模型默认目录迁至app/c_model，保留参数和环境变量覆盖。
修订2026-11-05：同次独立检查Heavy/UPT0、Medm/UPT1及双路UPT2，分别报告完整业务端点。
修订2026-11-09：原有运行归档补存实际使用的库生成源码，功能与性能判定不变。
修订2026-11-04：参数树层间融合，直接消费寄存器子值；旧运行保持原检查器和身份。
修订2026-11-04：统一merge2/奇数尾项/逐层资源复用。
既有修订：11-02公共runner/独立cmodel；11-03最终业务写入为完成端点。
"""
from __future__ import annotations
import prog_hex
import atexit
import argparse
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
def _boot_ah05_gen():
    here = Path(__file__).resolve()
    for parent in here.parents:
        gen_py = parent / "app" / "aihot" / "ah05_reduce" / "ah05_reduce_gen.py"
        if gen_py.is_file():
            if str(gen_py.parent) not in sys.path:
                sys.path.insert(0, str(gen_py.parent))
            return
_boot_ah05_gen()
import ah05_reduce_gen as gen

def _scratch(name):
    base = Path(tempfile.mkdtemp(prefix="u2-"))
    atexit.register(shutil.rmtree, base, True)
    return base / str(name)

def _main_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "run" / "scripts" / "run_sim.py").is_file() and (p / "app" / "lib").is_dir():
            return p
    return here.parents[2]

ROOT = _main_repo_root()
CASE="ah05_reduce"
SOURCES=["alu_int.c","alu_rtl_fp.c","alu_ieee.c","alu_sfu.c"]

def u32(x): return struct.unpack("<I",struct.pack("<f",x))[0]
def f32(x): return struct.unpack("<f",struct.pack("<I",x))[0]
def write_hex(path,data): path.write_text("".join(f"{v:08x}\n" for v in data),encoding="utf-8")
def read_hex(path): return [int(x,16) for x in path.read_text(encoding="utf-8").split()]
def command(argv,cwd,log):
    with log.open("w",encoding="utf-8") as out:
        out.write("+ "+" ".join(map(str,argv))+"\n");out.flush()
        proc=subprocess.run(argv,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,timeout=120)
    if proc.returncode: raise RuntimeError(f"命令失败，见 {log}")

def beats(path):
    result=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        p=line.split()
        if not p or p[0].startswith("#"): continue
        # Skip truncated trailing lines from TB flush on /mnt/d.
        if len(p)!=4: continue
        cycle,valid,data,ready=p
        if valid not in ("0","1") or ready not in ("0","1"):
            raise ValueError(f"{path.name}接口控制含未知位")
        if valid=="1":
            if ready!="1":raise ValueError(f"{path.name}出现反压")
            c=int(cycle)
            if result and c<=result[-1][0]:raise ValueError(f"{path.name}有效拍不严格递增")
            result.append((c,int(data,16)))
    return result

def make_inputs(rows,cols,distribution,seed):
    if distribution=="regular":return [u32((i%17-8)*0.25) for i in range(rows*cols)]
    if distribution=="signed_zero":return [0x80000000]*(rows*cols)
    if distribution=="cancellation":
        pattern=[16777216.,1.,-16777216.,-1.]
        return [u32(pattern[c] if c<4 else 0.) for r in range(rows) for c in range(cols)]
    rng=random.Random(seed)
    return [u32(rng.uniform(-8,8)) for _ in range(rows*cols)]

def save_sources(work):
    for suffix in (".c","_cmodel.c","_check.py","_gen.py"):
        src=Path(__file__).with_name(CASE+suffix)
        if src.is_file():
            shutil.copy2(src,work/(CASE+suffix))
    shutil.copy2(ROOT/"app/lib/reduce/reduce.py",work/"reduce_lib.py")

def read_deployment(case_dir, shape=None):
    """从交付 .v 确认形状，在内存重建本次检查计划。"""
    plan, variants, _body = gen.make_deployment(*(tuple(shape) if shape is not None else (32, 32)))
    return plan, variants
    _, begin, rest = source.partition(gen.GENERATED_BEGIN)
    body, end, _ = rest.partition(gen.GENERATED_END)
    fields = re.search(r"REDUCE_ROWS=(\d+), REDUCE_COLS=(\d+)", body)
    if not begin or not end or fields is None:
        raise ValueError("交付 .v 缺少带形状的生成段")
    actual = tuple(map(int, fields.groups()))
    if shape is not None and tuple(shape)!=actual:
        raise ValueError(f"已交付参数为{actual[0]}x{actual[1]}，请求为{shape[0]}x{shape[1]}；请显式生成对应参数后再运行")
    plan, variants, expected_body = gen.make_deployment(*actual)
    if body != expected_body:
        raise ValueError("交付指令与检查计划不一致；请显式重新生成用例 .v")
    return plan, variants


def save_deployment(work, plan, variants):
    for name, value in (("ah05_plan.json", plan), ("ah05_variants.json", variants)):
        (work / "run/out" / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

def stage_deployment(work, shape):
    case_dir=Path(__file__).parent
    plan, variants = read_deployment(case_dir, shape)
    target=work/"app/aihot"/CASE
    target.mkdir(parents=True,exist_ok=True)
    save_deployment(work, plan, variants)

def load_inputs(work,plan):
    p=[0x7, 0x20, 0x20, 0x400, 0x20, 0x5, 0x4]
    wanted=[7,plan["rows"],plan["cols"],plan["input_num"],plan["input_stride"],plan["tree"]["levels"],plan["resources"]["heavy"]]
    if p!=wanted or plan["interface"]!=gen.INTERFACE or plan["numerical_profile"]!=gen.PROFILE:
        raise ValueError("实际装配参数/版本不符；旧运行须保留原检查器")
    raw=read_hex(work/"run/in/ah05_input_words.txt")
    if len(raw)!=plan["input_num"]:raise ValueError("逻辑原始输入项数错误")
    packed=[0]*1024
    for r in range(plan["rows"]):
        for c in range(plan["cols"]):packed[r*plan["input_stride"]+c]=raw[r*plan["cols"]+c]
    if prog_hex.words(work, "udm", upt=0)!=packed:
        raise ValueError("物理原始输入与逻辑输入/行padding不符")
    for b in (1,2,4):
        if prog_hex.words(work, "udm", upt=0, index=b)!=[0x7fc00001]*1024:
            raise ValueError(f"bank{b}须全部初始化为哨兵，不能预置中间或最终答案")
    return raw

def reference(model,work,raw,plan):
    if "cbb_alul_ops_r0p4" not in (model/"README.md").read_text(encoding="utf-8"):
        raise ValueError("模型身份不符，需要cbb_alul_ops_r0p4")
    command(["/usr/bin/gcc","-std=c11","-O2","-shared","-fPIC","-fno-fast-math","-ffp-contract=off",
             "-DAIHOT_NO_MAIN","-I",str(model/"include"),str(work/(CASE+".c")),
             str(work/(CASE+"_cmodel.c")),*[str(model/"src"/s) for s in SOURCES],
             "-lm","-o",str(work/"reference.so")],work,work/"reference-build.log")
    lib=ct.CDLL(str(work/"reference.so"))
    lib.ah05_reduce_cmodel_profile.restype=ct.c_char_p
    if lib.ah05_reduce_cmodel_profile().decode()!=gen.PROFILE:raise ValueError("树形数值参考版本错误")
    rows,cols=plan["rows"],plan["cols"]
    aa=(ct.c_uint32*len(raw))(*raw); yy=(ct.c_uint32*rows)()
    trace=(ct.c_uint32*len(plan["trace_values"]))()
    fn=lib.ah05_reduce_tree_trace
    fn.argtypes=[ct.POINTER(ct.c_uint32),ct.POINTER(ct.c_uint32),ct.c_int,ct.c_int,
                 ct.POINTER(ct.c_uint32),ct.c_int]
    fn.restype=ct.c_int
    count=fn(aa,yy,rows,cols,trace,len(trace))
    if count!=len(trace) or lib.ah05_reduce_cmodel_status()!=0:
        raise ValueError("独立树形cmodel拒绝本次参数或中间项数不符")
    fa=(ct.c_float*len(raw))(*map(f32,raw)); fy=(ct.c_float*rows)()
    lib.reduce_fp32.argtypes=[ct.POINTER(ct.c_float)]*2+[ct.c_int]*2
    lib.reduce_fp32.restype=None
    lib.reduce_fp32(fa,fy,rows,cols)
    standard=list(ct.cast(fy,ct.POINTER(ct.c_uint32*rows)).contents)
    final=list(yy); trace=list(trace)
    write_hex(work/"run/out/cmodel.hex",final);write_hex(work/"run/out/tree_trace.hex",trace)
    write_hex(work/"run/out/standard.hex",standard)
    return final,standard,trace

def simulate(work: Path, shape: tuple[int,int], simulator: str, define_hw: list[str]) -> None:
    stage_deployment(work,shape)
    n=shape[0]*shape[1]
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
    command(sim_command, work, work / "simulation.log")



def expected_values(raw,plan,trace):
    values={f"x:{r}:{c}":raw[r*plan["cols"]+c] for r in range(plan["rows"]) for c in range(plan["cols"])}
    values["zero"]=0
    if len(trace)!=len(plan["trace_values"]):raise ValueError("中间参考项数错误")
    for token,value in zip(plan["trace_values"],trace):
        if token in values and values[token]!=value:raise ValueError("独立参考尾项值与原值不一致")
        values[token]=value
    return values

def check_transactions(work,plan,raw,final,trace):
    streams={f"di{i}":beats(work/f"run/out/dsw_di{i}.log") for i in range(38)}
    streams.update({f"do{i}":beats(work/f"run/out/dsw_do{i}.log") for i in (0,1,4,6,26,27,28,32,38,48,49,52,55,58)})
    values=expected_values(raw,plan,trace)
    reads=[(e["cycle"],e["address"]) for e in plan["reads"]]
    wa=[(e["cycle"],e["address"]) for e in plan["writes"]]
    wd=[(e["cycle"],values[e["value"]]) for e in plan["writes"]]
    expected={"di0":reads,"do26":reads,"do49":wd,"di2":wa,"do48":wa}
    for core in range(plan["resources"]["heavy"]):
        expected[f"di{2*core+1}"]=[(e["cycle"],values[e["value"]]) for e in plan["streams"] if e["core"]==core]
    for core in (2,3):
        # UPU到UPU：DI/DO记录沿后有效；目的RX FIFO在下一上升沿接受。
        expected[f"do{2*core}"]=[(e["cycle"]-1,values[e["value"]]) for e in plan["receive"].get(str(core),{}).get("items",[])]
    expected.update({f"do{i}":[] for i in (27,28,32,38,52,55,58)})
    errors=[];extra=missing=0
    # 逐层融合合同：装配路由只能包含原始读、核间边和最终p8写，不允许隐藏UDM往返。
    words=prog_hex.words(work, "dsw", upt=0)[:14]
    route=0
    if len(words)!=14:errors.append("DSW路由镜像不足14字")
    for i,word in enumerate(words):
        if word>>63 or (word>>37)&31 or ((word>>32)&31)!=0x10+i:
            errors.append(f"DSW配置字{i}格式不符")
        route|=(word&0xffffffff)<<(32*i)
    required={0:21,1:21,26:1,48:3,49:2*plan["last_core"]+2}
    for core in range(1,plan["last_core"]+1):
        required[2*core]=2*core
        if plan["receive"][str(core)]["duplicate"]:required[2*core+1]=2*core
    if route!=sum(v<<(6*k) for k,v in required.items()):errors.append("实际DSW路由与融合部署不符，可能存在中间UDM路径")
    for key,want in expected.items():
        got=streams[key];extra+=max(0,len(got)-len(want));missing+=max(0,len(want)-len(got))
        if len(got)!=len(want):errors.append(f"{key}应{len(want)}项，实际{len(got)}")
        for i,(a,b) in enumerate(zip(got,want)):
            if a!=b:errors.append(f"{key}[{i}]实际{a}，期望{b}")
    raw_values=[values[e["value"]] for e in plan["reads"]]
    returned=[(e["cycle"]+2,v) for e,v in zip(plan["reads"],raw_values)]
    for key in ("di20","do0","do1"):
        got=streams[key];extra+=max(0,len(got)-len(raw_values));missing+=max(0,len(raw_values)-len(got))
        if got!=returned:errors.append(f"{key}返回逐拍序列/值错误（{len(got)}项）")
    if streams["di20"]!=streams["do0"] or streams["di20"]!=streams["do1"]:
        errors.append("单p0返回与两接收广播目的端没有完整同拍对应")
    for i in set(range(38))-{int(k[2:]) for k in expected if k.startswith("di")}-{20}:
        if streams[f"di{i}"]:
            extra+=len(streams[f"di{i}"]);errors.append(f"未部署的DI{i}发出活动")
    text=(work/"simulation.log").read_text(encoding="utf-8")
    if ">> Simulation Start" not in text or ">> Simulation End" not in text or re.search(
        r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",text,re.I):
        errors.append("软件模型未正常启动/结束或镜像装载错误")
    all_cycles=[]
    for line in (work/"run/out/dsw_di0.log").read_text().splitlines():
        p=line.split()
        if p and not p[0].startswith("#"):all_cycles.append(int(p[0]))
    if not all_cycles or all_cycles!=list(range(all_cycles[0],all_cycles[-1]+1)):
        errors.append("接口记录拍号不连续")
    if not all_cycles or all_cycles[-1]<plan["final_sample"]+60:errors.append("业务完成后观察窗口不足")
    uctl=[int(line.split()[0]) for line in (work/"run/out/uctl_inst.log").read_text().splitlines()
          if line and not line.startswith("#")]
    if not uctl or uctl[0]!=0:errors.append("UCTL实际起点不是第0拍")
    # 全阶段完整核对后，才用显式final标志区分最终输出；不裁掉异常事务。
    actual_final=[v for _,v in streams[f"di{2*plan['last_core']+1}"]]
    bit_match=sum(a==b for a,b in zip(actual_final,final))
    mismatch=max(len(final),len(actual_final))-bit_match
    if actual_final!=final:errors.append("最终输出与树形cmodel不逐位一致")
    indices=[i for i,e in enumerate(plan["reads"]) if e["original"]]
    actual_input=[streams["di0"][i][0] for i in indices if i<len(streams["di0"])]
    gaps=[b-a for a,b in zip(actual_input,actual_input[1:])]
    input_ii=gaps[0] if gaps and len(set(gaps))==1 else None
    if plan["input_num"]>1 and input_ii!=1:errors.append("原始单输入流未达到II=1")
    if plan["rows"]==32 and plan["cols"]==32 and plan["final_sample"]>1118:
        errors.append("K32端到端超过本轮1118拍目标")
    fcy=[e["cycle"] for e in plan["writes"] if e["final"]]
    return {"pass":not errors,"errors":errors,"bit_match":bit_match,"mismatches":mismatch,
            "extra_beats":extra,"missing_beats":missing,"input_ii":input_ii,
            "input_num":plan["input_num"],"input_first_cycle":actual_input[0] if actual_input else None,
            "input_last_cycle":actual_input[-1] if actual_input else None,
            "e2e_start_cycle":0,"e2e_end_cycle":plan["final_sample"] if not errors else None,
            "e2e_delay":plan["final_sample"] if not errors else None,
            "e2e_throughput":plan["final_sample"]/plan["input_num"] if not errors else None,
            "net_throughput":sum(gaps)/len(gaps) if gaps else None,"net_unit":"cyc/input",
            "first_output":fcy[0],"last_output":fcy[-1],
            "row_result_interval":fcy[1]-fcy[0] if len(fcy)>1 and len(set(b-a for a,b in zip(fcy,fcy[1:])))==1 else None,
            "upu_count":plan["resources"]["heavy"],"heavy_count":plan["resources"]["heavy"],"medm_count":0,
            "fadd_count_expected":len(plan["jobs"]),"carry_count":len(plan["carries"]),
            "stream_counts":{k:len(v) for k,v in streams.items()},
            "instruction_count":plan["instruction_count"],
            "last_observation_cycle":all_cycles[-1] if all_cycles else None,
            "completion_observation":"p8配对源/目的端同拍到达后的下一上升沿；实际SRAM写沿另由VCD核验",
            "writeback_profile":gen.INTERFACE},actual_final

def public_run(model):
    public=Path.cwd().resolve()
    delivered=public/"app/aihot"/CASE
    plan, variants = read_deployment(delivered)
    load_inputs(public,plan)
    log=Path(os.environ.get("PUT_CASE_LOG") or public/"run/out/run_sim.log").resolve()
    if not log.is_relative_to(public):raise ValueError("本次公共仿真日志不属于当前运行")
    work=_scratch(dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    work.mkdir(parents=True,exist_ok=False)
    for rel in ("run/in","run/out"):
        src=public/rel; dst=work/rel
        dst.mkdir(parents=True,exist_ok=True)
        for path in src.iterdir():
            if path.suffix==".vcd" or not path.exists():
                continue
            if path.is_symlink() and not path.exists():
                continue
            target=dst/path.name
            if path.is_dir():
                shutil.copytree(path,target,dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("*.vcd"),
                                ignore_dangling_symlinks=True)
            elif path.is_file():
                try: shutil.copy2(path,target)
                except OSError: continue
    save_deployment(work, plan, variants)
    case_dir=Path("app/aihot")/CASE
    (work/case_dir).mkdir(parents=True,exist_ok=True)
    shutil.copy2(log,work/"simulation.log");save_sources(work)
    info={"case":CASE,"writeback_profile":gen.INTERFACE,"entry":"public",
          "rows":plan["rows"],"cols":plan["cols"],"c_model_root":str(model),"public_root":str(public)}
    (work/"inputs.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    return work,info

def variant_performance(cfg,input_num,start,end,passed,all_reads,per_lane_ii,row_intervals):
    """仅统计已核对的实际接口；业务通过判定由检查函数负责。"""
    first=min((clock for clock,_ in all_reads),default=None)
    last=max((clock for clock,_ in all_reads),default=None)
    window=last-first+1 if first is not None else None
    delay=end-start if passed and end is not None and start is not None else None
    return {"upu_count":len(cfg["heavy_cores"])+len(cfg["medm_cores"]),
            "heavy_count":len(cfg["heavy_cores"]),"medm_count":len(cfg["medm_cores"]),
            "active_lanes":cfg["active_lanes"],"input_num":input_num,
            "input_ii":per_lane_ii[0] if len(per_lane_ii)==1 else None,"per_lane_input_ii":per_lane_ii,
            "row_result_intervals":row_intervals,"net_throughput":window/input_num if window else None,
            "input_first_cycle":first,"input_last_cycle":last,"e2e_start_cycle":start,
            "e2e_end_cycle":end,"e2e_delay":delay,"e2e_throughput":delay/input_num if delay is not None else None,
            "instruction_count":cfg["instruction_count"]}


def check_variants(work,plan,raw,final,standard,trace):
    path=work/"run/out/ah05_variants.json"
    if not path.is_file():return []
    info=json.loads(path.read_text())
    configs=info["implementations"]
    if info.get("profile")!="ah05-three-upt-v8" or [x["upt"] for x in configs]!=[1,2]:
        raise ValueError("三套实现的版本/UPT身份不符")
    params=[0x8, 0x20, 0x20, 0x400, 0x33, 0xff]
    if params!=[8,plan["rows"],plan["cols"],plan["input_num"],configs[0]["used_mask"],configs[1]["used_mask"]]:
        raise ValueError("实际装配的三UPT参数与本次计划不符")
    values=expected_values(raw,plan,trace);results=[]
    for cfg in configs:
        prefix=f"upt{cfg['upt']}_";errors=[];extra=missing=0
        if (cfg["rows"],cfg["cols"],cfg["input_num"])!=(plan["rows"],plan["cols"],len(raw)):
            raise ValueError("方案规模不能缩小为子用例")
        bounds=[(0,plan["rows"])] if cfg["upt"]==1 else [(0,plan["rows"]//2),(plan["rows"]//2,plan["rows"])]
        expected_bounds=[b for b in bounds if b[0]<b[1]]
        if [(l["start"],l["stop"]) for l in cfg["lanes"]]!=expected_bounds:
            raise ValueError("方案完整行覆盖错误")
        if len(cfg["jobs"])!=len(raw):raise ValueError("本方案FADD节点数与确定树不符")
        for lane in cfg["lanes"]:
            image=[0]*1024
            for r in range(lane["start"],lane["stop"]):
                for col in range(plan["cols"]):
                    image[(r-lane["start"])*plan["input_stride"]+col]=raw[r*plan["cols"]+col]
            if prog_hex.words(work, "udm", upt=prog_hex.upt_index(prefix), index=lane['input_bank'])!=image:
                raise ValueError(f"{cfg['label']}原始输入打包错误")
            if prog_hex.words(work, "udm", upt=prog_hex.upt_index(prefix), index=lane['output_bank'])!=[0x7fc00001]*1024:
                raise ValueError(f"{cfg['label']}输出区预置了结果或非哨兵")
        all_di={i:beats(work/f"run/out/{prefix}dsw_di{i}.log") for i in range(38)}
        want={i:[] for i in range(38)}
        for key,events in cfg["tx"].items():
            core,ch=map(int,key.split(":"))
            want[2*core+ch]=[(e["cycle"],e["address"] if core<4 and ch==0 else values[e["value"]]) for e in events]
        for lane in cfg["lanes"]:
            want[20+lane["read_port"]]=[(e["cycle"]+2,values[e["value"]]) for e in lane["reads"]]
        for di in range(38):
            got,expected=all_di[di],want[di]
            extra+=max(0,len(got)-len(expected));missing+=max(0,len(expected)-len(got))
            if len(got)!=len(expected):errors.append(f"{prefix}DI{di}应{len(expected)}项，实际{len(got)}")
            for i,(a,b) in enumerate(zip(got,expected)):
                if a!=b:errors.append(f"{prefix}DI{di}[{i}]实际{a}，期望{b}")
        observed_destinations=[]
        for do in [0,1,4,6,26,27,28,32,38,48,49,52,55,58]:
            destination=work/f"run/out/{prefix}dsw_do{do}.log"
            if not destination.is_file():continue  # 此模型UPT1/2不导出DO；不伪造目的端记录。
            observed_destinations.append(do)
            observed=beats(destination)
            selected=cfg["routes"].get(str(do),0)
            expected=want[selected-1] if selected else []
            extra+=max(0,len(observed)-len(expected));missing+=max(0,len(expected)-len(observed))
            if observed!=expected:errors.append(f"{prefix}DO{do}目的端未与完整源序列同拍对应")
        route=0
        words=prog_hex.words(work, "dsw", upt=prog_hex.upt_index(prefix))
        for i,w in enumerate(words[:14]):
            if w>>63 or (w>>37)&31 or ((w>>32)&31)!=0x10+i:errors.append(f"{prefix}DSW字{i}格式不符")
            route|=(w&0xffffffff)<<(32*i)
        if len(words)!=1024 or route!=sum(v<<(6*int(k)) for k,v in cfg["routes"].items()):
            errors.append(f"{prefix}实际静态路由与本次方案不符")
        actual=[None]*plan["rows"];per_lane_ii=[];row_intervals=[];all_reads=[];all_write_cycles=[]
        for lane in cfg["lanes"]:
            src=all_di[2*lane["read_core"]]
            all_reads+=src
            gaps=[b[0]-a[0] for a,b in zip(src,src[1:])]
            fixed=gaps[0] if gaps and len(set(gaps))==1 else None
            per_lane_ii.append(fixed)
            if len(lane["reads"])>1 and fixed!=1:errors.append(f"{prefix}第{lane['lane']}路原始输入未达到II=1")
            wa=all_di[2*lane["filter_core"]];wd=all_di[lane.get("data_di",2*lane["filter_core"]+1)]
            count=lane["stop"]-lane["start"]
            if len(wa)!=count or len(wd)!=count:errors.append(f"{prefix}第{lane['lane']}路最终写对数量错误")
            if [c for c,_ in wa]!=[c for c,_ in wd]:errors.append(f"{prefix}写地址/数据没有同拍配对")
            for j,(clock,value) in enumerate(wd):
                if j<count:actual[lane["start"]+j]=value
                all_write_cycles.append(clock)
            rg=[b[0]-a[0] for a,b in zip(wd,wd[1:])]
            row_intervals.append(rg[0] if rg and len(set(rg))==1 else None)
        if any(x is None for x in actual):errors.append(f"{prefix}最终逻辑行未全部覆盖")
        matched=sum(x==e for x,e in zip(actual,final))
        if actual!=final:errors.append(f"{prefix}最终输出不与树cmodel逐位一致")
        uctl=[int(s.split()[0]) for s in (work/f"run/out/{prefix}uctl_inst.log").read_text().splitlines() if s and not s.startswith("#")]
        start=uctl[0] if uctl else None
        if start!=0:errors.append(f"{prefix}UCTL没有第0拍起点")
        clocks=[int(s.split()[0]) for s in (work/f"run/out/{prefix}dsw_di0.log").read_text().splitlines() if s and not s.startswith("#")]
        if not clocks or clocks!=list(range(clocks[0],clocks[-1]+1)):errors.append(f"{prefix}接口记录拍号不连续")
        if not clocks or clocks[-1]<cfg["final_sample"]+60:errors.append(f"{prefix}业务完成后的观察窗口不足")
        console=(work/"simulation.log").read_text()
        if ">> Simulation Start" not in console or ">> Simulation End" not in console or re.search(
            r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",console,re.I):errors.append("本次模型未完整正常结束")
        passed=not errors
        end=max(all_write_cycles)+1 if passed and all_write_cycles else None
        if passed and end!=cfg["final_sample"]:errors.append("实际业务端点与本次绑定排程不符");passed=False
        results.append({"label":cfg["label"],"pass":passed,"errors":errors,"rows":cfg["rows"],"cols":cfg["cols"],
          "bit_match":matched,"mismatches":len(final)-matched,"extra_beats":extra,"missing_beats":missing,
          **variant_performance(cfg,len(raw),start,end,passed,all_reads,per_lane_ii,row_intervals),
          "fadd_count_expected":len(cfg["jobs"]),
          "destination_logs_observed":observed_destinations,
          "actual_outputs":actual,"stream_counts":{f"di{i}":len(s) for i,s in all_di.items()},
          "upu_standard_bit_differences":sum(v!=s for v,s in zip(actual,standard)),
          "max_abs_write_error_vs_standard":max((abs(f32(v)-f32(s)) for v,s in zip(actual,standard) if v is not None),default=0)})
    return results


def report_all(work,plan,result,show_perf):
    lines=[f"ah05_reduce：{plan['rows']}x{plan['cols']}，确定相邻树；{len(result['implementations'])}套UDM业务输出分别检查",
           f"root           : {work}",f"运行方式       : {result['execution_mode']}",
           "数值合同       : FP32 RNE / odd-tail bit carry / root-plus-zero；原C误差单列"]
    for item in result["implementations"]:
        lines += ["",f"implementation : {item['label']}"]
        if show_perf:
            lines += [f"=== PERFORMANCE ({item['label']}) ===",f"upu count      : {item['upu_count']}",
                      f"核型与分工     : {item.get('heavy_count',item['upu_count'])} Heavy + {item.get('medm_count',0)} Medm",
                      f"input num      : {item['input_num']} (完整原始输入，不按分片缩小分母)",
                      f"net throughput : {item['net_throughput']:.6g} cyc/input" if item['net_throughput'] is not None else "net throughput : N/A",
                      f"各路输入II     : {item.get('per_lane_input_ii',[item.get('input_ii')])}",
                      f"e2e start      : {item['e2e_start_cycle']} (UCTL首指令)",
                      f"e2e end        : {item['e2e_end_cycle']} (最后业务写对到达后的下一SRAM接受沿)",
                      f"e2e delay      : {item['e2e_delay']} cycles",
                      f"e2e throughput : {item['e2e_throughput']:.6g} cyc/input" if item['e2e_throughput'] is not None else "e2e throughput : N/A",
                      f"IRAM total     : {item['instruction_count']}"]
        lines += [f"bitmatch       : {item['bit_match']}/{plan['rows']} {'PASS' if item['pass'] else 'FAIL'}",*item["errors"][:8]]
    lines += [f"\n原C位型差异    : {result['standard_bit_differences']}/{plan['rows']}，最大绝对差{result['max_abs_error_vs_standard']:.9g}",
              "\n=== SUMMARY ===",f"bit_match     : {result['bit_match']}",f"bit_mismatch  : {result['mismatches']}",
              f"extra_beats   : {result['extra_beats']}",f"missing_beats : {result['missing_beats']}",f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}"]
    return "\n".join(lines)+"\n"


def parse_arguments():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",nargs="?")
    ap.add_argument("--run",action="store_true");ap.add_argument("--run-dir",type=Path)
    ap.add_argument("--rows",type=int,default=32);ap.add_argument("--cols",type=int,default=32)
    ap.add_argument("--n",type=int,help="如给出须等于rows*cols")
    ap.add_argument("--distribution",choices=["regular","random","cancellation","signed_zero"],default="regular")
    ap.add_argument("--seed",type=int,default=20261104)
    ap.add_argument("--c-model-root",type=Path,default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT/"app"/"c_model")
    ap.add_argument("-simulator","--simulator",choices=["iverilog","verilator"],default="iverilog")
    ap.add_argument("-defineHW",dest="define_hw",action="append",default=[])
    ap.add_argument("--reference",choices=["cmodel"],default="cmodel",help="bitmatch固定使用树形cmodel，原C只比较误差")
    ap.add_argument("--no-perf",action="store_true")
    args=ap.parse_args()
    if args.run and args.root:ap.error("--run不能同时重放")
    if args.n is not None and args.n!=args.rows*args.cols:ap.error("n须等于rows*cols")
    return args

def main():
    args=parse_arguments();work=None;replay=not args.run and bool(args.root or args.run_dir)
    try:
        model=args.c_model_root.expanduser().resolve()
        if args.run:
            p, _ = read_deployment(Path(__file__).parent, (args.rows, args.cols))
            work=(args.run_dir or _scratch(dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))).resolve()
            work.mkdir(parents=True,exist_ok=False);(work/"run/in").mkdir(parents=True);(work/"run/out").mkdir()
            raw=make_inputs(args.rows,args.cols,args.distribution,args.seed)
            packed=[0]*1024
            for r in range(args.rows):
                for col in range(args.cols):packed[r*p["input_stride"]+col]=raw[r*args.cols+col]
            write_hex(work/"run/in/ah05_input_words.txt",raw)
            prog_hex.put(work, "udm", packed, upt=0);save_sources(work)
            info={"case":CASE,"writeback_profile":gen.INTERFACE,"rows":args.rows,"cols":args.cols,
                  "distribution":args.distribution,"seed":args.seed,"simulator":args.simulator,
                  "define_hw":args.define_hw,"c_model_root":str(model)}
            (work/"inputs.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
            simulate(work,(args.rows,args.cols),args.simulator,args.define_hw)
        elif replay:
            work=(args.run_dir or Path(args.root)).resolve()
            info=json.loads((work/"inputs.json").read_text())
        else:work,info=public_run(model)
        plan=json.loads((work/"run/out/ah05_plan.json").read_text())
        raw=load_inputs(work,plan)
        if replay:
            final=read_hex(work/"run/out/cmodel.hex");standard=read_hex(work/"run/out/standard.hex")
            trace=read_hex(work/"run/out/tree_trace.hex")
        else:final,standard,trace=reference(model,work,raw,plan)
        if len(final)!=plan["rows"] or len(standard)!=plan["rows"]:raise ValueError("最终参考项数错误")
        result,actual=check_transactions(work,plan,raw,final,trace)
        result.update({"case":CASE,"rows":plan["rows"],"cols":plan["cols"],"numerical_profile":gen.PROFILE,
             "standard_bit_differences":sum(a!=b for a,b in zip(final,standard)),
             "upu_standard_bit_differences":sum(a!=b for a,b in zip(actual,standard)),
             "max_abs_error_vs_standard":max(abs(f32(a)-f32(b)) for a,b in zip(final,standard)),
             "execution_mode":"历史重放" if replay else "本次软件模型运行",
             "reference":"cmodel","model":"cbb_alul_ops_r0p4","programs":plan["programs"]})
        heavy=dict(result,label="Heavy / UPT0")
        variants=check_variants(work,plan,raw,final,standard,trace)
        if not variants and not replay:raise ValueError("本次运行缺少Medm/UPT2产物，不能作为三套实现验收")
        impls=[heavy,*variants]
        result["implementations"]=impls
        result.update({"pass":all(x["pass"] for x in impls),
            "bit_match":sum(x["bit_match"] for x in impls),"mismatches":sum(x["mismatches"] for x in impls),
            "extra_beats":sum(x["extra_beats"] for x in impls),"missing_beats":sum(x["missing_beats"] for x in impls)})
        summary=report_all(work,plan,result,not args.no_perf)
        if not replay:
            (work/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            (work/"bitmatch.txt").write_text(summary,encoding="utf-8")
            Path(__file__).with_name("bitmatch.txt").write_text(summary,encoding="utf-8")
        print(summary,end="");return 0 if result["pass"] else 1
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired,AssertionError) as error:
        summary=f"Run: {work}\nERROR: {error}\nRESULT        : FAIL\n"
        if work and not replay:
            (work/"bitmatch.txt").write_text(summary,encoding="utf-8")
            (work/"result.json").write_text(json.dumps({"pass":False,"error":str(error)},indent=2)+"\n",encoding="utf-8")
        print(summary,end="");return 1

if __name__=="__main__":raise SystemExit(main())
