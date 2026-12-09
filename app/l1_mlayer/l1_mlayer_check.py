#!/usr/bin/env python3
# Revision: 2026/11/05，独立C参考定义L1_REFERENCE_ONLY，隔离CPU自测入口。Codex。
"""l1_mlayer：参数化uint32矩阵乘，完整输入II=1、独立C与配对写请求验收。
Revision r0p13：Medm/UPT1 更新为 2 Medm (M4/M5，4 ALU，窗口周期 K+5)。Codex，2026/12/02。
Revision r0p12：Heavy/UPT0 更新为 2 Heavy (H0/H1，2 ALU，II=1，ALU II=2.00)。Codex，2026/12/02。
Revision r0p11：性能段输出本实现的 uint32 主精度。Codex，2026/11/30。
Revision r0p10：K>=16，连续前缀和边界差分，包含全部跨窗输入及Medm连续MAC流。Codex，2026/11/03。
Revision r0p9：M/K/N可配（K>=6），输入II从配对接受日志统计，结果间隔另列。Codex，2026/11/03。
Revision r0p8：无VCD验收恢复UPT0必需目的端日志；缺失立即失败。Codex，2026/10/28。
Revision r0p7：检查器合一；Medm四核使用双地址/双seed、交错MAC及配对写回。
Codex，2026/10/28。保留原Heavy可选VCD诊断；新Medm不套用旧七核VCD布局。
Revision r0p6：Heavy/UPT0、Medm/UPT1合并入口，逐实现输出资源与性能。Codex，2026/10/26。
原检查器r0p1至r0p4的独立C、完整输入链、真实写配对、结束和显式VCD边界保持。
"""

# l1_heavy_mlayer_check.py 的历史修订（原布局）：
# Revision r0p3: 常规验收使用现有日志；物理写入及内部退休改为 --vcd-diagnostics 可选诊断。Codex，2026-10-26。
# Revision r0p4: 合并入口统一按DSW输入侧计时，核对实际路由指令，归档交给统一入口。Codex，2026-10-26。
# Revision r0p2: 兼容 Verilator 的 TOP 层级和 VCD 信号别名，保留完整检查。ym，2026-10-21。
# Revision r0p1: 独立运行目录、C参考、实际事务/退休，FAIL返回非零。ym，2026-10-19。
# l1_medm_mlayer_check.py 的历史修订（原布局）：
# Revision r0p3: 常规验收使用现有日志；物理写入及内部退休改为 --vcd-diagnostics 可选诊断。Codex，2026-10-26。
# Revision r0p4: 镜像与日志绑定UPT1；按实际提供的DSW输入侧和路由指令验收，归档交给统一入口。Codex，2026-10-26。
# Revision r0p2: 兼容 Verilator 的 TOP 层级和 VCD 信号别名，保留完整检查。ym，2026-10-21。
# Revision r0p1: 独立运行目录、C参考、实际事务/退休，FAIL返回非零。ym，2026-10-19。

from __future__ import annotations
import argparse
import atexit
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zoneinfo import ZoneInfo

SOURCE=Path(__file__).resolve().parent
REPO=SOURCE.parents[2]
CHANNELS=(
    dict(name="Heavy / UPT0",prefix="",upus=(0,1),address=(2,3),seed=(),
         result=(0,1),returned=(20,24),window_gap=0,
         routes={0:20,1:24,26:2,38:3,48:0,49:1},required_outputs=(0,1,48,49)),
    dict(name="Medm / UPT1",prefix="upt1_",upus=(4,5),address=(8,9),seed=(),
         result=(10,11),returned=(20,24),window_gap=5,
         routes={10:20,11:24,26:8,38:9,48:10,49:11},required_outputs=()),
)
def require(ok,message):
    if not ok: raise ValueError(message)

def words(path,width=32):
    result=[]
    for token in path.read_text(encoding="utf-8").split():
        require(re.fullmatch(r"[0-9a-fA-F]{1,"+str((width+3)//4)+"}",token) is not None,
                f"镜像含未知或越界字：{path}: {token}")
        result.append(int(token,16))
    require(bool(result),f"镜像为空：{path}")
    return result

def stream(path):
    result=[];last=-1;modern=None
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():continue
        if raw.startswith("#"):
            if "cyc vld data rdy" in raw:modern=True
            elif "cyc data vld rdy" in raw:modern=False
            continue
        fields=raw.split()
        require(len(fields)==4 and modern is not None,f"日志列错误：{path}: {raw}")
        cycle=int(fields[0])
        require(cycle==last+1,f"日志周期缺失或重复：{path}: {raw}");last=cycle
        valid,data,ready=(fields[1],fields[2],fields[3]) if modern else (fields[2],fields[1],fields[3])
        require(valid in ("0","1") and ready in ("0","1"),f"未知握手：{path}: {raw}")
        if valid=="1":
            require(ready=="1" and re.fullmatch(r"[0-9a-fA-F]{1,8}",data) is not None,
                    f"有效项未接受或数据未知：{path}: {raw}")
            result.append((cycle,int(data,16)))
    require(last>=0,f"没有逐拍观察：{path}")
    return result,last

def same(expected,actual,label):
    if expected==actual:return
    index=next((i for i,(a,b) in enumerate(zip(expected,actual)) if a!=b),min(len(expected),len(actual)))
    raise ValueError(f"{label}：数量 {len(actual)}/{len(expected)}；首差异 {index}，"
                     f"应为 {expected[index:index+1]}，实际 {actual[index:index+1]}")

def instructions(path,image,dp_image=None):
    result=[]
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.startswith("#"):continue
        fields=raw.split()
        require(len(fields)==(5 if dp_image else 3),f"指令日志格式错误：{path}")
        cycle,pc,word=int(fields[0]),int(fields[1]),int(fields[2],16)
        require(cycle==len(result) and 0<=pc<len(image) and image[pc]==word,
                f"指令与本次镜像不符：{path}: {raw}")
        if dp_image:
            dp_pc=int(fields[3]);dp_word=int(fields[4],16)
            require(0<=dp_pc<len(dp_image) and dp_image[dp_pc]==dp_word,f"DP与本次镜像不符：{path}: {raw}")
        result.append((cycle,pc,word))
    require(bool(result),f"指令日志为空：{path}")
    return result

def c_reference(root,m,k,n,a,b):
    source=SOURCE/"l1_mlayer.c"
    driver='#include <inttypes.h>\n#include <stdio.h>\n#include "'+source.as_posix()+'"\n'+r"""
int main(void) {
    size_t m,k,n; dtype A[1024],B[1024],C[1024];
    if(scanf("%zu %zu %zu",&m,&k,&n)!=3 || !m || k<16 || !n ||
       m*k>1024 || k*n>1024 || m*n>1024) return 2;
    for(size_t i=0;i<m*k;i++) if(scanf("%"SCNx32,&A[i])!=1) return 2;
    for(size_t i=0;i<k*n;i++) if(scanf("%"SCNx32,&B[i])!=1) return 2;
    if(l1_mlayer(A,B,C,m,k,n)!=m*n) return 3;
    for(size_t i=0;i<m*n;i++) printf("%08"PRIx32"\n",C[i]);
    return 0;
}
"""
    # 原始C独立编译执行，包装仅处理入出参。
    with tempfile.TemporaryDirectory(prefix="codex_mlayer_",dir="/tmp") as temporary:
        work=Path(temporary);(work/"reference.c").write_text(driver,encoding="utf-8",newline="\n")
        built=subprocess.run(["/usr/bin/gcc","-DL1_REFERENCE_ONLY","-std=c11","-O2","-Wall","-Wextra","-Werror",
            "-fsanitize=undefined","-fno-sanitize-recover=all",str(work/"reference.c"),"-o",str(work/"reference")],
            capture_output=True,text=True)
        require(built.returncode==0,"独立C编译失败："+built.stderr)
        payload=f"{m} {k} {n}\n"+" ".join(f"{v:x}" for v in a[:m*k]+b[:k*n])+"\n"
        actual=subprocess.run([str(work/"reference")],input=payload,capture_output=True,text=True)
        require(actual.returncode==0,"独立C执行失败："+actual.stderr)
    (root/"run/out/c_reference.log").write_text(f"source: {source}\n"+actual.stdout,encoding="utf-8",newline="\n")
    result=[int(w,16) for w in actual.stdout.split()]
    require(len(result)==m*n,"独立C输出数量错误")
    return result

def check_routes(root,channel,active,finish):
    prefix=channel["prefix"];folder=root/"run/out"
    image=words(root/f"run/in/{prefix}dsw_iram_init.hex",64)
    trace=instructions(folder/f"{prefix}dsw_inst.log",image)
    require(trace[-1][0]>=finish,"DSW指令观察不足")
    route=0;history={}
    for cycle,pc,word in trace:
        history[cycle]=route
        if word>>63==0 and (word>>37)&31==0:
            dest=(word>>32)&31
            if 16<=dest<30:
                shift=32*(dest-16);route=(route&~(0xffffffff<<shift))|((word&0xffffffff)<<shift)
    expected=channel["routes"]
    same(sorted(expected.items()),[(dest,((route>>(6*dest))&63)-1) for dest in range(74)
                                  if (route>>(6*dest))&63],"全部DSW路由")
    for dest,source in expected.items():
        for cycle,value in active[source]:
            require((history[cycle]>>(6*dest))&63==source+1,
                    f"{prefix}C{cycle} DI{source}未接DO{dest}")
        # UPT0原有输入接收和写口观察是必查项；UPT1不补造模型未提供的DO日志。
        path=folder/f"{prefix}dsw_do{dest}.log"
        require(path.is_file() or dest not in channel["required_outputs"],
                f"{prefix}缺少必需目的端日志DO{dest}：{path}")
        if path.is_file():
            got,tail=stream(path);same(active[source],got,f"{prefix}DO{dest}完整接受")
            require(tail>=finish,f"{prefix}DO{dest}观察不足")

def check_channel(root,channel,m,k,n,a,b,expected):
    prefix=channel["prefix"];out=root/"run/out";count=m*n
    uctl_image=words(root/f"run/in/{prefix}uctl_iram_init.hex",64)
    uctl=instructions(out/f"{prefix}uctl_inst.log",uctl_image)
    finishes=[c for c,_,word in uctl if word>>63==0 and (word>>37)&31==15]
    require(len(finishes)==1,f"{prefix}缺少唯一WS_SIMEND")
    start=uctl[0][0];finish=finishes[0]
    active={};tails=[]
    for port in range(38):
        active[port],tail=stream(out/f"{prefix}dsw_di{port}.log");tails.append(tail)
    expected_sources=(
        [0x04000400+i*k+t for i in range(m) for j in range(n) for t in range(k)],
        [0x04004000+t*n+j for i in range(m) for j in range(n) for t in range(k)])
    expected_inputs=(
        [a[i*k+t] for i in range(m) for j in range(n) for t in range(k)],
        [b[t*n+j] for i in range(m) for j in range(n) for t in range(k)])
    seeds=([0x04000400+i*k-1 for i in range(m) for j in range(n)],
           [0x04004000+j-n for i in range(m) for j in range(n)])
    for port,wanted in zip(channel["address"],expected_sources):
        same(wanted,[v for _,v in active[port]],f"{prefix}全部读址 DI{port}")
    for address,port,wanted in zip(channel["address"],channel["returned"],expected_inputs):
        same([(cycle+2,value) for (cycle,_),value in zip(active[address],wanted)],
             active[port],f"{prefix}逐项读返回 DI{port}")
    for port,wanted in zip(channel["seed"],seeds):
        same(wanted,[v for _,v in active[port]],f"{prefix}全部seed DI{port}")
    address_port,data_port=channel["result"]
    data=active[data_port];addresses=active[address_port]
    same(expected,[v for _,v in data],f"{prefix}独立C完整结果")
    same([(cycle,0x04040000+index) for index,(cycle,_) in enumerate(data)],
         addresses,f"{prefix}同拍C写地址/数据")
    gap=channel["window_gap"]
    period=k+gap
    require(all(right[0]-left[0]==period for left,right in zip(data,data[1:])),
            f"{prefix}未保持周期={period}拍结果间隔")
    # 一项输入是同一归约项的A/B操作数对；两路必须同拍且完整接受。
    input_cycles=[cycle for cycle,_ in active[channel["returned"][0]]]
    same(input_cycles,[cycle for cycle,_ in active[channel["returned"][1]]],
         f"{prefix}A/B输入同拍配对")
    input_gaps=[right-left for left,right in zip(input_cycles,input_cycles[1:])]
    expected_gaps=[1+gap if (idx+1)%k==0 else 1 for idx in range(count*k-1)]
    same(expected_gaps,input_gaps,
         f"{prefix}完整输入流间隔不匹配(gap={gap})")
    input_ii=(input_cycles[-1]-input_cycles[0])/(len(input_cycles)-1)
    reference=out/f"{prefix}ref_out.hex";same(expected,words(reference),f"{prefix}生成参考")
    used=set(channel["address"]+channel["returned"]+channel["seed"]+channel["result"])
    for port in set(active)-used:require(not active[port],f"{prefix}DI{port}出现额外有效项")
    require(min(tails)>=finish and data[-1][0]<finish and min(tails)-data[-1][0]>=32,
            f"{prefix}末写请求未完成或尾部观察不足")
    check_routes(root,channel,active,finish)
    cp_counts=[]
    for unit in channel["upus"]:
        cp=words(root/f"run/in/{prefix}upu{unit}_cp_iram_init.hex",32 if unit<4 else 64)
        dp=words(root/f"run/in/{prefix}upu{unit}_dp_iram_init.hex",76) if unit<4 else None
        trace=instructions(out/f"{prefix}upu{unit}_inst.log",cp,dp)
        terminal=max(index for index,word in enumerate(cp) if word)
        require(trace[-1][0]>=finish and [pc for _,pc,_ in trace[-2:]]==[terminal,terminal],
                f"{prefix}UPU{unit}未进入本次终态")
        cp_counts.append(terminal+1)
    delay=data[-1][0]-start+1
    heavy_n = sum(1 for u in channel["upus"] if 0 <= u < 4)
    medm_n = sum(1 for u in channel["upus"] if 4 <= u < 8)
    alu_n = heavy_n + 2 * medm_n
    return dict(name=channel["name"],pass_=True,upu_count=len(channel["upus"]),
                heavy_count=heavy_n,medm_count=medm_n,alu_count=alu_n,
                per_alu_ii=(input_ii*alu_n if input_ii is not None and alu_n>0 else None),
                bit_match=count,bit_mismatch=0,input_num=count*k,
                e2e_delay=delay,e2e_throughput=delay/(count*k),
                net_throughput=input_ii,net_throughput_unit="cyc/input",
                input_first_cycle=input_cycles[0],input_last_cycle=input_cycles[-1],
                input_interval_min=min(input_gaps),input_interval_max=max(input_gaps),
                output_interval=(data[-1][0]-data[0][0])/(count-1) if count>1 else None,
                first_cycle=data[0][0],
                last_cycle=data[-1][0],finish_cycle=finish,cp_counts=cp_counts)

def verify_bank_writes(root, expected, mac_count):
    """从本次VCD读取所有UPT0 bank的实际写端口，按时钟沿检查MB8提交。"""
    wave = root / 'tb_upc_top.vcd'
    latest_input = max(path.stat().st_mtime_ns for path in (root / 'run/in').glob('*.hex'))
    if not wave.is_file() or wave.stat().st_mtime_ns < latest_input:
        raise ValueError('VCD 缺失或早于本次输入镜像；请使用带波形模型重新运行')
    scope, ids, state, before = [], {}, {}, {}
    writes, time, first_edge, previous_edge, period = [], 0, None, None, None
    prefix = 'tb_upc_top.DUT.upt0.u_udm.BANK_ARB['
    dp_prefix = 'tb_upc_top.DUT.upt0.u_upu0.u_hevy_dp'
    events = {dp_prefix + '.u_alu_hevy.u_grp4_mul.start_ok': 'mul_start',
              dp_prefix + '.u_alu_hevy.u_grp4_mul.done': 'mul_done',
              dp_prefix + '.grp4_busy': 'mul_busy',
              dp_prefix + '.r12_vld': 'operand0', dp_prefix + '.r13_vld': 'operand1'}
    for fifo in ('rx0', 'rx1', 'tx0', 'tx1'):
        events[dp_prefix + '.u_' + fifo + '_fifo.fifo_empty'] = fifo + '_empty'
    required = {'clock', 'reset', *events.values()} | {
        f'{bank}.{name}' for bank in range(16)
        for name in ('mem_cs', 'mem_rwn', 'mem_waddr', 'mem_wdata')}
    observed = set()
    mul_starts, mul_dones = 0, 0
    def integer(values, key):
        word = values.get(key, 'x')
        return None if any(ch in word for ch in 'xz') else int(word, 2)
    def consume():
        nonlocal first_edge, previous_edge, period, mul_starts, mul_dones
        if before.get('clock') != '0' or state.get('clock') != '1':
            return
        if previous_edge is not None:
            period = time-previous_edge
        previous_edge = time
        if integer(before, 'reset') != 1:
            return
        if first_edge is None:
            first_edge = time
        mul_starts += integer(before, 'mul_start') == 1
        mul_dones += integer(before, 'mul_done') == 1
        for bank in range(16):
            if integer(before, f'{bank}.mem_cs') == 1 and integer(before, f'{bank}.mem_rwn') == 0:
                addr = integer(before, f'{bank}.mem_waddr')
                data = integer(before, f'{bank}.mem_wdata')
                if addr is None or data is None:
                    raise ValueError('实际写入包含未知地址或数据')
                writes.append((bank, addr, data, time))
    with (root / 'tb_upc_top.vcd').open() as source:
        header = True
        for raw in source:
            text = raw.strip()
            if not text:
                continue
            fields = text.split()
            if header:
                if fields[0] == '$scope': scope.append(fields[2])
                elif fields[0] == '$upscope': scope.pop()
                elif fields[0] == '$var':
                    location = '.'.join(scope[1:] if scope[:1] == ['TOP'] else scope)
                    name = fields[4]
                    full = location + '.' + name
                    key = None
                    if full in events: key = events[full]
                    elif location == 'tb_upc_top.DUT' and name == 'clk': key = 'clock'
                    elif location.startswith(prefix) and location.endswith('].u_mb'):
                        bank = int(location[len(prefix):].split(']')[0])
                        if name in ('mem_cs', 'mem_rwn', 'mem_waddr', 'mem_wdata'):
                            key = f'{bank}.{name}'
                        elif name == 'rst_n': key = 'reset'
                    if key is not None:
                        ids.setdefault(fields[3], set()).add(key)
                        observed.add(key)
                elif fields[0] == '$enddefinitions':
                    if required - observed:
                        raise ValueError('实际bank/乘法观察信号缺失: ' + ', '.join(sorted(required - observed)))
                    header = False
                continue
            if text[0] == '#':
                consume(); before = dict(state); time = int(text[1:])
            elif text[0] == 'b' and len(fields) == 2 and fields[1] in ids:
                for key in ids[fields[1]]: state[key] = fields[0][1:]
            elif text[0] in '01xz' and text[1:] in ids:
                for key in ids[text[1:]]: state[key] = text[0]
        consume()
    wanted = [(8, index, value) for index, value in enumerate(expected)]
    if [(bank, addr, value) for bank, addr, value, _ in writes] != wanted:
        raise ValueError(f'实际bank写入与独立C不符: expected={len(wanted)}, actual={len(writes)}')
    if required - observed or not period or first_edge is None:
        raise ValueError('实际bank观察范围不完整')
    if mul_starts != mac_count or mul_dones != mac_count:
        raise ValueError(f'乘法实际接受/完成数错误: expected={mac_count}, start={mul_starts}, done={mul_dones}')
    if any(integer(state, key) != 0 for key in ('mul_busy', 'operand0', 'operand1')) or any(
            integer(state, fifo + '_empty') != 1 for fifo in ('rx0', 'rx1', 'tx0', 'tx1')):
        raise ValueError('终态仍有乘法占用、有效操作数或FIFO未空')
    last_cycle = (writes[-1][3]-first_edge)//period
    return [('INFO', f'MB8实际写入 {len(writes)}/{len(wanted)}，其它15个bank无写；末写cyc={last_cycle}；MUL接受/完成{mul_starts}/{mul_dones}，终态FIFO空且算子退休')], last_cycle

def save_public_artifacts(root, with_vcd=False):
    if root!=REPO:return
    stamp=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    target=root/"run/compiler-ai/l1/l1_mlayer"/(stamp+"-public")
    target.mkdir(parents=True)
    for relative in ("run/in","run/out"):
        shutil.copytree(root/relative,target/relative,
                        ignore=None if with_vcd else shutil.ignore_patterns("*.vcd"))
    for name in ("l1_mlayer.c","l1_mlayer.v","l1_mlayer_check.py","l1_mlayer_mapping.md"):
        shutil.copy2(SOURCE/name,target/name)
    current=Path(os.environ.get("PUT_CASE_LOG") or root/"run/out/run_sim.log").resolve()
    if current.is_file() and current.is_relative_to(root) and not current.is_relative_to(root/"run/out"):
        shutil.copy2(current,target/"simulation.log")
    if with_vcd and (root/"tb_upc_top.vcd").is_file():
        shutil.copy2(root/"tb_upc_top.vcd",target/"tb_upc_top.vcd")
    print(f"case artifacts : {target}")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path)
    p.add_argument("--vcd-diagnostics",action="store_true");args=p.parse_args()
    root=(args.root or (Path.cwd() if (Path.cwd()/"run/in").is_dir() else REPO)).resolve()
    atexit.register(save_public_artifacts,root,args.vcd_diagnostics)
    out=root/"run/out";rows=[]
    try:
        shapes=[tuple(map(int,(out/name).read_text().split())) for name in
                ("l1_mlayer_shape.txt","upt1_l1_mlayer_shape.txt")]
        require(shapes[0]==shapes[1] and len(shapes[0])==3,"两套矩阵形状不一致")
        m,k,n=shapes[0];require(m>0 and k>=16 and n>0 and max(m*k,k*n,m*n)<=1024,"形状超出当前驻留域")
        a,b=[words(root/f"run/in/udm_mb{bank}_init.hex") for bank in (0,4)]
        for bank,data in ((0,a),(4,b)):
            same(data,words(root/f"run/in/upt1_udm_mb{bank}_init.hex"),f"两套bank{bank}本次输入")
        sim=Path(os.environ.get("PUT_CASE_LOG") or next((p for p in
            (root/"simulation.log",out/"run_sim.log",root/"public.log") if p.is_file()),root/"simulation.log"))
        require(sim.resolve().is_relative_to(root),"运行日志不属于本次目录")
        console=sim.read_text()
        require(">> Simulation End" in console and not re.search(r"%Error|FATAL|readmem.*not found",console,re.I),
                "模型未正常结束或输入装载出错")
        expected=c_reference(root,m,k,n,a,b)
        for channel in CHANNELS:
            try: row=check_channel(root,channel,m,k,n,a,b,expected)
            except (OSError,ValueError,IndexError) as error:
                hn=sum(1 for u in channel["upus"] if 0<=u<4);mn=sum(1 for u in channel["upus"] if 4<=u<8)
                row=dict(name=channel["name"],pass_=False,upu_count=len(channel["upus"]),
                         heavy_count=hn,medm_count=mn,alu_count=hn+2*mn,error=str(error))
            rows.append(row)
        require(all(row["pass_"] for row in rows),"至少一套实现未通过完整业务检查")
        require(rows[0]["finish_cycle"]==rows[1]["finish_cycle"],"两套UCTL结束观察不同")
        if args.vcd_diagnostics:
            verify_bank_writes(root,expected,m*n*k)
            raise ValueError("新Medm布局的VCD诊断尚未移植，不能套用历史七核物理判据")
        passed=True
    except (OSError,ValueError,IndexError,subprocess.SubprocessError) as error:
        print("ERROR: "+str(error));passed=False
    for row in rows:
        print(f"=== {row['name']} ===")
        if row.get("error"):print("ERROR: "+row["error"])
        print("CHANNEL_RESULT: "+("PASS" if row["pass_"] else "FAIL"))
        print(f"=== PERFORMANCE ({row['name']}) ===")
        print("dtype          : uint32")
        print(f"alu count      : {row['alu_count']} ({row['heavy_count']} Heavy + {row['medm_count']} Medm; {row['upu_count']} UPU cores)")
        for label,key,unit in (("input num","input_num",""),("e2e delay","e2e_delay"," cycles"),
                               ("e2e throughput","e2e_throughput"," cyc/input"),
                               ("net throughput","net_throughput"," cyc/input"),
                               ("per-alu ii","per_alu_ii"," alu*cyc/input"),
                               ("output interval","output_interval"," cyc/output")):
            value=row.get(key);print(f"{label:15}: "+("N/A" if value is None else f"{value:.10g}"+unit))
        if row["pass_"]:
            print(f"输入相邻间隔 {row['input_interval_min']}..{row['input_interval_max']} cyc/input；输入首/末拍 {row['input_first_cycle']}/{row['input_last_cycle']}")
            print(f"有效CP条数 {row['cp_counts']}；首/末写对 {row['first_cycle']}/{row['last_cycle']}；WS_SIMEND={row['finish_cycle']}")
    (out/"check-result.json").write_text(json.dumps(dict(pass_=passed,implementations=rows),ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("=== SUMMARY ===")
    print("bit_match     : "+str(sum(row.get("bit_match",0) for row in rows)))
    print("bit_mismatch  : "+str(sum(row.get("bit_mismatch",0) for row in rows)))
    print("RESULT: "+("PASS" if passed else "FAIL"))
    return int(not passed)

if __name__=="__main__":raise SystemExit(main())
