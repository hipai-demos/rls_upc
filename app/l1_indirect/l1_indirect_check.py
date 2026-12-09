#!/usr/bin/env python3
# Revision: 2026/11/05，独立C参考定义L1_REFERENCE_ONLY，隔离CPU自测入口。Codex。
"""indirect 双 UPT 日志业务检查；--vcd-diagnostics 额外检查内部物理行为。

Revision: r0p13，Codex，2026/10/26。合并 Heavy/Medm 公共入口，按日志可见边界
核完整有序读改写，并逐实现报告 UPU 总数。原物理 bank/FIFO 检查保留为可选诊断。
独立 C、32/64 公共规模、同址顺序、NULL 和 uint32 回绕语义保持。
Revision: r0p14，Codex，2026/10/26。兼容公共回归的 PUT_CASE_LOG 与 run/out/run_sim.log。
Revision: r0p17，Codex，2026/10/26。默认四核双UPT；历史六/七核显式baseline复核。
Revision: r0p16，Codex，2026/10/26。四核通路与单边候选检查以l1为准，旧部署和业务判据保留。
Revision: r0p15，Codex，2026/10/26。性能展示名称统一为 Heavy / UPT0、Medm / UPT1，内部标识和计时口径保持。
Revision: r0p20，Codex，2026/10/27。Heavy运行时参数及双项转发五拍；Medm判据保持。
Revision: r0p21，Codex，2026/10/27。Heavy连续参数读取、提前首项；32项完整延时上限231拍。
Revision: r0p22，Codex，2026/10/27。Heavy首项直发、接收/返回接续压缩；64项完整延时上限376拍。
Revision: r0p23，Codex，2026/10/27。Medm四核4/4，核完整中间数据及写地址隔离；32/64项上限185/313拍。
Revision: r0p24，Codex，2026/10/29。Heavy四拍前瞻日历；五拍部署显式保留为forward5。
Revision: r0p25，Codex，2026/10/29。Medm四拍主体及压缩收尾，核连续Q/DONE及原完整业务。
Revision: r0p26，Codex，2026/11/30。性能段输出本实现的 uint32 主精度。
"""

# l1_indirect_vcd.py 的历史修订（原布局）：
# Revision: r0p13，Codex，2026/10/26。合并两个UPT诊断入口；物理bank/FIFO/许可退休判据保留。
# Revision: r0p11，Codex，2026/10/22。Heavy五拍/五许可日历、实际片选写沿，原功能与退休合同保持。
# Revision: r0p12，Codex，2026/10/22。匹配数按业务桶、有效记录及返回值统计，DONE、完整存储和事务判据保持。
# Revision: r0p0，Codex，2026/10/14。从 run_case.py 移入检查函数，保留判定规则。
# Revision: r0p1，Codex，2026/10/14。核9周期输入间隔及每次桶读的实际版本，保留完整功能判定。
# Revision: r0p2，Codex，2026/10/14。核完整TX序列，拒绝被UDM丢弃的额外地址或错误有效发布。
# Revision: r0p3，Codex，2026/10/14。两路地址与数据真实TX同项同拍，避免写零初态掩盖未发布有效数据。
# Revision: r0p4，Codex，2026/10/15。按显式排程分别核9周期原地址流与8周期三词地址帧；独立C及全部物理副作用合同保持。
# Revision: r0p2，Codex，2026/10/14。公共无参数接口及实际比较数量、RESULT和性能输出。
# Revision: r0p5，Codex，2026/10/15。按公共镜像执行原C并解析公共VCD，专用VPI导出为显式诊断。
# Revision: r0p6，Codex，2026/10/15。补实际MWA/MWD配对、全部bank读写和完成后端口／队列静默，拒绝缺观察的旧诊断记录。
# Revision: r0p7，Codex，2026/10/15。寄存器候选显式核六许可四槽日历、M5运输及4/4/8，原C／完整存储／真实副作用要求保持。
# Revision: r0p8，Codex，2026/10/15。分别展示规划与实际准入间隔，判定条件保持。
# Revision: r0p9，Codex，2026/10/15。显式核独立C14候选参数重排和启动日历，原排程期望保持。
# Revision: r0p10，Codex，2026/10/15。无参数默认核正式C14，公共VCD与专项诊断沿用完整判定。

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import tempfile

# 原显式VCD诊断与独立C/日历函数合入，默认noVCD判据保持。
def _legacy_require(ok,message):
    if not ok:raise ValueError(message)

_legacy_BASE = 'tb_upc_top.DUT.upt0.'

_legacy_INPUT_PREFIX = ''

_legacy_ROOT = next(p for p in Path(__file__).resolve().parents if (p/'run_all.py').is_file())

def _legacy_retirement_signals(schedule='heavy5'):
    names=[_legacy_BASE+f'u_udm.p{port}_{kind}_vld'
           for port in range(16) for kind in ('mra','mrd','mwa','mwd')]
    for u in (range(6) if schedule=='heavy5' else range(7) if schedule.startswith('regbuf') else (1,3,4,6)):
        names.extend(_legacy_BASE+f'u_upu{u}.{kind}{lane}_vld'
                     for kind in ('di','do') for lane in (0,1))
        if u<4:
            names.extend(_legacy_BASE+f'u_upu{u}.u_hevy_dp.u_{kind}{lane}_fifo.fifo_cnt'
                         for kind in ('rx','tx') for lane in (0,1))
        else:
            names.extend(_legacy_BASE+f'u_upu{u}.u_{kind}{lane}_fifo.fifo_cnt'
                         for kind in ('di','do') for lane in (0,1))
    return names

def _legacy_read_bank(folder, bank):
    path=folder/f'run/in/{_legacy_INPUT_PREFIX}udm_mb{bank}_init.hex'
    words=path.read_text(encoding='utf-8').split()
    _legacy_require(len(words)==1024 and all(re.fullmatch(r'[0-9a-fA-F]{1,8}',x) for x in words),
            f'本次bank{bank}镜像缺字或含未知值: {path}')
    return [int(x,16) for x in words]

def _legacy_signal(state, name):
    result=state.get(name)
    _legacy_require(result is not None, f'活动VCD信号未知或缺失: {name}')
    return result

def _legacy_vcd_frames(path, wanted):
    """流式读取公共VCD，保留同一时间戳收敛前后的实际值。"""
    names, codes, stack = {}, set(), []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            words=line.split()
            if not words:continue
            if words[0]=='$scope':stack.append(words[2])
            elif words[0]=='$upscope':stack.pop()
            elif words[0]=='$var':
                name='.'.join((stack[1:] if stack[:1]==['TOP'] else stack)+[words[4]])
                if name in wanted:names[name]=words[3];codes.add(words[3])
            elif words[0]=='$enddefinitions':break
        missing=wanted-names.keys()
        _legacy_require(not missing, f'公共VCD缺少所需信号: {sorted(missing)[:5]}')
        values,pending,timestamp={}, {}, None
        for line in stream:
            words=line.split()
            if not words:continue
            item=words[0]
            if item.startswith('#'):
                if timestamp is not None:
                    before={name:values.get(code) for name,code in names.items()}
                    values.update(pending)
                    yield timestamp,before,{name:values.get(code) for name,code in names.items()}
                timestamp,pending=int(item[1:]),{}
            elif item.startswith('b') and len(words)==2 and words[1] in codes:
                bits=item[1:]
                _legacy_require(bool(re.fullmatch(r'[01xz]+',bits)), '非法VCD向量')
                pending[words[1]]=None if 'x' in bits or 'z' in bits else int(bits,2)
            elif len(item)>1 and item[0] in '01xz' and item[1:] in codes:
                pending[item[1:]]=int(item[0]) if item[0] in '01' else None
        if timestamp is not None:
            before={name:values.get(code) for name,code in names.items()}
            values.update(pending)
            yield timestamp,before,{name:values.get(code) for name,code in names.items()}

def _legacy_run_reference(folder, source, driver, input_text):
    """临时包装只负责入出参，业务计算直接调用同目录原C。"""
    driver=driver.replace('SOURCE_INCLUDE',source.as_posix())
    with tempfile.TemporaryDirectory(prefix='codex_case_reference_',dir='/tmp') as temporary:
        root=Path(temporary);program=root/'reference';c_file=root/'driver.c'
        c_file.write_text(driver,encoding='utf-8',newline='\n')
        build=subprocess.run(['/usr/bin/gcc','-DL1_REFERENCE_ONLY','-std=c11','-O2','-Wall','-Wextra','-Werror',
            '-fsanitize=undefined','-fno-sanitize-recover=undefined',str(c_file),'-o',str(program)],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        _legacy_require(build.returncode==0, '原C参考编译失败: '+build.stdout)
        actual=subprocess.run([str(program)],input=input_text,stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,text=True)
        output=folder/'run/out';output.mkdir(parents=True,exist_ok=True)
        (output/f'{_legacy_INPUT_PREFIX}c_reference.log').write_text(actual.stdout+actual.stderr,encoding='utf-8',newline='\n')
        _legacy_require(actual.returncode==0, f'原C参考执行失败({actual.returncode}): {actual.stderr}')
    print(f'C reference    : {source} (本次原始输入，直接调用原C)')
    return actual.stdout.splitlines()

def _legacy_c_reference(folder, n, nonempty, initial):
    driver=r'''
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#define L1_REFERENCE_NO_MAIN
#include "SOURCE_INCLUDE"
int main(void) {
    int n, nonempty; int32_t input[1024], saved[1024];
    uint32_t buckets[1024], trace[1024], word;
    _Static_assert(sizeof(int)==4 && sizeof(int32_t)==4, "32-bit reference required");
    if (scanf("%d %d",&n,&nonempty)!=2 || n>1024) return 2;
    for (int i=0;i<1024;i++) {
        if (scanf("%" SCNx32,&word)!=1) return 2;
        memcpy(&input[i],&word,sizeof(word));
    }
    for (int i=0;i<1024;i++) if (scanf("%" SCNx32,&buckets[i])!=1) return 2;
    for (int i=0;i<1024;i++) if (scanf("%" SCNx32,&trace[i])!=1) return 2;
    memcpy(saved,input,sizeof(input));
    int q=l1_indirect(input,buckets,n,nonempty?trace:NULL);
    if (q<0 || q>(n>0?n:0) || memcmp(input,saved,sizeof(input))) return 3;
    printf("Q %d\n",q);
    for (int i=0;i<1024;i++) printf("B %d %08" PRIx32 "\n",i,buckets[i]);
    for (int i=0;i<1024;i++) printf("T %d %08" PRIx32 "\n",i,trace[i]);
    return 0;
}
'''
    words=initial[0]+initial[1]+initial[2]
    text=f'{n} {int(nonempty)}\n'+'\n'.join(f'{word:08x}' for word in words)+'\n'
    return _legacy_run_reference(folder,Path(__file__).with_name('l1_indirect.c'),driver,text)

def _legacy_read_ram_dump(folder):
    memory=[[None]*1024 for _ in range(4)];seen=set()
    for line in (folder/'memory.txt').read_text(encoding='utf-8').splitlines():
        bank,offset,word=line.split();bank,offset=int(bank),int(offset)
        _legacy_require(0<=bank<4 and 0<=offset<1024 and (bank,offset) not in seen,'RAM导出身份重复或越界')
        _legacy_require(bool(re.fullmatch(r'[0-9a-fA-F]{1,8}',word)),'RAM导出含未知值')
        seen.add((bank,offset));memory[bank][offset]=int(word,16)
    _legacy_require(len(seen)==4096,'完整RAM导出不足四bank')
    return memory

def _legacy_read_observation(folder, initial, n, full_ram_diagnostics, schedule='heavy5'):
    path=folder/'tb_upc_top.vcd'
    if not path.is_file():
        _legacy_require(full_ram_diagnostics,f'缺少本次公共VCD: {path}')
        return _legacy_read_ram_dump(folder),(folder/'events.txt').read_text(encoding='utf-8').splitlines(),'VPI完整RAM诊断'
    clk,rst='tb_upc_top.DUT.clk','tb_upc_top.DUT.rst_n'
    watched={
        'INPUT_TX':('u_upu1.do0_vld','u_upu1.do0_data'),
        'IDX':('u_upu4.di0_vld','u_upu4.di0_data'),
        'ADDR_TX':('u_upu4.do0_vld','u_upu4.do0_data'),
        'OLD':('u_upu0.di1_vld','u_upu0.di1_data') if schedule=='heavy5' else ('u_upu6.di0_vld','u_upu6.di0_data'),
        'NEW_TX':('u_upu0.do1_vld','u_upu0.do1_data') if schedule=='heavy5' else ('u_upu6.do1_vld','u_upu6.do1_data'),
        'TRACE_ADDR_TX':('u_upu3.do0_vld','u_upu3.do0_data'),
        'MRA0':('u_udm.HOST_DECODE[0].mra_req_r','u_udm.HOST_DECODE[0].mra_i'),
        'MRA1':('u_udm.HOST_DECODE[1].mra_req_r','u_udm.HOST_DECODE[1].mra_i'),
        'BUCKET_ADDR_TX':('u_upu1.do1_vld','u_upu1.do1_data'),
        'TRACE_DATA_TX':('u_upu3.do1_vld','u_upu3.do1_data')}
    if (schedule.startswith('regbuf') or schedule=='heavy5'):watched['M5_TX']=('u_upu5.do0_vld','u_upu5.do0_data')
    wanted={clk,rst,_legacy_BASE+'u_udm.HOST_DECODE[1].mrd_vld_r',_legacy_BASE+'u_udm.HOST_DECODE[1].mrd_data_r'}
    wanted.update(_legacy_BASE+name for pair in watched.values() for name in pair)
    activity=_legacy_retirement_signals(schedule)
    wanted.update(activity)
    for port in range(16):
        wanted.update(_legacy_BASE+f'u_udm.p{port}_'+name for name in ('mwa_data','mwd_data'))
    for bank in range(16):
        wanted.update(_legacy_BASE+f'u_udm.BANK_ARB[{bank}].u_mb.mem_'+name for name in ('cs','rwn','waddr','wdata','raddr'))
    memory=[bank.copy() for bank in initial];lines=[];cycle=-1;done=None
    previous_rise=None;period=None
    for timestamp,before,after in _legacy_vcd_frames(path,wanted):
        if before.get(rst)!=1:continue
        rising=before.get(clk)==0 and after.get(clk)==1
        falling=before.get(clk)==1 and after.get(clk)==0
        if rising:
            cycle+=1
            if previous_rise is not None:
                if period is None:period=timestamp-previous_rise
                _legacy_require(timestamp-previous_rise==period,'公共VCD共同clock缺拍')
            previous_rise=timestamp
            for port in range(16):
                p=_legacy_BASE+f'u_udm.p{port}_'
                if _legacy_signal(before,p+'mwa_vld'):
                    valid=_legacy_signal(before,p+'mwd_vld')
                    word=_legacy_signal(before,p+'mwd_data') if valid else 0
                    lines.append(f'P {cycle} {port} {_legacy_signal(before,p+"mwa_data"):08x} {valid} {word:08x}')
            for bank in range(16):
                p=_legacy_BASE+f'u_udm.BANK_ARB[{bank}].u_mb.mem_'
                if _legacy_signal(before,p+'cs') and not _legacy_signal(before,p+'rwn'):
                    offset=_legacy_signal(before,p+'waddr');word=_legacy_signal(before,p+'wdata')
                    _legacy_require(bank in (1,2,3) and 0<=offset<1024,'非业务bank写入或地址越界')
                    memory[bank][offset]=word
                    lines.append(f'W {cycle} {bank} {offset:x} {word:08x}')
                    if bank==3 and offset==9 and word==1 and done is None:
                        done=cycle;lines.append(f'DONE {cycle}')
            for label,(valid,data) in watched.items():
                if _legacy_signal(after,_legacy_BASE+valid):
                    lines.append(f'E {cycle} {label} {_legacy_signal(after,_legacy_BASE+data):08x}')
            busy=int(any(_legacy_signal(after,name) for name in activity))
            lines.append(f'Q {cycle} {busy}')
        elif falling and cycle>=0:
            p=_legacy_BASE+'u_udm.HOST_DECODE[1].'
            if _legacy_signal(after,p+'mrd_vld_r'):
                lines.append(f'R {cycle+0.5:.1f} {_legacy_signal(after,p+"mrd_data_r"):08x}')
            for bank in range(16):
                p=_legacy_BASE+f'u_udm.BANK_ARB[{bank}].u_mb.mem_'
                if _legacy_signal(before,p+'cs') and _legacy_signal(before,p+'rwn'):
                    lines.append(f'B {cycle+0.5:.1f} {bank} {_legacy_signal(before,p+"raddr"):x}')
    _legacy_require(cycle>=0,'VCD缺少复位后的实际执行')
    lines.append(f'END {cycle} {done if done is not None else -1}')
    if full_ram_diagnostics:_legacy_require(_legacy_read_ram_dump(folder)==memory,'VCD写沿回放与完整RAM导出不同')
    return memory,lines,'公共VCD真实TX/物理读写及完整初态回放'

def _legacy_regbuf_calendar(raw,n,frame=4,credits=6,return_delay=8):
    """按已选有限缓冲协议独立排期；C数值和真实副作用仍由原C比较。"""
    source=[];admit=[];transport=[];previous=0
    for i,idx in enumerate(raw):
        address=(idx&1023)+(int(0<=idx<n)<<11)
        start=frame*i if i<credits else max(source[-1]+frame,admit[i-credits]+return_delay)
        compare=max(start+13,admit[-1]+frame-3 if admit else 0)
        wait=frame if (address>>11)&1 and address==previous else 0
        published=compare+3+wait
        source.append(start);admit.append(published)
        transport.extend(((compare+2,int(address!=previous)),(published,address)))
        previous=address
    return source,admit,sorted(transport)

def _legacy_check(folder,n=None,raw=None,nonempty=None,initial=None,*,full_ram_diagnostics=False,schedule='heavy5'):
    if initial is None:n,raw,nonempty,initial=_legacy_load_inputs(folder)
    if schedule not in ('medm9','medm8','regbuf','regbuf_c14','heavy5'):raise ValueError('未识别的显式排程')
    regbuf=(schedule.startswith('regbuf') or schedule=='heavy5')
    c14=schedule in ('regbuf_c14','heavy5')
    frame=5 if schedule=='heavy5' else 4
    credits=5 if schedule=='heavy5' else 6
    first_input=14 if c14 else 64
    parameter_offsets=[0,2,3,1] if c14 else list(range(4))
    numeric=schedule in ('medm8','regbuf','regbuf_c14','heavy5')
    interval_target=f'{frame}/{frame}/{2*frame}，{credits}许可限流' if regbuf else 8 if numeric else 9
    expected={1:[],2:[]};q=None
    for line in _legacy_c_reference(folder,n,nonempty,initial):
        p=line.split()
        if p[0]=='Q':q=int(p[1])
        else:expected[1 if p[0]=='B' else 2].append(int(p[2],16))
    _legacy_require(q is not None and 0<=q<=max(n,0) and len(expected[1])==len(expected[2])==1024,'独立C返回或完整数量不符')
    memories,observations,evidence=_legacy_read_observation(folder,initial,n,full_ram_diagnostics,schedule)
    end=None;done=None;events=[];writes=[];snapshots=[];bucket_returns=[]
    port_writes=[];physical_reads=[];activity=[]
    for line in observations:
        p=line.split()
        if not p or p[0]=='#':continue
        if p[0]=='E':events.append((int(p[1]),p[2],int(p[3],16)))
        elif p[0]=='W':writes.append((int(p[1]),int(p[2]),int(p[3],16),int(p[4],16)))
        elif p[0]=='R':bucket_returns.append((float(p[1]),int(p[2],16)))
        elif p[0]=='P':port_writes.append((int(p[1]),int(p[2]),int(p[3],16),int(p[4]),int(p[5],16)))
        elif p[0]=='B':physical_reads.append((float(p[1]),int(p[2]),int(p[3],16)))
        elif p[0]=='Q':activity.append((int(p[1]),int(p[2])))
        elif p[0]=='DONE':done=int(p[1])
        elif p[0]=='END':end=int(p[1])
        elif p[0]=='S':snapshots.append(line)
    errors=[]
    if done is None:errors.append('未观察到完成字写入')
    if end is None or (done is not None and end<done+64):errors.append('完成后静默观察不完整')
    if end is None or [c for c,_ in activity]!=list(range(end+1)):
        errors.append('缺少逐周期完整端口／队列观察；旧VPI记录须提供公共VCD或重新运行')
    if done is not None and any(c>=done and busy for c,busy in activity):
        errors.append('完成时或完成后仍有端口／收发／队列活动')
    for bank in (1,2):
        difference=next((i for i,(a,b) in enumerate(zip(expected[bank],memories[bank])) if a!=b),None)
        if difference is not None:errors.append(f'bank{bank}[{difference}]期望{expected[bank][difference]:08x}，实际{memories[bank][difference]:08x}')
    if memories[0]!=initial[0]:errors.append('只读input或保持区发生变化')
    for i,value in enumerate(initial[3]):
        target=q if i==8 else 1 if i==9 else value
        if memories[3][i]!=target:errors.append(f'参数／返回bank3[{i}]期望{target:08x}，实际{memories[3][i]:08x}');break
    input_reads=[(c,v) for c,label,v in events if label=='MRA0' and (v>>26)&3==1]
    expected_input_addresses=[0x04000400+i for i in range(max(n,0))]
    if [v for _,label,v in events if label=='INPUT_TX']!=[0x2000+i for i in parameter_offsets]+expected_input_addresses:
        errors.append('供数核真实TX的参数／输入数量或地址错误')
    if c14 and [(c,v) for c,label,v in events if label=='INPUT_TX' and v in range(0x2000,0x2004)]!=list(zip((4,7,10,11),(0x2000,0x2002,0x2003,0x2001))):
        errors.append('C14候选参数发布未满足C4/7/10/11的新顺序')
    if [v for _,v in input_reads]!=[0x04000400+i for i in range(max(n,0))]:errors.append('真实输入请求数量／地址顺序错误')
    input_intervals=[b[0]-a[0] for a,b in zip(input_reads,input_reads[1:])]
    if regbuf:
        source_calendar,admit_calendar,m5_transport=_legacy_regbuf_calendar(raw,n,frame,credits,9 if frame==5 else 8)
        source_calendar=[first_input+t for t in source_calendar]
        admit_calendar=[first_input+t for t in admit_calendar]
        m5_transport=[(first_input+c,v) for c,v in m5_transport]
        if [c for c,_ in input_reads]!=[c+1 for c in source_calendar]:
            errors.append(f'寄存器候选input请求未满足首项C{first_input}及{credits}许可返回限流日历')
    elif any(interval!=interval_target for interval in input_intervals):errors.append(f'相邻真实输入请求未保持{interval_target}周期间隔')
    valid=[idx for idx in raw if 0<=idx<n]
    if [off for _,bank,off in physical_reads if bank==3]!=parameter_offsets:
        errors.append('实际参数读地址／数量不符')
    if [off for _,bank,off in physical_reads if bank==0]!=list(range(max(n,0))):
        errors.append('实际input读地址／数量不符')
    if [off for _,bank,off in physical_reads if bank==1]!=valid:
        errors.append('实际桶读身份／数量不符')
    if any(bank not in (0,1,3) for _,bank,_ in physical_reads):errors.append('其他bank发生读取')
    bucket_reads=[(c,v) for c,label,v in events if label=='MRA1']
    if numeric:
        expected_address_words=[]
        final_addresses=[]
        for idx in raw:
            permit=int(0<=idx<n)
            local=idx&1023
            address=local+(permit<<11)
            expected_address_words.extend((permit,local,address))
            final_addresses.append(address)
        address_tx=[(c,v) for c,label,v in events if label=='ADDR_TX']
        if [v for _,v in address_tx]!=expected_address_words:
            errors.append('8周期三词地址帧不符：许可／局部word必须零bank，最终地址必须逐项范围许可')
        expected_address_cycles=[c-1+offset for c,_ in input_reads for offset in (7,8,9)]
        if [c for c,_ in address_tx]!=expected_address_cycles:errors.append('8周期三词地址帧时隙错误')
        if regbuf:
            actual_m5=[(c,v) for c,label,v in events if label=='M5_TX']
            if actual_m5!=m5_transport:errors.append('UPU5比较词／真实准入数量、值或所选帧日历错误')
            legal_requests=[(c+1,v) for c,v in m5_transport if (v>>10)&0xffff]
        else:
            if n>0 and (not input_reads or input_reads[0][0]!=43):errors.append('8周期候选首input真实TX未在C42')
            legal_requests=[(c+1,v) for c,v in address_tx if (v>>10)&0xffff]
        if bucket_reads!=legal_requests:
            errors.append('8周期合法桶读请求数量／地址／相位错误')
        # 当前HOST_DECODE在此观察点丢弃零mask；真实TX仍严格核全部三个词。
        expected_bucket_addresses=final_addresses
    else:
        if [v for _,label,v in events if label=='ADDR_TX']!=[0x04000800+idx for idx in valid]:
            errors.append('桶地址真实TX错误，invalid不得发布或依赖UDM丢弃')
        if [v for _,v in bucket_reads]!=[0x04000800+idx for idx in valid]:errors.append('桶读请求数量／地址顺序错误')
        expected_bucket_addresses=[0x04000800+idx for idx in valid]
    output_values=initial[1].copy();expected_writes=[];trace_values=[];expected_old=[]
    for idx in valid:
        expected_old.append(output_values[idx])
        output_values[idx]=(output_values[idx]+1)&0xffffffff
        expected_writes.append((idx,output_values[idx]));trace_values.append(output_values[idx])
    if [value for _,value in bucket_returns]!=expected_old:errors.append('桶实际读返回数量／旧值版本错误')
    if [v for _,label,v in events if label=='NEW_TX']!=trace_values:errors.append('加一核真实TX的新值数量／版本错误')
    bucket_address_tx=[(c,v) for c,label,v in events if label=='BUCKET_ADDR_TX']
    if [v for _,v in bucket_address_tx]!=expected_bucket_addresses:errors.append('桶写地址真实TX数量／地址错误')
    paired_address_tx=[(c,v) for c,v in bucket_address_tx if not numeric or (v>>10)&0xffff]
    if [c for c,_ in paired_address_tx]!=[c for c,label,_ in events if label=='NEW_TX']:
        errors.append('桶写地址与新值真实TX未同项同拍配对')
    legal_port_writes=[]
    for c,port,address,data_valid,value in port_writes:
        mask=(address>>10)&0xffff
        if port not in (1,2) or address>>28 or (address>>26)&3 not in (0,1) or mask&(mask-1):
            errors.append(f'C{c} p{port}实际MWA端口／模式／bank mask非法')
            continue
        if mask:
            if data_valid!=1:errors.append(f'C{c} p{port}合法MWA缺同拍有效MWD')
            legal_port_writes.append((c,mask.bit_length()-1,address&1023,value))
        elif not numeric or port!=1:
            errors.append(f'C{c} p{port}出现非本排程的零mask写运输')
    if legal_port_writes!=writes:errors.append('实际MWA/MWD完整写对与全部bank物理提交不符')
    if [(c,address) for c,port,address,_,_ in port_writes if port==1]!=[(c+2,address) for c,address in bucket_address_tx]:
        errors.append('桶写地址真实TX至实际MWA的身份／数量／相位不符')
    if regbuf:
        if [c for c,_ in bucket_address_tx]!=[c+(9 if frame==5 else 7) for c in admit_calendar]:errors.append(f'桶MWA未在逐项准入后{9 if frame==5 else 7}周期发布')
        if [c for c,_ in bucket_returns]!=[c+1.5 for c,idx in zip(admit_calendar,raw) if 0<=idx<n]:
            errors.append('寄存器候选桶实际读旧值相位错误')
        if [c for c,bank,_,_ in writes if bank==1]!=[c+(11 if frame==5 else 9) for c,idx in zip(admit_calendar,raw) if 0<=idx<n]:
            errors.append(f'桶实际写入未在准入后{11 if frame==5 else 9}周期提交')
    elif numeric:
        if [c for c,_ in bucket_address_tx]!=[c-1+16 for c,_ in input_reads]:errors.append('8周期每项最终桶写址未在相对16真实发布')
        expected_read_cycles=[c-1+10.5 for (c,_),idx in zip(input_reads,raw) if 0<=idx<n]
        if [c for c,_ in bucket_returns]!=expected_read_cycles:errors.append('8周期实际桶读返回相位／数量错误')
        if [c for c,bank,_,_ in writes if bank==1]!=[c-1+18 for (c,_),idx in zip(input_reads,raw) if 0<=idx<n]:
            errors.append('8周期实际桶写入未在相对18提交')
    expected_trace_addresses=([0x04001000+i for i in range(q)] if nonempty else [])+[0x2008,0x2009]
    if [v for _,label,v in events if label=='TRACE_ADDR_TX']!=expected_trace_addresses:
        errors.append('记录核真实TX的写流／返回／完成地址错误')
    trace_data_tx=[(c,v) for c,label,v in events if label=='TRACE_DATA_TX']
    if [v for _,v in trace_data_tx]!=(trace_values if nonempty else [])+[q,1]:errors.append('记录／返回／完成数据真实TX数量或值错误')
    if [c for c,_ in trace_data_tx]!=[c for c,label,_ in events if label=='TRACE_ADDR_TX']:
        errors.append('记录／返回／完成地址与数据真实TX未同项同拍配对')
    if [(c,address) for c,port,address,_,_ in port_writes if port==2]!=[(c+2,value) for c,label,value in events if label=='TRACE_ADDR_TX']:
        errors.append('记录／返回／完成真实TX至实际MWA的身份／数量／相位不符')
    if [(off,v) for _,bank,off,v in writes if bank==1]!=expected_writes:errors.append('桶实际写沿的数量／地址／数据／顺序错误')
    if [(off,v) for _,bank,off,v in writes if bank==2]!=(list(enumerate(trace_values)) if nonempty else []):errors.append('顺序记录实际写入错误或NULL产生写入')
    if [(off,v) for _,bank,off,v in writes if bank==3]!=[(8,q),(9,1)]:errors.append('返回与完成实际写入顺序错误')
    if any(bank not in (1,2,3) for _,bank,_,_ in writes):errors.append('非业务bank发生写入')
    if [c for c,bank,off,value in writes if bank==3 and off==9 and value==1]!=[done]:
        errors.append('完成事件与唯一实际完成字提交不符')
    if done is not None and any(c>done for c,bank,off,value in writes):errors.append('完成后仍有存储副作用')
    if done is not None and (any(c>done for c,label,value in events) or
                             any(c>done for c,_ in bucket_returns) or
                             any(c>done for c,_,_ in physical_reads) or
                             any(c>done for c,_,_,_,_ in port_writes)):
        errors.append('完成后仍有真实收发、请求或读返回')
    comparison_expected=expected[1][:max(n,0)]+(expected[2][:q] if nonempty else [])+[q]
    comparison_actual=memories[1][:max(n,0)]+(memories[2][:q] if nonempty else [])+[memories[3][8]]
    counts_complete=len(expected[1])==len(expected[2])==1024 and q is not None
    bit_match=sum(a==b for a,b in zip(comparison_expected,comparison_actual)) if counts_complete else None
    bit_mismatch=len(comparison_expected)-bit_match if counts_complete else None
    result=dict(status='FAIL' if errors else 'PASS',errors=errors,n=n,updates=q,write_values_nonempty=nonempty,
                done_cycle=done,last_observed_cycle=end,input_reads=input_reads,bucket_reads=bucket_reads,
                writes=writes,key_events=events,scope='独立C完整桶／写流／返回／保持区、实际请求与写沿及完成后64周期静默')
    result['input_intervals']=input_intervals
    result['schedule']=schedule
    result['input_interval_target']=interval_target
    if regbuf:
        result['planned_input_tx']=source_calendar
        result['planned_admit_tx']=admit_calendar
        result['planned_admit_intervals']=[b-a for a,b in zip(admit_calendar,admit_calendar[1:])]
        actual_admit=[c for c,label,_ in events if label=='M5_TX' and (c-first_input-16)%frame==0]
        result['actual_admit_tx']=actual_admit
        result['admit_intervals']=[b-a for a,b in zip(actual_admit,actual_admit[1:])]
    result['bucket_returns']=bucket_returns
    result['evidence']=evidence
    result['full_ram_diagnostics']=full_ram_diagnostics
    result['port_writes']=port_writes
    result['physical_reads']=physical_reads
    result['retirement_checked']=end is not None and [c for c,_ in activity]==list(range(end+1))
    result.update(bit_match=bit_match,bit_mismatch=bit_mismatch,
                  comparison_scope=f'{max(n,0)}项业务桶、{q if nonempty else 0}项有效记录及返回值Q；DONE、完整存储保持、实际事务与退休另查')
    if done is not None and n>0:result['cycles_per_input']=(done+1)/n
    if full_ram_diagnostics:
        (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    return result

def _legacy_load_inputs(folder):
    """从本次公共镜像取原始输入和初态，不依赖专用参考文件。"""
    initial=[_legacy_read_bank(folder,bank) for bank in range(4)]
    n=initial[3][0]-(1<<32) if initial[3][0]&(1<<31) else initial[3][0]
    _legacy_require(n<=1024 and initial[3][1] in (0,1),'参数超出本例驻留域或NULL标记非法')
    _legacy_require(initial[3][2:4]==[0x04000400,0x04001000],'本例固定输入/记录布局不符')
    nonempty=bool(initial[3][1])
    raw=[word-(1<<32) if word&(1<<31) else word for word in initial[0][:max(n,0)]]
    return n,raw,nonempty,initial


IMPLEMENTATIONS = (
    dict(name='l1_indirect_heavy', upt=0, prefix='', schedule='heavy5',
         frame=5, credits=5, return_delay=9, new_channel=1,
         upus=tuple((0, u) for u in range(6))),
    dict(name='l1_indirect_medm', upt=1, prefix='upt1_', schedule='regbuf_c14',
         frame=4, credits=6, return_delay=8, new_channel=13,
         upus=tuple((1, u) for u in range(7))),
)
require = _legacy_require


def read_simulation_log(folder):
    """兼容公共回归与独立运行，模型结束记录必须属于本次运行目录。"""
    explicit = os.environ.get('PUT_CASE_LOG')
    if explicit:
        path = Path(explicit).expanduser().resolve()
    else:
        path = next((path for path in (
            folder / 'simulation.log', folder / 'run/out/run_sim.log', folder / 'public.log')
            if path.is_file()), folder / 'simulation.log')
    require(path.resolve().is_relative_to(folder.resolve()),
            f'模型日志不属于本次运行目录：{path}')
    return path.read_text(encoding='utf-8')


def configure(implementation):
    global _legacy_INPUT_PREFIX, _legacy_BASE
    _legacy_INPUT_PREFIX = implementation['prefix']
    _legacy_BASE = f"tb_upc_top.DUT.upt{implementation['upt']}."


def load_stream(path):
    """完整逐拍日志；当前持续就绪合同要求每个有效词同拍被接受。"""
    lines = path.read_text(encoding='utf-8').splitlines()
    require(lines and re.fullmatch(r'# cyc vld data rdy(?: \(upt[0-3]\))?', lines[0].strip()),
            f'日志格式不符：{path.name}')
    rows, beats = [], []
    for line in lines[1:]:
        if not line.strip() or line.startswith('#'):
            continue
        p = line.split()
        require(len(p) == 4, f'{path.name} 日志行不完整：{line}')
        cycle = int(p[0])
        require(p[1] in ('0', '1') and p[3] in ('0', '1'),
                f'{path.name} valid/ready 未知：{line}')
        require(cycle == len(rows), f'{path.name} 周期不连续：{cycle}')
        rows.append(cycle)
        if p[1] == '1':
            require(p[3] == '1', f'{path.name} C{cycle} 有效词未被接受')
            require(bool(re.fullmatch(r'[0-9a-fA-F]{8}', p[2])),
                    f'{path.name} C{cycle} 有效数据未知')
            beats.append((cycle, int(p[2], 16)))
    require(rows, f'{path.name} 缺少逐拍观察')
    return rows[-1], beats


def load_instructions(path, image):
    """把实际执行的控制指令绑定到本次装配镜像。"""
    words = [int(x, 16) for x in image.read_text(encoding='utf-8').split()]
    result = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        p = line.split()
        require(len(p) == 3, f'{path.name} 指令日志行不完整')
        cycle, pc, instruction = int(p[0]), int(p[1]), int(p[2], 16)
        require(cycle == len(result), f'{path.name} 周期不连续')
        require(0 <= pc < len(words) and words[pc] == instruction,
                f'{path.name} C{cycle} 执行指令不属于本次镜像')
        result.append((cycle, pc, instruction))
    require(result, f'{path.name} 缺少执行记录')
    return result


def check_logs(folder, implementation):
    configure(implementation)
    n, raw, nonempty, initial = _legacy_load_inputs(folder)
    expected, q = {1: [], 2: []}, None
    for line in _legacy_c_reference(folder, n, nonempty, initial):
        p = line.split()
        if p[0] == 'Q':
            q = int(p[1])
        else:
            expected[1 if p[0] == 'B' else 2].append(int(p[2], 16))
    require(q is not None and len(expected[1]) == len(expected[2]) == 1024,
            '独立 C 参考数量不完整')
    prefix = implementation['prefix']
    output = folder / 'run/out'
    streams, observed_ends = {}, []
    for channel in range(38):
        end, beats = load_stream(output / f'{prefix}dsw_di{channel}.log')
        streams[channel] = beats
        observed_ends.append(end)
    require(len(set(observed_ends)) == 1, '本 UPT 各路日志观察尾部不同')
    uctl = load_instructions(output / f'{prefix}uctl_inst.log',
                             folder / f'run/in/{prefix}uctl_iram_init.hex')
    dsw = load_instructions(output / f'{prefix}dsw_inst.log',
                            folder / f'run/in/{prefix}dsw_iram_init.hex')
    end = observed_ends[0]
    require(uctl[-1][0] == dsw[-1][0] == end, '控制和数据日志尾部不一致')
    finish = [c for c, _, inst in uctl
              if inst >> 63 == 0 and (inst >> 37) & 31 == 15]
    require(len(finish) == 1, 'UCTL 缺少唯一 WS_SIMEND 正常结束指令')
    simulation = read_simulation_log(folder)
    require('>> Simulation End' in simulation and '$finish' in simulation
            and not re.search(r'(?i)%Error|\bFATAL\b|\bAssertion failed\b', simulation),
            '本次模型没有正常结束')
    errors = []

    def check(ok, message):
        if not ok:
            errors.append(message)

    def values(channel):
        return [v for _, v in streams[channel]]

    count = max(n, 0)
    parameters = [0x2000, 0x2002, 0x2003, 0x2001]
    parameter_values = [initial[3][i] for i in (0, 2, 3, 1)]
    frame, credits = implementation['frame'], implementation['credits']
    source, admits, transport = _legacy_regbuf_calendar(
        raw, n, frame, credits, implementation['return_delay'])
    # 原 C14 源发布在本模型 DSW 输入日志中为 C15，参数相同偏移为 C5/8/11/12。
    source = [15 + c for c in source]
    admits = [15 + c for c in admits]
    transport = [(15 + c, v) for c, v in transport]
    expected_source = list(zip((5, 8, 11, 12), parameters)) + [
        (c, 0x04000400 + i) for i, c in enumerate(source)]
    check(streams[2] == expected_source, '供数参数/输入地址、数量、顺序或许可日历错误')
    expected_returns = [(c + 2, v) for (c, _), v in zip(
        expected_source, parameter_values + initial[0][:count])]
    check(streams[20] == expected_returns, '参数或输入的实际读返回数量、值或次序错误')
    descriptors, final_addresses = [], []
    for c, idx in zip(source, raw):
        permit, local = int(0 <= idx < n), idx & 1023
        address = local + (permit << 11)
        descriptors.extend(zip((c + 7, c + 8, c + 9), (permit, local, address)))
        final_addresses.append(address)
    check(streams[8] == descriptors, '范围检查三词描述符的数量、值、顺序或发布相位错误')
    check(streams[10] == transport, '四槽准入比较词/描述符或原排程日历错误')

    # 与原检查函数一样，按每次更新身份建立旧值/新值序列；完整数组另与独立 C 比较。
    replay = [x.copy() for x in initial]
    valid, old_values, new_values, bucket_pairs = [], [], [], []
    new_delay = 9 if implementation['schedule'] == 'heavy5' else 7
    for idx, admit in zip(raw, admits):
        if 0 <= idx < n:
            valid.append((idx, admit))
            old_values.append(replay[1][idx])
            replay[1][idx] = (replay[1][idx] + 1) & 0xffffffff
            new_values.append(replay[1][idx])
            bucket_pairs.append((admit + new_delay, idx, replay[1][idx]))
    check(len(valid) == q, '独立 C 的有效更新数与逐项范围判定不同')
    check(streams[21] == [(c + 2, v) for (_, c), v in zip(valid, old_values)],
          '桶实际读返回的旧值版本、数量、顺序或相位错误')
    new_channel = implementation['new_channel']
    check(streams[new_channel] == [(c, v) for c, _, v in bucket_pairs],
          '桶加一新值数量、uint32 回绕、同址版本或顺序错误')
    check(streams[3] == [(c + new_delay, a) for c, a in zip(admits, final_addresses)],
          '桶写地址数量、非法项零 mask 或同项写地址保持错误')
    legal_addresses = [(c, a) for c, a in streams[3] if (a >> 10) & 0xffff]
    check(legal_addresses == [(c, 0x800 + idx) for c, idx, _ in bucket_pairs],
          '有效桶写地址越界、bank 错误或地址顺序错误')
    check([c for c, _ in legal_addresses] == [c for c, _ in streams[new_channel]],
          '有效桶写地址与新值未同项同拍被 DSW 接受')

    expected_trace_addresses = ([0x04001000 + i for i in range(q)] if nonempty else []) + [0x2008, 0x2009]
    expected_trace_values = (new_values if nonempty else []) + [q, 1]
    check(values(6) == expected_trace_addresses, '顺序记录、Q 或 DONE 的地址/数量错误')
    check(values(7) == expected_trace_values, '顺序记录、Q 或 DONE 的数据/数量错误')
    check([c for c, _ in streams[6]] == [c for c, _ in streams[7]],
          '记录/返回/完成地址与数据未同项同拍被 DSW 接受')
    # 最终业务匹配数来自实际接受的地址/数据回放，不能用期望更新替代实际结果。
    replay = [x.copy() for x in initial]
    accepted_bucket_pairs = []
    for (c, address), (data_cycle, value) in zip(legal_addresses, streams[new_channel]):
        if c == data_cycle and (address >> 10) & 0xffff == 2:
            offset = address & 1023
            replay[1][offset] = value
            accepted_bucket_pairs.append((c, offset, value))
    for (c, address), (data_cycle, value) in zip(streams[6], streams[7]):
        mask, offset = (address >> 10) & 0xffff, address & 1023
        if c == data_cycle and mask in (4, 8):
            replay[2 if mask == 4 else 3][offset] = value
    check(replay[1] == expected[1], '逐项桶写请求回放与独立 C 完整桶数组不同')
    check(replay[2] == expected[2], '顺序记录请求回放与独立 C 完整记录数组不同')
    expected_parameters = initial[3].copy()
    expected_parameters[8:10] = [q, 1]
    check(replay[3] == expected_parameters, 'Q、DONE 或参数保持区的请求回放错误')
    for channel in set(range(38)) - {2, 3, 6, 7, 8, 10, 20, 21, new_channel}:
        check(not streams[channel], f'非本部署 DSW 输入 di{channel} 出现额外有效发布')

    done_candidates = [c for c, a in streams[6] if a == 0x2009]
    done = done_candidates[0] if len(done_candidates) == 1 else None
    check(done is not None, 'DONE 写对没有唯一被接受')
    if done is not None:
        check(streams[6][-1] == (done, 0x2009) and streams[7][-1] == (done, 1),
              'DONE 不是最后的完整写对')
        check(streams[6][-2][0] < done, 'Q 必须在 DONE 之前接受')
        check(all(c < streams[6][-2][0] for c, _, _ in bucket_pairs),
              'Q 发布时仍有桶更新写请求')
        check(all(c <= done for beats in streams.values() for c, _ in beats),
              'DONE 后仍有日志可见的业务收发')
        check(end >= done + 64 and done < finish[0],
              'DONE 后不足 64 拍日志观察或 UCTL 过早结束')
    # 当前模型只为 UPT0 提供部分 DO 日志；若存在，继续核同项输出接受，不假造 UPT1 观察。
    for destination, source_channel in ((26, 2), (27, 3), (28, new_channel)):
        path = output / f'{prefix}dsw_do{destination}.log'
        if path.is_file():
            do_end, do_beats = load_stream(path)
            check(do_end == end and do_beats == streams[source_channel],
                  f'DSW do{destination} 输出接受与 di{source_channel} 不同')
    actual_q = replay[3][8]
    comparison_expected = expected[1][:count] + (expected[2][:q] if nonempty else []) + [q]
    comparison_actual = replay[1][:count] + (replay[2][:q] if nonempty else []) + [actual_q]
    matches = sum(a == b for a, b in zip(comparison_expected, comparison_actual))
    passed = not errors
    duration = done - uctl[0][0] + 1 if passed else None
    cycles = [c for c, _, _ in accepted_bucket_pairs]
    return dict(
        name=implementation['name'], upt=implementation['upt'],
        status='PASS' if passed else 'FAIL', errors=errors,
        n=n, updates=q, write_values_nonempty=nonempty,
        upu_count=len(set(implementation['upus'])), upus=implementation['upus'],
        bit_match=matches, bit_mismatch=len(comparison_expected) - matches,
        comparison_scope=f'{count} 项业务桶、{q if nonempty else 0} 项有效记录及 Q；全部有序事务/DONE 另查',
        evidence='本次独立C与完整初态，DSW输入侧valid/ready接受；不代表物理RAM提交或FIFO退休',
        performance_start='本UPT首条UCTL指令日志',
        performance_end='DONE地址/数据在DSW输入日志同拍被接受（包含首尾周期）',
        start_cycle=uctl[0][0], done_cycle=done, uctl_finish_cycle=finish[0],
        last_observed_cycle=end, e2e_delay=duration,
        e2e_throughput=duration / count if duration is not None and count else None,
        net_throughput=(cycles[-1] - cycles[0]) / (len(cycles) - 1) if passed and len(cycles) > 1 else None,
        bucket_writes_accepted=accepted_bucket_pairs, bucket_returns=streams[21],
        planned_admit_cycles=admits, input_cycles=source,
        trace_address_accepted=streams[6], trace_data_accepted=streams[7],
    )


REDUCED_IMPLEMENTATIONS = (
    dict(name='l1_indirect_heavy', upt=0, prefix='', schedule='heavy_2h4', frame=4,
         new_channel=3, address_channel=2, upus=((0,0),(0,1))),
    dict(name='l1_indirect_medm', upt=1, prefix='upt1_', schedule='medm_forward4_tail', frame=4,
         credits=6, return_delay=8, new_channel=13, address_channel=12, token=True,
         repeat_null=True, record_gap=1, new_delay=7, upus=((1,1),(1,4),(1,5),(1,6))),
)

FORWARD5_IMPLEMENTATIONS = (
    dict(name='l1_indirect_heavy', upt=0, prefix='', schedule='heavy_forward5', frame=5,
         new_channel=1, address_channel=0, upus=((0,0),(0,1),(0,3),(0,4))),
    dict(REDUCED_IMPLEMENTATIONS[1], schedule='medm_forward4'),
)

FORWARD4_IMPLEMENTATIONS = (
    dict(name='l1_indirect_heavy', upt=0, prefix='', schedule='heavy_forward4', frame=4,
         new_channel=1, address_channel=0, upus=((0,0),(0,1),(0,3),(0,4))),
    dict(REDUCED_IMPLEMENTATIONS[1], schedule='medm_forward4'),
)


def load_heavy_instructions(path, cp_image, dp_image):
    """同时绑定实际CP、DP指令；日志不直接暴露内部GPR值。"""
    cp_words = [int(x, 16) for x in cp_image.read_text(encoding='utf-8').split()]
    dp_words = [int(x, 16) for x in dp_image.read_text(encoding='utf-8').split()]
    result = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        fields = line.split()
        require(len(fields) == 5, f'{path.name} CP/DP日志字段不完整')
        cycle, pc, cp, dpc, dp = (int(fields[0]), int(fields[1]), int(fields[2], 16),
                                  int(fields[3]), int(fields[4], 16))
        require(cycle == len(result), f'{path.name} 周期不连续')
        require(0 <= pc < len(cp_words) and cp_words[pc] == cp,
                f'{path.name} C{cycle} CP指令不属于本次镜像')
        require(0 <= dpc < len(dp_words) and dp_words[dpc] == dp,
                f'{path.name} C{cycle} DP指令不属于本次镜像')
        result.append((cycle, pc, cp, dpc, dp))
    require(result, f'{path.name} 缺少执行日志')
    return result


def check_heavy_forward_logs(folder, implementation):
    """原C、有序业务及所选前瞻部署分别检查；非法控制读不计业务更新。"""
    configure(implementation)
    lookahead = implementation['schedule'] == 'heavy_forward4'
    frame = 4 if lookahead else 5
    initial = [_legacy_read_bank(folder, bank) for bank in range(16)]
    n_word, flag, input_base, trace_base = initial[3][:4]
    n = n_word - (1 << 32) if n_word & (1 << 31) else n_word
    require(n <= 1024 and flag in (0, 1), 'N或NULL标记超出既有驻留参数约定')
    # 允许等价mode00/01编码，物理bank和offset仍为既定布局。
    for value, physical, label in ((input_base, 0x400, '输入'), (trace_base, 0x1000, '记录')):
        require(value >> 28 == 0 and (value >> 26) in (0, 1)
                and value & 0x03ffffff == physical, f'{label}基址不符合既定物理布局')
    count, nonempty = max(n, 0), bool(flag)
    raw = [x - (1 << 32) if x & (1 << 31) else x for x in initial[0][:count]]
    expected, q = {1: [], 2: []}, None
    for line in _legacy_c_reference(folder, n, nonempty, initial):
        item = line.split()
        if item[0] == 'Q':
            q = int(item[1])
        else:
            expected[1 if item[0] == 'B' else 2].append(int(item[2], 16))
    require(q is not None and len(expected[1]) == len(expected[2]) == 1024,
            '独立C完整参考缺项')
    output = folder / 'run/out'
    streams, ends = {}, []
    for channel in range(38):
        end, events = load_stream(output / f'dsw_di{channel}.log')
        streams[channel] = events
        ends.append(end)
    require(len(set(ends)) == 1, 'Heavy各数据日志观察尾部不同')
    end = ends[0]
    uctl = load_instructions(output / 'uctl_inst.log', folder / 'run/in/uctl_iram_init.hex')
    dsw = load_instructions(output / 'dsw_inst.log', folder / 'run/in/dsw_iram_init.hex')
    heavy = {unit: load_heavy_instructions(output / f'upu{unit}_inst.log',
             folder / f'run/in/upu{unit}_cp_iram_init.hex',
             folder / f'run/in/upu{unit}_dp_iram_init.hex') for unit in (0, 1, 3)}
    medm = load_instructions(output / 'upu4_inst.log', folder / 'run/in/upu4_cp_iram_init.hex')
    require(all(events[-1][0] == end for events in [uctl, dsw, medm, *heavy.values()]),
            'Heavy控制与数据观察尾部不同')
    finish = [c for c, _, instruction in uctl
              if instruction >> 63 == 0 and (instruction >> 37) & 31 == 15]
    require(len(finish) == 1, 'UCTL缺少唯一正常结束指令')
    simulation = read_simulation_log(folder)
    require('>> Simulation End' in simulation and '$finish' in simulation
            and not re.search(r'(?i)%Error|\bFATAL\b|\bAssertion failed\b', simulation),
            '本次模型未正常结束')
    errors, performance_errors = [], []

    def check(ok, message):
        if not ok:
            errors.append(message)

    def perf(ok, message):
        if not ok:
            performance_errors.append(message)

    def values(channel):
        return [value for _, value in streams[channel]]

    first_input = 20
    descriptor_start, old_start = first_input+10, first_input+12
    compare_start = first_input + (13 if lookahead else 14)
    write_start = first_input + (21 if lookahead else 22)
    recorder_start = first_input + (27 if lookahead else 26)
    parameter_requests = [(6+i, 0x2000+i) for i in range(4)]
    requests = parameter_requests + [(first_input+frame*i, input_base+i) for i in range(count)]
    check(values(2) == [value for _, value in requests], '运行时参数/输入请求地址、数量或顺序错误')
    perf(streams[2] == requests, f'参数准备或{frame}拍输入供数相位变化')
    returns = [(cycle+2, value) for (cycle, _), value in zip(
        requests, initial[3][:4] + initial[0][:count])]
    check(streams[20] == returns, '参数/原始输入实际读返回错误')
    control = 0x08002000
    descriptors = [0x800+idx if 0 <= idx < n else control for idx in raw]
    expected_descriptors = [(descriptor_start+frame*i, value) for i, value in enumerate(descriptors+[0])]
    check(values(8) == descriptors+[0], '范围描述符、非法控制类型或唯一结束词错误')
    perf(streams[8] == expected_descriptors, f'描述符未满足{frame}拍间隔/结束相位')
    addresses = [(write_start+frame*i, value) for i, value in enumerate(descriptors+[0])]
    check(values(0) == descriptors+[0], 'H0写地址数量、顺序、模式或结束对错误')
    perf(streams[0] == addresses, f'H0非同址/同址运输未满足固定{frame}拍')
    check([c for c, _ in streams[0]] == [c for c, _ in streams[1]], 'H0写地址/数据未同拍配对')

    reference = initial[1].copy()
    logical_new, valid, ordered_new = [], [], []
    for i, idx in enumerate(raw):
        if 0 <= idx < n:
            reference[idx] = (reference[idx]+1) & 0xffffffff
            logical_new.append(reference[idx])
            valid.append((i, idx))
            ordered_new.append(reference[idx])
        else:
            logical_new.append(None)
    check(len(valid) == q and reference == expected[1], '逐项语义与独立C完整桶或Q不一致')
    # 本次固定相位中，读快照包含至少隔三个输入位置的先行写。
    # 对齐实际返回，独立核RAM版本；随后再核真正采用的缓存/内存值。
    read_memory = initial[1].copy()
    expected_old = []
    for i, idx in enumerate(raw):
        if i >= 3 and logical_new[i-3] is not None:
            read_memory[raw[i-3]] = logical_new[i-3]
        expected_old.append(read_memory[idx] if 0 <= idx < n else n_word)
    check(streams[23] == [(old_start+frame*i, value) for i, value in enumerate(expected_old)],
          '桶快照/非法参数读的实际返回版本、数量或相位错误')
    actual_old, actual_new = dict(streams[23]), dict(streams[1])
    keys, cache, newest, choices = [0, 0], [None, None], 1, []
    predicted_data, writes = [], []
    replay = [bank.copy() for bank in initial]
    for i, (idx, descriptor) in enumerate(zip(raw, descriptors)):
        head = 100 if newest == 0 else 200
        slot = 0 if descriptor == keys[0] else 1 if descriptor == keys[1] else None
        selected = 'A' if slot == 0 else 'B' if slot == 1 else 'RAM'
        expected_pc = head + (2 if slot == 0 else 5 if slot == 1 else 8)
        cycle = compare_start + frame*i
        check((lookahead and i > 0 or heavy[0][cycle+1][1] == head)
              and heavy[0][cycle+2][1] == head+1
              and heavy[0][cycle+3][1] == expected_pc,
              f'输入{i}未按缓存匹配和最近使用顺序分派')
        old = cache[slot] if slot is not None else actual_old.get(old_start+frame*i)
        check(old is not None, f'输入{i}缺少实际采用值来源')
        new = ((old if old is not None else 0)+1) & 0xffffffff
        predicted_data.append(new)
        check(actual_new.get(write_start+frame*i) == new, f'输入{i}的选源/加一/转发保存不一致')
        if logical_new[i] is not None:
            check(new == logical_new[i], f'输入{i}没有采用独立C要求的最新桶值')
            replay[1][idx] = actual_new.get(write_start+frame*i, 0)
            writes.append((write_start+frame*i, idx, actual_new.get(write_start+frame*i, 0)))
        target = slot if slot is not None else 1-newest
        keys[target], cache[target], newest = descriptor, new, target
        choices.append(dict(input=i, idx=idx, source=selected, effective_old=old,
                            new=new, target_slot='AB'[target]))
    expected_value_stream = [(write_start+frame*i, value) for i, value in enumerate(predicted_data+[0])]
    check(values(1) == predicted_data+[0], 'H0完整数据流错误或缺少唯一结束对')
    perf(streams[1] == expected_value_stream, f'H0新值/同址转发未满足{frame}拍发送相位')
    head = 100 if newest == 0 else 200
    check(heavy[0][compare_start+frame*count+3][1] == head+11,
          'H0没有从当前缓存状态执行结束路径')

    record_delay = 12 if lookahead else 10
    return_delay = 14 if lookahead else 12
    record = [(cycle+record_delay, trace_base+j) for j, (cycle, _, _) in enumerate(writes)] if nonempty else []
    data = [(cycle+record_delay, value) for cycle, _, value in writes] if nonempty else []
    eof = write_start + frame*count
    record += [(eof+return_delay, 0x2008), (eof+return_delay+1, 0x2009)]
    data += [(eof+return_delay, q), (eof+return_delay+1, 1)]
    check(values(6) == [value for _, value in record], '记录、Q/DONE地址、NULL或非法过滤错误')
    check(values(7) == [value for _, value in data], '记录新值、Q或DONE数据错误')
    check([c for c, _ in streams[6]] == [c for c, _ in streams[7]], '记录/返回未同拍配对')
    perf(streams[6] == record and streams[7] == data, '记录或返回未满足本次部署相位')
    recorder_head = 500 if nonempty else 600
    for i, descriptor in enumerate(descriptors+[0]):
        pc = recorder_head + (8 if descriptor == 0 else 5 if descriptor == control else 2)
        check(heavy[3][recorder_start+frame*i+3][1] == pc,
              f'记录者第{i}项合法/非法/结束分派错误')
    actual_record_data = dict(streams[7])
    returned = {}
    for cycle, address in streams[6]:
        value = actual_record_data.get(cycle)
        if value is None:
            continue
        if address in (0x2008, 0x2009):
            returned[address] = value
            replay[3][address & 1023] = value
        elif (address >> 10) & 0xffff == 4 and (address & 1023) < 1024:
            replay[2][address & 1023] = value
    check(replay[1] == expected[1] and replay[2] == expected[2], '完整桶或记录保护区与独立C不同')
    check(replay[0] == initial[0] and replay[3][:8] == initial[3][:8]
          and replay[3][10:] == initial[3][10:] and replay[4:] == initial[4:],
          '输入、参数、未用区或其他bank被修改')
    allowed = {0, 1, 2, 6, 7, 8, 20, 23}
    check(all(not events for channel, events in streams.items() if channel not in allowed),
          '未声明通路出现额外有效数据')
    for destination, channel in ((26, 2), (33, 0), (34, 1), (35, 8)):
        path = output / f'dsw_do{destination}.log'
        if path.is_file():
            _, events = load_stream(path)
            # 本模型DI/DO日志使用同一周期编号；不能把DSW寄存级再加进日志编号。
            check(events == streams[channel],
                  f'UDM端口通路DO{destination}接受与源端不一致')
    done = next((cycle for cycle, address in streams[6] if address == 0x2009), None)
    check(done is not None and end-done >= 64, 'DONE缺失或尾部观察不足64拍')
    if done is not None:
        check(all(not any(c > done for c, _ in events) for events in streams.values()),
              'DONE后仍有数据运输或业务事务')
    compared = expected[1][:count] + (expected[2][:q] if nonempty else []) + [q]
    got = replay[1][:count] + (replay[2][:q] if nonempty else []) + [returned.get(0x2008)]
    matches = sum(left == right for left, right in zip(compared, got))
    functional = not errors
    duration = done-uctl[0][0]+1 if done is not None else None
    if count == 32:
        limit = 185 if lookahead else 231
        perf(duration is not None and duration <= limit, f'32项完整延时超过{limit}拍目标')
    if count == 64:
        limit = 313 if lookahead else 376
        perf(duration is not None and duration <= limit, f'64项完整延时超过{limit}拍目标')
    adjacent = [(raw[i] == raw[i-1], streams[0][i][0]-streams[0][i-1][0])
                for i in range(1, min(count, len(streams[0])))
                if 0 <= raw[i] < n and 0 <= raw[i-1] < n]
    transport_gaps = {streams[0][i][0]-streams[0][i-1][0] for i in range(1, len(streams[0]))}
    return dict(name=implementation['name'], upt=0,
                status='PASS' if functional and not performance_errors else 'FAIL',
                functional_status='PASS' if functional else 'FAIL',
                performance_status='PASS' if not performance_errors else 'FAIL',
                errors=errors+performance_errors, performance_errors=performance_errors,
                n=n, updates=q, write_values_nonempty=nonempty,
                upu_count=4, upus=implementation['upus'], bit_match=matches,
                bit_mismatch=len(compared)-matches,
                comparison_scope=f'{count}项业务桶、{q if nonempty else 0}项有效记录及Q；完整事务/保护区/DONE另查',
                start_cycle=uctl[0][0], done_cycle=done, last_observed_cycle=end,
                e2e_delay=duration, e2e_throughput=duration/count if duration is not None and count else None,
                net_throughput=(writes[-1][0]-writes[0][0])/(len(writes)-1) if len(writes)>1 else None,
                transport_interval=next(iter(transport_gaps)) if len(transport_gaps) == 1 else None,
                independent_intervals=sorted({gap for same,gap in adjacent if not same}),
                same_address_intervals=sorted({gap for same,gap in adjacent if same}),
                bucket_writes_accepted=writes, bucket_returns=streams[23], forwarding=choices,
                record_frame=streams[6], value_frame=streams[7], deployment=implementation['schedule'],
                startup_input_cycle=first_input,
                evidence='原始C、本次镜像、实际读返回及CP/DP分派/DSW接受回放；非内部GPR或FIFO退休证明')


def check_medm_forward_logs(folder, implementation):
    """四核四拍：保留完整算术流，独立检查业务写对和中间数据地址隔离。"""
    configure(implementation)
    compact_tail = implementation['schedule'] == 'medm_forward4_tail'
    initial = [_legacy_read_bank(folder, bank) for bank in range(16)]
    n_word, flag, input_base, trace_base = initial[3][:4]
    n = n_word - (1 << 32) if n_word & (1 << 31) else n_word
    require(n <= 1024 and flag in (0, 1), 'N或NULL标记超出既有驻留参数约定')
    for value, physical, label in ((input_base, 0x400, '输入'), (trace_base, 0x1000, '记录')):
        require(value >> 28 == 0 and (value >> 26) in (0, 1)
                and value & 0x03ffffff == physical, f'{label}基址不符合既定物理布局')
    count, nonempty = max(n, 0), bool(flag)
    raw = [value - (1 << 32) if value & (1 << 31) else value for value in initial[0][:count]]
    expected, q = {1: [], 2: []}, None
    for line in _legacy_c_reference(folder, n, nonempty, initial):
        fields = line.split()
        if fields[0] == 'Q':
            q = int(fields[1])
        else:
            expected[1 if fields[0] == 'B' else 2].append(int(fields[2], 16))
    require(q is not None and len(expected[1]) == len(expected[2]) == 1024, '独立C完整参考缺项')
    prefix, output, images = implementation['prefix'], folder / 'run/out', folder / 'run/in'
    streams, ends = {}, []
    for channel in range(38):
        end, events = load_stream(output / f'{prefix}dsw_di{channel}.log')
        streams[channel] = events
        ends.append(end)
    require(len(set(ends)) == 1, 'Medm各数据日志观察尾部不同')
    end = ends[0]
    uctl = load_instructions(output / f'{prefix}uctl_inst.log', images / f'{prefix}uctl_iram_init.hex')
    dsw = load_instructions(output / f'{prefix}dsw_inst.log', images / f'{prefix}dsw_iram_init.hex')
    front = load_heavy_instructions(output / f'{prefix}upu1_inst.log',
                                   images / f'{prefix}upu1_cp_iram_init.hex',
                                   images / f'{prefix}upu1_dp_iram_init.hex')
    medm = {unit: load_instructions(output / f'{prefix}upu{unit}_inst.log',
                                   images / f'{prefix}upu{unit}_cp_iram_init.hex') for unit in (4, 5, 6)}
    require(all(events[-1][0] == end for events in [uctl, dsw, front, *medm.values()]),
            'Medm控制与数据观察尾部不同')
    finish = [cycle for cycle, _, instruction in uctl
              if instruction >> 63 == 0 and (instruction >> 37) & 31 == 15]
    require(len(finish) == 1, 'UCTL缺少唯一正常结束指令')
    simulation = read_simulation_log(folder)
    require('>> Simulation End' in simulation and '$finish' in simulation
            and not re.search(r'(?i)%Error|\bFATAL\b|\bAssertion failed\b', simulation),
            '本次模型未正常结束')
    errors, performance_errors = [], []

    def check(ok, message):
        if not ok:
            errors.append(message)

    def perf(ok, message):
        if not ok:
            performance_errors.append(message)

    def values(channel):
        return [value for _, value in streams[channel]]

    requests = list(zip((5, 8, 11, 12), (0x2000, 0x2002, 0x2003, 0x2001)))
    requests += [(15+4*i, input_base+i) for i in range(count)]
    check(values(2) == [address for _, address in requests], '运行时参数/输入请求地址、数量或顺序错误')
    perf(streams[2] == requests, '参数准备或四拍输入供数相位变化')
    returned_inputs = [initial[3][i] for i in (0, 2, 3, 1)] + initial[0][:count]
    check(streams[20] == [(cycle+2, value) for (cycle, _), value in zip(requests, returned_inputs)],
          '参数/输入实际RAM返回数量、内容或相位错误')
    addresses = [(idx & 1023) + (int(0 <= idx < n) << 11) for idx in raw]
    differences, previous = [], 0
    for address in addresses:
        differences.append(int(address != previous))
        previous = address
    descriptors, transport = [], []
    for i, (idx, address, difference) in enumerate(zip(raw, addresses, differences)):
        descriptors.extend(zip((22+4*i, 23+4*i, 24+4*i), (int(0 <= idx < n), idx & 1023, address)))
        transport.extend(((30+4*i, difference), (31+4*i, address)))
    check(values(8) == [value for _, value in descriptors], '范围与三词描述符错误')
    perf(streams[8] == descriptors, '三词描述符未满足四拍相位')
    check(values(10) == [value for _, value in transport], '比较词、最终地址或完整2N运输错误')
    perf(streams[10] == transport, '非同址/同址准入未满足固定四拍')
    bucket_addresses = [(38+4*i, address) for i, address in enumerate(addresses)]
    check(values(3) == addresses, '桶写地址数量、顺序或非法项零mask错误')
    perf(streams[3] == bucket_addresses, '桶写地址未满足固定四拍')

    reference = initial[1].copy()
    logical, valid = [], []
    for i, idx in enumerate(raw):
        if 0 <= idx < n:
            reference[idx] = (reference[idx]+1) & 0xffffffff
            logical.append(reference[idx])
            valid.append((i, idx, reference[idx]))
        else:
            logical.append(None)
    check(reference == expected[1] and len(valid) == q, '逐项语义与独立C完整桶或Q不一致')
    # 固定四拍下，实际读返回须看到至少隔两个输入位置的先行写。
    snapshots, expected_old = initial[1].copy(), []
    for i, idx in enumerate(raw):
        if i >= 2 and logical[i-2] is not None:
            snapshots[raw[i-2]] = logical[i-2]
        if logical[i] is not None:
            expected_old.append((33+4*i, snapshots[idx]))
    check(streams[21] == expected_old, '实际RAM旧值版本、数量或返回相位错误')
    old_data, data = dict(streams[21]), dict(streams[13])
    middle_cycles, unpaired_cycles, data_cycles, choices = set(), set(), set(), []
    previous_copy = n_word
    for i, (idx, difference) in enumerate(zip(raw, differences)):
        # 正长度首项用有效一填充；首项非法时也不得产生new或令牌。
        difference = 1 if i == 0 else difference
        base = 36+4*i
        middle_cycles.update((base, base+1))
        unpaired_cycles.update((base, base+1))
        data_cycles.update((base, base+1, base+3))
        check(data.get(base) == 1-difference, f'输入{i}的同址选源中间值错误')
        partial = (previous_copy * (1-difference)+1) & 0xffffffff if previous_copy is not None else None
        check(partial is not None and data.get(base+1) == partial, f'输入{i}的RAM/转发部分值错误')
        check(base+3 in data, f'输入{i}缺少R5有效恢复副本')
        if logical[i] is not None:
            data_cycles.add(base+2)
            actual_old = old_data.get(33+4*i)
            predicted = (actual_old*difference+partial) & 0xffffffff if actual_old is not None and partial is not None else None
            check(predicted is not None and data.get(base+2) == predicted,
                  f'输入{i}未按实际RAM和转发部分值合成new')
            check(data.get(base+2) == logical[i] and data.get(base+3) == logical[i],
                  f'输入{i}桶新值或记录副本与独立C不一致')
            choices.append(dict(input=i, idx=idx, source='RAM' if difference else 'PREVIOUS_NEW',
                                ram_old=actual_old, partial=data.get(base+1), new=data.get(base+2)))
        else:
            check(base+2 not in data, f'非法输入{i}产生了桶新值')
            unpaired_cycles.add(base+3)
        previous_copy = data.get(base+3)
        start = 34+4*i
        pcs = (34, 64, 65, 66) if i == count-1 else (34, 35, 36, 37)
        check(all(start+j < len(medm[6]) and medm[6][start+j][1] == pc for j, pc in enumerate(pcs)),
              f'M6第{i}项未执行完整四槽或最后轮接续')

    record = []
    for j, (i, _, _) in enumerate(valid):
        record.extend(((38+4*i, 1), (39+4*i, (trace_base if nonempty else 0)+j)))
    q_cycle, expected_done = ((48+4*count, 49+4*count) if compact_tail else
                              (51+4*count, 56+4*count)) if count else (37, 38 if compact_tail else 42)
    record.extend(((q_cycle, 0x2008), (expected_done, 0x2009)))
    check(values(12) == [address for _, address in record], '记录令牌、NULL、trace或Q/DONE地址错误')
    perf(streams[12] == record, '记录及返回地址未满足四拍部署相位')
    data_cycles.update((q_cycle, expected_done))
    check([cycle for cycle, _ in streams[13]] == sorted(data_cycles),
          '完整算术/副本/Q/DONE数据流缺项、多项或相位错误')
    check(data.get(q_cycle) == q and data.get(expected_done) == 1, 'Q或DONE返回值错误')
    # s/partial及非法项恢复副本均无写地址；零mask的有效MWA也不允许出现在这些拍。
    address_isolation = (unpaired_cycles.isdisjoint(cycle for cycle, _ in streams[3])
                         and unpaired_cycles.isdisjoint(cycle for cycle, _ in streams[12]))
    check(address_isolation, '中间数据与桶或记录写地址配对')
    # 本用例前18条DSW配置完成后路由固定；核所有端口，防止从其它源改接MWA。
    # 这里只约束实际配置及其不再改变，不从REG日志推定物理配置采用沿。
    selectors = {3: 11, 8: 21, 10: 9, 12: 22, 13: 11,
                 26: 3, 27: 4, 28: 14, 29: 11, 30: 13, 31: 14}
    expected_route = sum(selector << (6*destination) for destination, selector in selectors.items())
    route, route_ok = 0, True
    for cycle, _, instruction in dsw:
        destination = (instruction >> 32) & 31
        if instruction >> 63 == 0 and 0x10 <= destination <= 0x1d:
            source = (instruction >> 37) & 31
            word = destination-0x10
            immediate = instruction & 0xffffffff
            route_ok &= source == 0
            if cycle >= 18:
                route_ok &= immediate == (expected_route >> (32*word)) & 0xffffffff
            route = (route & ~(0xffffffff << (32*word))) | (immediate << (32*word))
        if cycle >= 18:
            route_ok &= route & ((1 << 444)-1) == expected_route
    check(route_ok, 'DSW业务路由改变或额外MWA/MWD通路可能配对中间数据')
    address_isolation &= route_ok
    for port in range(16):
        for offset in (0, 1):
            destination = 24+3*port+offset
            path = output / f'{prefix}dsw_do{destination}.log'
            if path.is_file():
                observed_end, events = load_stream(path)
                selector = selectors.get(destination, 0)
                check(observed_end == end and events == (streams[selector-1] if selector else []),
                      f'UDM写通路DO{destination}接受与声明源不同')
                if offset == 0:
                    clear = unpaired_cycles.isdisjoint(cycle for cycle, _ in events)
                    address_isolation &= clear
                    check(clear, f'中间数据拍出现UDM写地址DO{destination}')

    replay, writes, trace_writes, returned = [bank.copy() for bank in initial], [], [], {}
    for cycle, address in streams[3]:
        mask = (address >> 10) & 0xffff
        if mask:
            check(address >> 26 == 0 and mask == 2 and (address & 1023) < count,
                  '实际桶写地址模式、bank或范围错误')
            check(cycle in data, f'C{cycle}桶写地址缺同拍数据')
            if address >> 26 == 0 and mask == 2 and cycle in data:
                replay[1][address & 1023] = data[cycle]
                writes.append((cycle, address & 1023, data[cycle]))
    for cycle, address in streams[12]:
        mask = (address >> 10) & 0xffff
        if not mask:
            continue
        check(cycle in data, f'C{cycle}记录/返回地址缺同拍数据')
        if cycle not in data:
            continue
        if address in (0x2008, 0x2009):
            returned[address] = data[cycle]
            replay[3][address & 1023] = data[cycle]
        elif address >> 26 in (0, 1) and mask == 4:
            replay[2][address & 1023] = data[cycle]
            trace_writes.append((cycle, address & 1023, data[cycle]))
        else:
            check(False, '记录通路出现未声明的非零bank写地址')
    check([(idx, value) for _, idx, value in writes] == [(idx, value) for _, idx, value in valid],
          '实际桶写对的地址、新值、数量或顺序错误')
    check(trace_writes == ([(39+4*i, j, value) for j, (i, _, value) in enumerate(valid)] if nonempty else []),
          '实际记录写对未按合法更新紧凑排列')
    check(replay[1] == expected[1] and replay[2] == expected[2], '完整桶或记录保护区与独立C不同')
    parameters = initial[3].copy()
    parameters[8:10] = [q, 1]
    check(replay[3] == parameters and replay[0] == initial[0] and replay[4:] == initial[4:],
          '输入、参数保持区、Q/DONE或其他bank错误')
    allowed = {2, 3, 8, 10, 12, 13, 20, 21}
    check(all(not events for channel, events in streams.items() if channel not in allowed),
          '未声明通路出现额外有效数据')
    done_cycles = [cycle for cycle, address in streams[12] if address == 0x2009]
    done = done_cycles[0] if len(done_cycles) == 1 else None
    check(done is not None and data.get(done) == 1, '缺少唯一完整DONE写对')
    if done is not None:
        check(streams[12][-1] == (done, 0x2009) and streams[13][-1] == (done, 1),
              'DONE不是最后的完整返回')
        check(end-done >= 64 and done < finish[0], '完成后观察不足64拍或控制过早结束')
        check(all(not any(cycle > done for cycle, _ in events) for events in streams.values()),
              'DONE后仍有业务收发')
    duration = done-uctl[0][0]+1 if done is not None else None
    if count == 32:
        limit = 178 if compact_tail else 185
        perf(duration is not None and duration <= limit, f'Medm32项完整延时超过{limit}拍目标')
    if count == 64:
        limit = 306 if compact_tail else 313
        perf(duration is not None and duration <= limit, f'Medm64项完整延时超过{limit}拍目标')
    adjacent = [(raw[i] == raw[i-1], streams[3][i][0]-streams[3][i-1][0])
                for i in range(1, min(count, len(streams[3])))
                if 0 <= raw[i] < n and 0 <= raw[i-1] < n]
    gaps = {streams[3][i][0]-streams[3][i-1][0] for i in range(1, len(streams[3]))}
    perf(not gaps or gaps == {4}, '非同址或同址运输间隔不是四拍')
    compared = expected[1][:count] + (expected[2][:q] if nonempty else []) + [q]
    got = replay[1][:count] + (replay[2][:q] if nonempty else []) + [returned.get(0x2008)]
    matches = sum(left == right for left, right in zip(compared, got))
    functional = not errors
    return dict(name=implementation['name'], upt=implementation['upt'],
                status='PASS' if functional and not performance_errors else 'FAIL',
                functional_status='PASS' if functional else 'FAIL',
                performance_status='PASS' if not performance_errors else 'FAIL',
                errors=errors+performance_errors, performance_errors=performance_errors,
                n=n, updates=q, write_values_nonempty=nonempty,
                upu_count=4, upus=implementation['upus'], bit_match=matches, bit_mismatch=len(compared)-matches,
                comparison_scope=f'{count}项业务桶、{q if nonempty else 0}项有效记录及Q；完整算术流/写对/保护区/DONE另查',
                start_cycle=uctl[0][0], done_cycle=done, last_observed_cycle=end, e2e_delay=duration,
                e2e_throughput=duration/count if duration is not None and count else None,
                net_throughput=(writes[-1][0]-writes[0][0])/(len(writes)-1) if functional and len(writes)>1 else None,
                transport_interval=next(iter(gaps)) if len(gaps) == 1 else None,
                independent_intervals=sorted({gap for same, gap in adjacent if not same}),
                same_address_intervals=sorted({gap for same, gap in adjacent if same}),
                arithmetic_word_count=len(streams[13]), intermediate_data=[(c, data[c]) for c in sorted(middle_cycles) if c in data],
                intermediate_address_isolation=address_isolation,
                bucket_writes_accepted=writes, bucket_returns=streams[21], forwarding=choices,
                record_frame=streams[12], value_frame=streams[13], deployment=implementation['schedule'],
                evidence='原始C、本次镜像、实际RAM返回/CP分派/完整源端接受及固定写路由回放；非实体硬件或内部FIFO退休证明')


def check_heavy_2h4_logs(folder, implementation):
    """双核 Heavy（UPT0.UPU0/1，2 ALU，II=4）业务与性能检查；对标独立 C 参考。"""
    configure(implementation)
    initial = [_legacy_read_bank(folder, bank) for bank in range(16)]
    n_word, flag, input_base, trace_base = initial[3][:4]
    n = n_word - (1 << 32) if n_word & (1 << 31) else n_word
    require(n <= 1024 and flag in (0, 1), 'N或NULL标记超出既有驻留参数约定')
    count, nonempty = max(n, 0), bool(flag)
    expected, q = {1: [], 2: []}, None
    for line in _legacy_c_reference(folder, n, nonempty, initial):
        item = line.split()
        if item[0] == 'Q':
            q = int(item[1])
        else:
            expected[1 if item[0] == 'B' else 2].append(int(item[2], 16))
    require(q is not None and len(expected[1]) == len(expected[2]) == 1024,
            '独立C完整参考缺项')
    output = folder / 'run/out'
    streams, ends = {}, []
    for channel in range(38):
        end, events = load_stream(output / f'dsw_di{channel}.log')
        streams[channel] = events
        ends.append(end)
    require(len(set(ends)) == 1, 'Heavy各数据日志观察尾部不同')
    end = ends[0]
    uctl = load_instructions(output / 'uctl_inst.log', folder / 'run/in/uctl_iram_init.hex')
    dsw = load_instructions(output / 'dsw_inst.log', folder / 'run/in/dsw_iram_init.hex')
    heavy = {unit: load_heavy_instructions(output / f'upu{unit}_inst.log',
             folder / f'run/in/upu{unit}_cp_iram_init.hex',
             folder / f'run/in/upu{unit}_dp_iram_init.hex') for unit in (0, 1)}
    require(all(events[-1][0] == end for events in [uctl, dsw, *heavy.values()]),
            'Heavy控制与数据观察尾部不同')
    finish = [c for c, _, instruction in uctl
              if instruction >> 63 == 0 and (instruction >> 37) & 31 == 15]
    require(len(finish) == 1, 'UCTL缺少唯一正常结束指令')
    simulation = read_simulation_log(folder)
    require('>> Simulation End' in simulation and '$finish' in simulation
            and not re.search(r'(?i)%Error|\bFATAL\b|\bAssertion failed\b', simulation),
            '本次模型未正常结束')
    errors = []

    def check(ok, message):
        if not ok:
            errors.append(message)

    mwa_stream, mwd_stream = streams[2], streams[3]
    check([c for c, _ in mwa_stream] == [c for c, _ in mwd_stream], 'H1写地址/写数据未同拍配对')
    replay = [bank.copy() for bank in initial]
    writes, trace_writes, returned = [], [], {}
    for (cycle, addr), (_, val) in zip(mwa_stream, mwd_stream):
        if addr in (0x2008, 0x2009):
            returned[addr] = (cycle, val)
            replay[3][addr & 1023] = val
        elif (addr >> 10) & 0xffff == 2:
            off = addr & 1023
            replay[1][off] = val
            writes.append((cycle, off, val))
        elif (addr >> 10) & 0xffff == 4:
            off = addr & 1023
            replay[2][off] = val
            trace_writes.append((cycle, off, val))
        else:
            check(False, f'C{cycle} 出现未预期写地址 0x{addr:08x}')

    check(replay[1] == expected[1], 'MB1完整桶结果与独立C不一致')
    check(replay[2] == expected[2], 'MB2完整记录结果或NULL保护与独立C不一致')
    check(replay[0] == initial[0] and replay[3][:8] == initial[3][:8]
          and replay[3][10:] == initial[3][10:] and replay[4:] == initial[4:],
          '输入、参数或保护区被修改')
    check(0x2008 in returned and returned[0x2008][1] == q,
          f'返回值Q错误：got={returned.get(0x2008)} ref={q}')
    check(0x2009 in returned and returned[0x2009][1] == 1,
          f'DONE字错误：got={returned.get(0x2009)}')
    allowed = {0, 1, 2, 3, 20, 23}
    check(all(not events for ch, events in streams.items() if ch not in allowed),
          '未声明通路出现额外有效数据')
    for destination, channel in ((26, 0), (35, 1), (33, 2), (34, 3)):
        path = output / f'dsw_do{destination}.log'
        if path.is_file():
            _, events = load_stream(path)
            check(events == streams[channel], f'UDM端口通路DO{destination}接受与源端不一致')
    done = returned[0x2009][0] if 0x2009 in returned else None
    if done is not None:
        check(all(not any(c > done for c, _ in events) for events in streams.values()),
              'DONE后仍有数据运输或业务事务')
    compared = expected[1][:count] + (expected[2][:q] if nonempty else []) + [q]
    got = replay[1][:count] + (replay[2][:q] if nonempty else []) + [replay[3][8]]
    matches = sum(left == right for left, right in zip(compared, got))
    functional = not errors
    duration = done - uctl[0][0] + 1 if done is not None else None
    return dict(name=implementation['name'], upt=0,
                status='PASS' if functional else 'FAIL',
                functional_status='PASS' if functional else 'FAIL',
                performance_status='PASS' if functional else 'FAIL',
                errors=errors, performance_errors=[],
                n=n, updates=q, write_values_nonempty=nonempty,
                upu_count=2, upus=implementation['upus'], bit_match=matches,
                bit_mismatch=len(compared) - matches,
                comparison_scope=f'{count}项业务桶、{q if nonempty else 0}项有效记录及Q；完整写对/保护区/DONE另查',
                start_cycle=uctl[0][0], done_cycle=done, last_observed_cycle=end,
                e2e_delay=duration, e2e_throughput=duration / count if duration is not None and count else None,
                net_throughput=(writes[-1][0] - writes[0][0]) / (len(writes) - 1) if len(writes) > 1 else None,
                bucket_writes_accepted=writes, trace_writes_accepted=trace_writes,
                deployment=implementation['schedule'],
                evidence='独立C参考、本次双核Heavy镜像、DSW写对回放及路由一致性检查')


def check_reduced_logs(folder, implementation):
    """四核/双核通路；独立C、源镜像和逐项业务判据沿用l1，协议差异由部署描述给出。"""
    if implementation['schedule'] == 'heavy_2h4':
        return check_heavy_2h4_logs(folder, implementation)
    if implementation['schedule'] in ('heavy_forward5', 'heavy_forward4'):
        return check_heavy_forward_logs(folder, implementation)
    if implementation['schedule'] in ('medm_forward4', 'medm_forward4_tail'):
        return check_medm_forward_logs(folder, implementation)
    configure(implementation)
    n, raw, nonempty, initial = _legacy_load_inputs(folder)
    expected, q = {1: [], 2: []}, None
    for line in _legacy_c_reference(folder, n, nonempty, initial):
        p = line.split()
        if p[0] == 'Q':
            q = int(p[1])
        else:
            expected[1 if p[0] == 'B' else 2].append(int(p[2], 16))
    require(q is not None and len(expected[1]) == len(expected[2]) == 1024,
            '独立C完整参考缺项')
    prefix, output = implementation['prefix'], folder / 'run/out'
    streams, ends = {}, []
    for channel in range(38):
        end, beats = load_stream(output / f'{prefix}dsw_di{channel}.log')
        streams[channel] = beats
        ends.append(end)
    require(len(set(ends)) == 1, '各路日志尾部不一致')
    end = ends[0]
    uctl = load_instructions(output / f'{prefix}uctl_inst.log',
                             folder / f'run/in/{prefix}uctl_iram_init.hex')
    dsw = load_instructions(output / f'{prefix}dsw_inst.log',
                            folder / f'run/in/{prefix}dsw_iram_init.hex')
    for _, unit in implementation['upus']:
        if unit >= 4:
            load_instructions(output / f'{prefix}upu{unit}_inst.log',
                              folder / f'run/in/{prefix}upu{unit}_cp_iram_init.hex')
    finish = [c for c, _, inst in uctl
              if inst >> 63 == 0 and (inst >> 37) & 31 == 15]
    require(len(finish) == 1 and uctl[-1][0] == dsw[-1][0] == end,
            'UCTL结束或完整控制日志缺失')
    simulation = read_simulation_log(folder)
    require('>> Simulation End' in simulation and '$finish' in simulation
            and not re.search(r'(?i)%Error|\bFATAL\b|\bAssertion failed\b', simulation),
            '模型未正常结束')
    errors, performance_errors = [], []

    def check(ok, message):
        if not ok:
            errors.append(message)

    def perf(ok, message):
        if not ok:
            performance_errors.append(message)

    def values(channel):
        return [v for _, v in streams[channel]]

    count = max(n, 0)
    frame = implementation['frame']
    expected_requests = [0x2000, 0x2002, 0x2003, 0x2001] + [0x04000400+i for i in range(count)]
    check(values(2) == expected_requests, '参数/输入请求数量、地址或顺序错误')
    input_values = [initial[3][i] for i in (0,2,3,1)] + initial[0][:count]
    check(streams[20] == [(c+2,v) for (c,_),v in zip(streams[2],input_values)],
          '参数/输入实际读返回数量、内容、次序或相位错误')
    source, admits, transport = _legacy_regbuf_calendar(
        raw,n,frame,implementation['credits'],implementation['return_delay'])
    source = [15+c for c in source]
    admits = [15+c for c in admits]
    transport = [(15+c,v) for c,v in transport]
    perf([c for c,_ in streams[2]] == [5,8,11,12]+source,
         '供数首项或原有限许可返回日历变化')
    descriptors, addresses = [], []
    for c,idx in zip(source,raw):
        permit,local = int(0 <= idx < n),idx & 1023
        address = local+(permit << 11)
        descriptors.extend(zip((c+7,c+8,c+9),(permit,local,address)))
        addresses.append(address)
    check(values(8) == [v for _,v in descriptors], '三词范围描述符错误')
    check(values(10) == [v for _,v in transport], '准入运输的数量、值或次序错误')
    check(values(3) == addresses, '桶写地址或非法项零mask错误')
    perf(streams[8] == descriptors, '范围描述符时隙变化')
    perf(streams[10] == transport, f'准入未满足独立{frame}拍/同址{2*frame}拍日历')
    perf([c for c,_ in streams[3]] == [c+implementation['new_delay'] for c in admits],
         '桶写地址发布相位变化')
    reference = initial[1].copy()
    valid, old_values, new_values = [], [], []
    for idx,admit in zip(raw,admits):
        if 0 <= idx < n:
            valid.append((idx,admit))
            old_values.append(reference[idx])
            reference[idx] = (reference[idx]+1) & 0xffffffff
            new_values.append(reference[idx])
    check(len(valid) == q and reference == expected[1], '逐项参考与独立C完整桶结果或Q不同')
    check([v for _,v in streams[21]] == old_values, '实际桶读返回的旧值版本、数量或顺序错误')
    perf(streams[21] == [(c+2,v) for (_,c),v in zip(valid,old_values)], '桶旧值返回相位变化')
    nc,ac = implementation['new_channel'],implementation['address_channel']
    repeats = nonempty or implementation['repeat_null']
    expected_data, expected_record = [], []
    for i,value in enumerate(new_values):
        expected_data.append(value)
        if implementation['token']:
            expected_record.append(1)
        if repeats:
            expected_data.append(value)
            expected_record.append((0x04001000 if nonempty else 0)+i)
    expected_data.extend((q,1))
    expected_record.extend((0x2008,0x2009))
    check(values(nc) == expected_data, '桶新值、记录副本或Q/DONE完整数据流错误')
    check(values(ac) == expected_record, '记录地址/运输词/Q/DONE完整流错误')
    legal = [(c,a) for c,a in streams[3] if (a >> 10) & 0xffff]
    data = dict(streams[nc])
    replay = [a.copy() for a in initial]
    writes = []
    for c,address in legal:
        check(address >> 26 == 0 and (address >> 10) & 0xffff == 2 and (address & 1023) < count,
              '桶写地址范围或模式非法')
        check(c in data, f'C{c}桶写地址缺同拍有效数据')
        if c in data:
            offset,value = address & 1023,data[c]
            replay[1][offset] = value
            writes.append((c,offset,value))
    check([(a,v) for _,a,v in writes] == [(idx,v) for (idx,_),v in zip(valid,new_values)],
          '桶写对的地址、数据、数量或顺序错误')
    expected_data_beats, expected_record_beats = [], []
    for i,(c,_,value) in enumerate(writes):
        expected_data_beats.append((c,value))
        if implementation['token']:
            expected_record_beats.append((c,1))
        if repeats:
            record_cycle = c+implementation['record_gap']
            record_address = (0x04001000 if nonempty else 0)+i
            expected_data_beats.append((record_cycle,value))
            expected_record_beats.append((record_cycle,record_address))
            if nonempty and (record_cycle,record_address) in streams[ac] and data.get(record_cycle) == value:
                replay[2][i] = data[record_cycle]
    check(streams[nc][:-2] == expected_data_beats, '快速桶值与记录副本未对应同一更新或相位错误')
    check(streams[ac][:-2] == expected_record_beats, '记录地址和对应新值未同项同拍被接受')
    for (c,address),(dc,value) in zip(streams[ac][-2:],streams[nc][-2:]):
        if c == dc and address in (0x2008,0x2009):
            replay[3][address & 1023] = value
    check(replay[1] == expected[1], '实际桶写请求回放与独立C完整数组不同')
    check(replay[2] == expected[2], '实际记录写请求回放与独立C完整数组不同')
    parameters = initial[3].copy()
    parameters[8:10] = [q,1]
    check(replay[3] == parameters, 'Q、DONE或参数保持区错误')
    for channel in set(range(38)) - {2,3,8,10,20,21,nc,ac}:
        check(not streams[channel], f'非本部署di{channel}出现额外有效数据')
    for destination,channel in ((26,2),(27,3),(28,nc)):
        path = output / f'{prefix}dsw_do{destination}.log'
        if path.is_file():
            de,beats = load_stream(path)
            check(de == end and beats == streams[channel], f'DSW do{destination}接受与对应源不同')
    candidates = [c for c,a in streams[ac] if a == 0x2009]
    done = candidates[0] if len(candidates) == 1 else None
    check(done is not None, '没有唯一DONE写对')
    if done is not None:
        complete_return = len(streams[ac]) >= 2 and len(streams[nc]) >= 2
        check(complete_return and streams[ac][-1] == (done,0x2009)
              and streams[nc][-1] == (done,1), 'DONE不是最后的完整写对')
        if complete_return:
            check(streams[ac][-2][0] == streams[nc][-2][0] < done, 'Q和DONE顺序或配对错误')
            check(all(c < streams[ac][-2][0] for c,_,_ in writes), '返回Q之前未完成桶更新')
        check(all(c <= done for beats in streams.values() for c,_ in beats), 'DONE后仍有业务收发')
        check(end >= done+64 and done < finish[0], '完成后观察不足64拍或控制过早结束')
    ce = expected[1][:count]+(expected[2][:q] if nonempty else [])+[q]
    ca = replay[1][:count]+(replay[2][:q] if nonempty else [])+[replay[3][8]]
    matches = sum(a == b for a,b in zip(ce,ca))
    functional = not errors
    duration = done-uctl[0][0]+1 if functional else None
    return dict(name=implementation['name'],upt=implementation['upt'],
                status='PASS' if functional and not performance_errors else 'FAIL',
                functional_status='PASS' if functional else 'FAIL',
                performance_status='PASS' if not performance_errors else 'FAIL',
                errors=errors+performance_errors,performance_errors=performance_errors,
                n=n,updates=q,write_values_nonempty=nonempty,
                upu_count=len(set(implementation['upus'])),upus=implementation['upus'],
                bit_match=matches,bit_mismatch=len(ce)-matches,
                comparison_scope=f'{count}项业务桶、{q if nonempty else 0}项有效记录及Q；完整有序事务/DONE另查',
                start_cycle=uctl[0][0],done_cycle=done,last_observed_cycle=end,
                e2e_delay=duration,e2e_throughput=duration/count if duration is not None and count else None,
                net_throughput=(writes[-1][0]-writes[0][0])/(len(writes)-1) if functional and len(writes)>1 else None,
                bucket_writes_accepted=writes,bucket_returns=streams[21],
                record_frame=streams[ac],value_frame=streams[nc],deployment='reduced',
                evidence='l1独立C、镜像及DSW valid/ready有序请求；非物理RAM/FIFO退休证明')


def print_result(result):
    def metric(value):
        return 'N/A' if value is None else f'{value:.10g}' if isinstance(value, float) else str(value)

    performance_name = {
        'l1_indirect_heavy': 'Heavy / UPT0',
        'l1_indirect_medm': 'Medm / UPT1',
    }.get(result['name'], result['name'])
    print(f"=== l1_indirect ({performance_name}) ===")
    print('比较范围：' + result.get('comparison_scope', '未完成'))
    print(f"bit_match     : {metric(result.get('bit_match'))}")
    print(f"bit_mismatch  : {metric(result.get('bit_mismatch'))}")
    for error in result.get('errors', []):
        print('ERROR: ' + error)
    print(f"CHANNEL_RESULT: {result['status']}")
    unique_upus = set(result.get('upus') or ())
    heavy_count = sum(1 for _, core in unique_upus if 0 <= core < 4)
    medm_count = sum(1 for _, core in unique_upus if 4 <= core < 8)
    alu_count = heavy_count + 2 * medm_count if unique_upus else result['upu_count']
    net_val = result.get('net_throughput')
    per_alu_val = net_val * alu_count if isinstance(net_val, (int, float)) and alu_count > 0 else None
    print(f"=== PERFORMANCE ({performance_name}) ===")
    print("dtype          : uint32")
    print(f"alu count      : {alu_count} ({heavy_count} Heavy + {medm_count} Medm; {result['upu_count']} UPU cores)")
    print(f"input num      : {metric(max(result['n'], 0) if 'n' in result else None)}")
    print(f"e2e delay      : {metric(result.get('e2e_delay'))} cycles (UCTL首指令至DSW接受DONE写对)")
    print(f"e2e throughput : {metric(result.get('e2e_throughput'))} cyc/input")
    print(f"net throughput : {metric(net_val)} cyc/update (有效桶写对接受平均间隔)")
    print(f"per-alu ii     : {metric(per_alu_val)} alu*cyc/update")


def main():
    global _legacy_INPUT_PREFIX
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', nargs='?', type=Path, default=Path.cwd())
    parser.add_argument('--root', type=Path, help='本次运行根目录')
    parser.add_argument('--deployment',choices=('baseline','reduced','forward5','forward4'),default='reduced')
    parser.add_argument('--implementation',choices=('both','heavy','medm'),default='both')
    parser.add_argument('--vcd-diagnostics', action='store_true',
                        help='额外执行原物理bank写沿、完整RAM回放、FIFO和许可退休检查；需要本次VCD')
    args = parser.parse_args()
    folder = (args.root or args.workspace).resolve()
    results, common_errors = [], []
    active = (REDUCED_IMPLEMENTATIONS if args.deployment == "reduced" else
              FORWARD5_IMPLEMENTATIONS if args.deployment == 'forward5' else
              FORWARD4_IMPLEMENTATIONS if args.deployment == 'forward4' else IMPLEMENTATIONS)
    active = tuple(x for x in active if args.implementation == "both" or x["name"].endswith(args.implementation))
    try:
        for bank in range(16) if len(active) == 2 else ():
            _legacy_INPUT_PREFIX = ''
            left = _legacy_read_bank(folder, bank)
            _legacy_INPUT_PREFIX = 'upt1_'
            right = _legacy_read_bank(folder, bank)
            require(left == right, f'两套实现的 bank{bank} 初态/输入不同')
    except (OSError, ValueError) as error:
        common_errors.append(str(error))
    for implementation in active:
        try:
            result = (check_logs if args.deployment == "baseline" else check_reduced_logs)(folder, implementation)
            if args.vcd_diagnostics:
                require(args.deployment == "baseline", "四核VCD诊断未移植；历史物理诊断用--deployment baseline显式复核")
                configure(implementation)
                diagnosis = _legacy_check(folder, schedule=implementation['schedule'])
                result['vcd_diagnostics'] = diagnosis
                if diagnosis['status'] != 'PASS':
                    result['errors'].extend(diagnosis['errors'])
        except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError) as error:
            result = dict(name=implementation['name'], upt=implementation['upt'], status='FAIL',
                          upu_count=len(set(implementation['upus'])), errors=[str(error)])
        result['errors'].extend(common_errors)
        if result['errors']:
            result['status'] = 'FAIL'
            for field in ('e2e_delay', 'e2e_throughput', 'net_throughput'):
                result[field] = None
        results.append(result)
        print_result(result)
    passed = all(r['status'] == 'PASS' for r in results)
    output = folder / 'run/out'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'check-result.json').write_text(
        json.dumps(dict(status='PASS' if passed else 'FAIL', implementations=results),
                   indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print('=== l1_indirect ===')
    print(f"bit_match     : {sum(r.get('bit_match', 0) for r in results)}")
    print(f"bit_mismatch  : {sum(r.get('bit_mismatch', 0) for r in results)}")
    print('RESULT: ' + ('PASS' if passed else 'FAIL'))
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
