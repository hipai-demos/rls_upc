#!/usr/bin/env python3
# Revision: 2026/11/05，独立C参考定义L1_REFERENCE_ONLY，隔离CPU自测入口。Codex。
"""同次核对 Heavy/UPT0 与 Medm/UPT1 的 branch2 日志业务结果。

Revision: r0p10，Codex，2026/11/30。性能段输出本实现的 uint32 主精度。
Revision: r0p5，Codex，2026/10/26。复用独立C包装与比较函数；按接受的
当前槽写请求回放最终数组，分别报告完整实现的性能和UPU数量。
Revision: r0p9，Codex，2026/10/27。Heavy五核直接写回，核对双bank反馈、原值恒等路径、Q及关闭窗口。
Revision: r0p8，Codex，2026/10/27。两种II=1数据流核心，分别核对反馈落点、全部源流、配对与独立C。
Revision: r0p7，Codex，2026/10/27。五核原值延迟合入UPU0，核对完整原值截止、写侧对齐及II。
Revision: r0p6，Codex，2026/10/27。Heavy六核一拍流水，检查全部k/count/b/原值、
连续读址、无填充双槽帧、唯一Q及参与核指令镜像；原Medm三拍判据保留。
核心按count与组地址反馈落点区分；Medm侧含Heavy前处理辅助，未称为纯Medm。
原四拍/三拍物理VCD诊断文件继续按历史身份保留，两种新布局均不误用旧诊断。
公共归档修订：Codex，2026/10/26。保留run_sim.log供逐例复核模型结束记录。
公共归档修订：Codex，2026/10/28。常规无VCD检查只保存本次模型日志，不收录旧波形。
"""

# l1_heavy_branch2_check.py 的历史修订（原布局）：
# Revision: r0p0，原C期望与只读实际记录，允许原日志重判。Codex，2026/10/14。
# Revision: r0p1，四Medm完整运输/接受/相位、16端口和三拍完整性能。Codex，2026/10/15。
# Revision: r0p2，显式选择默认零输出初态，保持guard检查默认行为。Codex，2026/10/15。
# Revision: r0p3，公共无参数入口、原C即时参考及VCD真实事务回放；完整RAM为显式诊断。Codex，2026/10/15。
# Revision: r0p4，匹配数只计原C有效输出和返回值，完整存储、事务及退休判据保持。Codex，2026/10/22。
# l1_medm_branch2_check.py 的历史修订（原布局）：
# Revision: r0p0，原C期望与只读实际记录，允许原日志重判。Codex，2026/10/14。
# Revision: r0p1，四Medm完整运输/接受/相位、16端口和三拍完整性能。Codex，2026/10/15。
# Revision: r0p2，显式选择默认零输出初态，保持guard检查默认行为。Codex，2026/10/15。
# Revision: r0p3，公共无参数入口、原C即时参考及VCD真实事务回放；完整RAM为显式诊断。Codex，2026/10/15。
# Revision: r0p4，匹配数只计原C有效输出和返回值，完整存储、事务及退休判据保持。Codex，2026/10/22。

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import tempfile

def run_reference(folder, source, driver, input_text, output_name='upt1_c_reference.log'):
    """临时包装只负责入出参，业务计算直接调用同目录原C。"""
    driver=driver.replace('SOURCE_INCLUDE',source.as_posix())
    with tempfile.TemporaryDirectory(prefix='codex_case_reference_',dir='/tmp') as temporary:
        root=Path(temporary);program=root/'reference';c_file=root/'driver.c'
        c_file.write_text(driver,encoding='utf-8',newline='\n')
        build=subprocess.run(['/usr/bin/gcc','-DL1_REFERENCE_ONLY','-std=c11','-O2','-Wall','-Wextra','-Werror',
            '-fsanitize=undefined','-fno-sanitize-recover=undefined',str(c_file),'-o',str(program)],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        require(build.returncode==0, '原C参考编译失败: '+build.stdout)
        actual=subprocess.run([str(program)],input=input_text,stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,text=True)
        output=folder/'run/out';output.mkdir(parents=True,exist_ok=True)
        (output/output_name).write_text(actual.stdout+actual.stderr,encoding='utf-8',newline='\n')
        require(actual.returncode==0, f'原C参考执行失败({actual.returncode}): {actual.stderr}')
    print(f'C reference    : {source} (本次原始输入，直接调用原C)')
    return actual.stdout.splitlines()

def c_reference(folder, banks, n, output_name='upt1_c_reference.log'):
    driver=r'''
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#define L1_REFERENCE_NO_MAIN
#include "SOURCE_INCLUDE"
int main(void) {
    int n; uint32_t input[1024], saved[1024], output[2048], old[2048];
    _Static_assert(sizeof(int)==4, "32-bit int required");
    if (scanf("%d",&n)!=1 || n>1024) return 2;
    for (int i=0;i<1024;i++) if (scanf("%" SCNx32,&input[i])!=1) return 2;
    for (int i=0;i<2048;i++) if (scanf("%" SCNx32,&output[i])!=1) return 2;
    memcpy(saved,input,sizeof(input)); memcpy(old,output,sizeof(output));
    int q=l1_branch2(input,output,n);
    if (q<0 || q>2*(n>0?n:0) || memcmp(saved,input,sizeof(input))) return 3;
    for (int i=q;i<2048;i++) if (old[i]!=output[i]) return 4;
    printf("%d\n",q);
    for (int i=0;i<2048;i++) printf("%08" PRIx32 "\n",output[i]);
    return 0;
}
'''
    initial=[banks[1+i%2][i//2] for i in range(2048)]
    text=str(n)+'\n'+'\n'.join(f'{x:08x}' for x in banks[0]+initial)+'\n'
    lines=run_reference(folder,Path(__file__).with_name('l1_branch2.c'),driver,text,output_name)
    require(len(lines)==2049,'原C完整输出数量不符')
    q=int(lines[0]);full=[int(x,16) for x in lines[1:]]
    return q,full

def require(ok,message):
    if not ok:raise ValueError(message)

def same(actual,wanted,label):
    if actual!=wanted:
        index=next((i for i,(a,b) in enumerate(zip(actual,wanted)) if a!=b),min(len(actual),len(wanted)))
        raise ValueError(f'{label}首差{index}: actual={actual[index:index+3]}, expected={wanted[index:index+3]}; 数量{len(actual)}/{len(wanted)}')

CHANNELS = (
    ('heavy', 'Heavy / UPT0', '', ((0, 0), (0, 1), (0, 2)), 1),
    ('medm', 'Medm / UPT1', 'upt1_', ((1, 0), (1, 4), (1, 5), (1, 6), (1, 7)), 1),
)
HEX = re.compile(r'[0-9a-fA-F]{1,8}')


def read_banks(folder: Path, prefix: str) -> list[list[int]]:
    banks = []
    for bank in range(16):
        path = folder / f'run/in/{prefix}udm_mb{bank}_init.hex'
        words = path.read_text(encoding='utf-8').split()
        require(len(words) == 1024 and all(HEX.fullmatch(word) for word in words),
                f'本次镜像缺字或含未知值: {path}')
        banks.append([int(word, 16) for word in words])
    return banks


def load_stream(path: Path) -> list[tuple[int, int, int, int]]:
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        parts = line.split()
        require(len(parts) == 4, f'日志字段不足: {path}: {line}')
        cycle, valid, word, ready = parts
        require(int(cycle) == len(rows), f'日志周期缺失或重复: {path}: {line}')
        require(valid in ('0', '1') and ready in ('0', '1'), f'握手含未知值: {path}: {line}')
        if valid == '1':
            require(HEX.fullmatch(word) is not None, f'有效数据含未知值: {path}: {line}')
            require(ready == '1', f'有效请求未被接受: {path}: {line}')
        rows.append((int(cycle), int(valid), int(word, 16) if HEX.fullmatch(word) else 0, int(ready)))
    require(bool(rows), f'日志没有实际观察: {path}')
    return rows


def beats(rows):
    return [(cycle, word) for cycle, valid, word, ready in rows if valid and ready]


def instructions(path: Path):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        require(len(fields) >= 3, f'指令日志不完整: {path}: {line}')
        cycle, pc = map(int, fields[:2])
        require(cycle == len(rows), f'指令日志周期缺失: {path}: {line}')
        rows.append((cycle, pc, int(fields[2], 16)))
    require(bool(rows), f'指令日志为空: {path}')
    return rows


def uctl_window(folder: Path, prefix: str):
    rows = instructions(folder / f'run/out/{prefix}uctl_inst.log')
    finish = [cycle for cycle, _, word in rows
              if word >> 63 == 0 and (word >> 37) & 31 == 15]
    require(len(finish) == 1, f'{prefix}UCTL必须恰好执行一次WS_SIMEND')
    return rows[0][0], finish[0]


def route_value(connections):
    return sum((source + 1) << (6 * dest) for dest, source in connections.items())


def check_routes(folder: Path, prefix: str, key: str):
    """核对本次执行的参数/工作路由；不由未记录的内部时序推定RAM写入。"""
    image = [int(word, 16) for word in
             (folder / f'run/in/{prefix}dsw_iram_init.hex').read_text(encoding='utf-8').split()]
    rows = instructions(folder / f'run/out/{prefix}dsw_inst.log')
    if key == 'heavy':
        work = {0: 20, 2: 1, 4: 20, 26: 0, 27: 2, 28: 3, 30: 4, 31: 5}
        wanted = [(slot, (route_value(work) >> (32 * slot)) & 0xffffffff)
                  for slot in range(14) if (route_value(work) >> (32 * slot)) & 0xffffffff]
        n_cfg = len(wanted)
        require([pc for _, pc, _ in rows[:n_cfg + 1]] == list(range(n_cfg + 1)), f'{prefix}DSW未按顺序建立静态路由')
        for cycle, pc, word in rows:
            require(0 <= pc <= n_cfg and word == image[pc], f'{prefix}DSW执行与本次镜像不符: C{cycle} PC{pc}')
        actual = []
        for word in image[:n_cfg]:
            require(word >> 63 == 0 and (word >> 37) & 31 == 0, f'{prefix}DSW配置并非立即数REG')
            actual.append((((word >> 32) & 31) - 16, word & 0xffffffff))
        same(actual, wanted, f'{prefix}Heavy三核静态工作路由')
        routes, route = [], 0
        for _, _, word in rows:
            routes.append(route)
            destination = (word >> 32) & 31
            if word >> 63 == 0 and (word >> 37) & 31 == 0 and 16 <= destination < 30:
                shift = 32 * (destination - 16)
                route = (route & ~(0xffffffff << shift)) | ((word & 0xffffffff) << shift)
        return rows[n_cfg][0], routes

    param = {26: 8, 1: 20, 8: 20, 12: 20, 14: 20}
    work = {26: 9, 0: 20, 10: 0, 12: 10, 13: 11, 14: 1, 15: 11,
            27: 12, 28: 13, 30: 14, 31: 15}
    require([pc for _, pc, _ in rows[:31]] == list(range(31)), f'{prefix}DSW未按原顺序建立路由')
    for cycle, pc, word in rows:
        require(0 <= pc < 31 and word == image[pc], f'{prefix}DSW执行与本次镜像不符: C{cycle} PC{pc}')
    order = [4, 5, 1, 2, 0, 3] + list(range(6, 14))
    wanted = [(slot, (route_value(param) >> (32 * slot)) & 0xffffffff) for slot in order]
    wanted += [(4, 0), (5, 0)]
    wanted += [(slot, (route_value(work) >> (32 * slot)) & 0xffffffff) for slot in range(14)]
    actual = []
    for word in image[:30]:
        require(word >> 63 == 0 and (word >> 37) & 31 == 0, f'{prefix}DSW配置并非立即数REG')
        actual.append((((word >> 32) & 31) - 16, word & 0xffffffff))
    same(actual, wanted, f'{prefix}参数及完整工作路由')
    # 指令日志是该拍执行的REG；下拍请求按此前已执行的SDO配置解释。
    routes = []
    route = 0
    for _, _, word in rows:
        routes.append(route)
        destination = (word >> 32) & 31
        if word >> 63 == 0 and (word >> 37) & 31 == 0 and 16 <= destination < 30:
            shift = 32 * (destination - 16)
            route = (route & ~(0xffffffff << shift)) | ((word & 0xffffffff) << shift)
    return rows[30][0], routes


def require_connection(routes, cycle, source, destination, name):
    require(cycle < len(routes), name + '请求超出DSW指令日志')
    selected = {dest for dest in range(74)
                if (routes[cycle] >> (6 * dest)) & 63 == source + 1}
    require(selected == {destination},
            f'{name} C{cycle} DI{source}写入/读取路由{selected} != DO{destination}')


def slot_updates(raw):
    result = []
    prefix = 0
    group = -1
    for value in raw:
        prefix = prefix + 1 if value == 0 else 0
        count = prefix if value == 0 else 1
        if count == 1:
            group += 1
        result.append((group, count, value))
    return result


def selected_beats(active, routes, destination):
    events = [(cycle, word) for source, stream in active.items() for cycle, word in stream
              if (routes[cycle] >> (6 * destination)) & 63 == source + 1]
    return sorted(events)


def check_instructions(folder, streams, prefix, key):
    """只核对本轮参与核，指令日志必须对应本次镜像且覆盖完整观察窗。"""
    label = 'Heavy核心' if key == 'heavy' else 'Medm核心'
    for core in ((0, 1, 2) if key == 'heavy' else (0, 4, 5, 6, 7)):
        cp = [int(word, 16) for word in
              (folder / f'run/in/{prefix}upu{core}_cp_iram_init.hex').read_text().split()]
        dp = ([int(word, 16) for word in
               (folder / f'run/in/{prefix}upu{core}_dp_iram_init.hex').read_text().split()]
              if core < 4 else None)
        rows = [line.split() for line in (folder / f'run/out/{prefix}upu{core}_inst.log').read_text().splitlines()
                if line.strip() and not line.lstrip().startswith('#')]
        require(len(rows) == len(streams[0]), f'{label} UPU{core}指令观察窗不足')
        for cycle, fields in enumerate(rows):
            require(len(fields) == (5 if dp is not None else 3), f'{label} UPU{core}指令格式错误')
            require(int(fields[0]) == cycle and cp[int(fields[1])] == int(fields[2], 16),
                    f'{label} UPU{core} CP与本次镜像不符：C{cycle}')
            if dp is not None:
                require(dp[int(fields[3])] == int(fields[4], 16),
                        f'{label} UPU{core} DP与本次镜像不符：C{cycle}')


def decode_address(address: int):
    require(address >> 26 == 0, f'非本例单bank地址模式: {address:08x}')
    mask = (address >> 10) & 0xffff
    require(mask == 0 or mask & (mask - 1) == 0, f'非本例单bank地址: {address:08x}')
    if mask == 0:
        require(address in (0, 1), f'零mask运输地址不是原0/1填充: {address:08x}')
        return None
    return mask.bit_length() - 1, address & 1023


def write_requests(addresses, data, port):
    result = []
    for cycle, address in beats(addresses):
        identity = decode_address(address)
        if identity is None:
            continue
        require(cycle < len(data) and data[cycle][1] == 1 and data[cycle][3] == 1,
                f'C{cycle} p{port}合法地址缺少同拍接受的数据')
        result.append((cycle, identity[0], identity[1], data[cycle][2]))
    return result


def check_placement(folder, prefix, key):
    """核对业务反馈落点；指令流与镜像绑定及独立C另行检查。"""
    image = lambda core, kind: [int(word, 16) for word in
        (folder / f'run/in/{prefix}upu{core}_{kind}_iram_init.hex').read_text().split()]
    if key == 'heavy':
        return ['Heavy UPU0：p0供数与k分类', 'Heavy UPU1：G0 count/G3 MB1地址双反馈与Q返回', 'Heavy UPU2：G1 LOR+G3 MAC无分支写MB2']
    word = image(5, 'cp')[42]
    require((word >> 36) & 63 == 26 and (word >> 18) & 7 == 2,
            'Medm count必须由UPU5 lane0 MAC反馈')
    for core in (6, 7):
        word = image(core, 'cp')[48]
        require(word & 7 == 2 and (word >> 18) & 7 == 2,
                f'Medm组地址必须由UPU{core}的R2 ADD反馈')
    return ['Medm UPU5 lane0：count MAC反馈', 'Medm UPU6/7 lane0：组地址ADD反馈']


def check_channel(folder, channel, banks):
    key, name, prefix, upus, interval = channel
    n_word = banks[3][0]
    n = n_word - (1 << 32) if n_word & (1 << 31) else n_word
    require(n <= 1024, f'{name}输入长度超过驻留容量')
    same(banks[3][1:3], [0x400, 0x800], name + '固定布局参数')
    raw = banks[0][:max(n, 0)]
    q, c_full = c_reference(folder, banks, n, prefix + 'c_reference.log')
    require(q % 2 == 0 and 0 <= q <= 2 * max(n, 0), name + '独立C长度不合法')
    start, finish = uctl_window(folder, prefix)
    route_ready, routes = check_routes(folder, prefix, key)
    streams = [load_stream(folder / f'run/out/{prefix}dsw_di{di}.log') for di in range(38)]
    end = min(rows[-1][0] for rows in streams)
    require(end >= finish, name + 'DSW观察未覆盖本侧UCTL结束')
    active = {di: beats(rows) for di, rows in enumerate(streams)}
    allowed = ({0,1,2,3,4,5,20} if key == 'heavy' else
               {0,1,8,9,10,11,12,13,14,15,20})
    for di in set(range(38)) - allowed:
        require(not active[di], f'{name}额外DSW DI{di}发布有效运输')
    read_beats = selected_beats(active, routes, 26)
    if key == 'heavy':
        expected_mra = [0x2000] + [0x400 + i for i in range(max(n, 0))]
        same([addr for _, addr in read_beats], expected_mra, name + '完整p0读请求')
        data_mra = read_beats[1:]
        if len(data_mra) > 1:
            require(all(b[0] - a[0] == 1 for a, b in zip(data_mra, data_mra[1:])),
                    name + '数据读请求不是每拍一项')
        reads = [(cycle, decode_address(address)) for cycle, address in read_beats]
        same([identity for _, identity in reads if identity is not None],
             [(3, 0)] + [(0, i) for i in range(max(n, 0))], name + '合法读取范围与顺序')
        for cycle, identity in reads:
            if identity is not None:
                require_connection(routes, cycle, 0, 26, name)
        same([value for _, value in active[20]], [n_word] + raw, name + 'p0完整读返回')
    else:
        packed = ((n - 1) << 16) & 0xffffffff
        prepare = [0x2000, 1, n - 1, packed, packed] if n > 0 else [0x2000, 0]
        same([value for _, value in active[8]], prepare, name + '参数及完整准备运输')
        addresses = ([1,16,1,1,2,2,2] + list(range(0x400, 0x400 + n)) if n > 0 else [1])
        same([value for _, value in active[9]], addresses, name + '准备及全部源读址')
        read_prepare = [(13, 1), (14, n - 1)] if n > 0 else [(13, 0)]
        same(read_beats, [(6, 0x2000)] + read_prepare +
             [(26 + i, 0x400 + i) for i in range(max(n, 0))], name + '完整一拍读请求')
        reads = [(cycle, None if address < 1024 else decode_address(address)) for cycle, address in read_beats]
        same([identity for _, identity in reads if identity is not None],
             [(3, 0)] + [(0, i) for i in range(max(n, 0))], name + '合法读取范围与顺序')
        for cycle, identity in reads:
            if identity is not None:
                require_connection(routes, cycle, 9 if identity[0] == 0 else 8, 26, name)
        same(active[20], [(8, n_word)] + [(28 + i, value) for i, value in enumerate(raw)],
             name + '逐项读请求与实际返回相位')
    check_instructions(folder, streams, prefix, key)
    core_feedbacks = check_placement(folder, prefix, key)
    pairs = slot_updates(raw)
    z = [int(value == 0) for value in raw]
    k = [value & previous for value, previous in zip(z, [0] + z)]
    counts = [count for _, count, _ in pairs]
    count_addresses = [0x800 + group for group, _, _ in pairs]
    if key == 'heavy':
        write_ports = (2, 3, 4, 5)
        expected = {2: count_addresses + [0x2003], 3: counts + [q],
                    4: [0x1000 + group for group, _, _ in pairs], 5: raw}
        for di, words in expected.items():
            same([value for _, value in active[di]], words, f'{name}DI{di}完整写流')
    else:
        expected = {0:k, 1:raw, 10:counts, 11:[1-value for value in k],
                    12:count_addresses+[0x2003], 13:counts+[q],
                    14:[0x1000+group for group, _, _ in pairs], 15:raw}
        phases = ((0,38),(1,43),(10,44),(11,44))
        write_ports = (12,13,14,15)
        first_write = 50
        for di, words in expected.items():
            same([value for _, value in active[di]], words, f'{name}DI{di}完整业务流')
        for di, first in phases:
            same([cycle for cycle, _ in active[di]], list(range(first, first + len(raw))),
                 f'{name}DI{di}逐项一拍相位')
        for di in write_ports:
            same([cycle for cycle, _ in active[di][:len(raw)]], list(range(first_write, first_write + len(raw))),
                 f'{name}DI{di}无填充双槽提交相位')
    ca,cd,va,vd = write_ports
    count_writes = write_requests(streams[ca], streams[cd], 1)
    value_writes = write_requests(streams[va], streams[vd], 2)
    same([(b, i, value) for _, b, i, value in count_writes],
         [(1, group, count) for group, count, _ in pairs] + [(3, 3, q)], name + '逐输入count更新及唯一Q')
    same([(b, i, value) for _, b, i, value in value_writes],
         [(2, group, value) for group, _, value in pairs], name + '逐输入value更新')
    count_cycles = [cycle for cycle, bank, _, _ in count_writes if bank == 1]
    value_cycles = [cycle for cycle, _, _, _ in value_writes]
    if key != 'heavy':
        same(count_cycles, value_cycles, name + '同项双槽请求周期')
    require(all(right - left == interval for left, right in zip(count_cycles, count_cycles[1:])),
            f'{name}count更新间隔未保持{interval}拍')
    require(all(right - left == interval for left, right in zip(value_cycles, value_cycles[1:])),
            f'{name}value更新间隔未保持{interval}拍')
    writes = sorted(count_writes + value_writes)
    q_cycle = count_writes[-1][0]
    require(not count_cycles or q_cycle > count_cycles[-1], name + 'Q先于最后当前槽更新')
    for cycle, _, _, _ in count_writes:
        require_connection(routes, cycle, ca, 27, name)
        require_connection(routes, cycle, cd, 28, name)
    for cycle, _, _, _ in value_writes:
        require_connection(routes, cycle, va, 30, name)
        require_connection(routes, cycle, vd, 31, name)

    # 只有接受的合法地址才改变逻辑内存；中间重复更新自然覆盖同一零组。
    memory = [row.copy() for row in banks]
    for _, bank, index, value in writes:
        memory[bank][index] = value
    expected = [row.copy() for row in banks]
    expected[1], expected[2], expected[3][3] = c_full[0::2], c_full[1::2], q
    for bank in range(16):
        same(memory[bank], expected[bank], f'{name}回放bank{bank}最终输出及逻辑保持')

    # 现有模型仅UPT0提供部分DO日志；完整比较所有已有目的端，不补造缺失观察。
    if not prefix:
        for path in sorted((folder / 'run/out').glob('dsw_do*.log')):
            dest = int(re.fullmatch(r'dsw_do(\d+)\.log', path.name)[1])
            output = load_stream(path)
            require(len(output) == len(streams[0]), f'{name}DO{dest}观察窗不同')
            same(beats(output), selected_beats(active, routes, dest), f'{name}DO{dest}完整目的端接受')
    last_activity = max(cycle for data in active.values() for cycle, _ in data)
    require(last_activity < finish and end - last_activity >= 32,
            name + '日志活动未结束或尾部静默不足32拍')
    e2e_end = max(cycle for cycle, _, _, _ in writes) + 1
    require(e2e_end <= finish, name + '本侧UCTL未覆盖全部写请求与Q')
    actual = [memory[1 + i % 2][i // 2] for i in range(q)] + [memory[3][3]]
    wanted = c_full[:q] + [q]
    matches = sum(a == b for a, b in zip(actual, wanted))
    return dict(status='通过', name=name, implementation=key, n=n, q=q, core_feedbacks=core_feedbacks,
                heavy_upu_count=sum(core < 4 for _, core in upus),
                medm_upu_count=sum(core >= 4 for _, core in upus),
                actual_return=memory[3][3], upu_count=len(set(upus)), used_upus=upus,
                bit_match=matches, bit_mismatch=len(wanted) - matches,
                comparison_scope=f'{q}项独立C有效输出及返回Q；全部逐输入更新、范围、配对、接受另查',
                e2e_start_cycle=start, e2e_end_cycle=e2e_end, e2e_delay=e2e_end - start,
                e2e_throughput=(e2e_end - start) / n if n > 0 else None,
                net_throughput=(count_cycles[-1] - count_cycles[0]) / (len(count_cycles) - 1)
                    if len(count_cycles) > 1 else None,
                expected_update_interval=interval, first_update_cycle=count_cycles[0] if count_cycles else None,
                last_update_cycle=count_cycles[-1] if count_cycles else None, return_cycle=q_cycle,
                uctl_finish_cycle=finish, route_ready_cycle=route_ready, observed_end_cycle=end,
                last_log_activity_cycle=last_activity, quiet_cycles=end - last_activity,
                read_requests=[(cycle, *identity) for cycle, identity in reads if identity is not None],
                accepted_write_requests=writes, logical_memory_replay=True,
                evidence='同次noVCD日志中DSW输入端接受的请求、设备读返回、独立C与逻辑输出回放；无物理RAM写沿或内部退休证明')


def print_result(result):
    def metric(value):
        return 'N/A' if value is None else f'{value:.10g}' if isinstance(value, float) else str(value)
    print(f"=== {result['name']} ===")
    print('比较范围：' + result.get('comparison_scope', '检查未完成'))
    print('bit_match     : ' + metric(result.get('bit_match')))
    print('bit_mismatch  : ' + metric(result.get('bit_mismatch')))
    if result.get('error'):
        print('ERROR: ' + result['error'])
    print('CHANNEL_RESULT: ' + ('PASS' if result['status'] == '通过' else 'FAIL'))
    print(f"=== PERFORMANCE ({result['name']}) ===")
    print("dtype          : uint32")
    heavy_n = result.get('heavy_upu_count')
    medm_n = result.get('medm_upu_count')
    if heavy_n is None or medm_n is None:
        used = set(result.get('used_upus') or ())
        heavy_n = sum(1 for _, core in used if 0 <= core < 4)
        medm_n = sum(1 for _, core in used if 4 <= core < 8)
    alu_n = heavy_n + 2 * medm_n
    print(f"alu count      : {alu_n} ({heavy_n} Heavy + {medm_n} Medm; {result['upu_count']} UPU cores)")
    if result['status'] == '通过':
        print('核型数量       : Heavy=' + metric(heavy_n) +
              ', Medm=' + metric(medm_n))
        print('核心反馈落点   : ' + '；'.join(result.get('core_feedbacks', [])))
    print('input num      : ' + metric(max(result['n'], 0) if 'n' in result else None))
    print('e2e start      : ' + metric(result.get('e2e_start_cycle')) + ' (本UPT UCTL首条指令日志)')
    print('e2e end        : ' + metric(result.get('e2e_end_cycle')) + ' (末合法写请求及Q接受拍+1)')
    print('e2e delay      : ' + metric(result.get('e2e_delay')) + ' cycles (日志请求观察边界)')
    print('e2e throughput : ' + metric(result.get('e2e_throughput')) + ' cyc/input')
    net_val = result.get('net_throughput')
    per_alu_val = net_val * alu_n if isinstance(net_val, (int, float)) and alu_n > 0 else None
    print('net throughput : ' + metric(net_val) + ' cyc/update')
    print('per-alu ii     : ' + metric(per_alu_val) + ' alu*cyc/update')
    if result['status'] == '通过':
        print(f"Q={result['q']}; UCTL WS_SIMEND={result['uctl_finish_cycle']}; 可见静默={result['quiet_cycles']}拍")
    print()


def save_public_artifacts(folder):
    source = Path(__file__).resolve().parent
    repo = next(parent for parent in source.parents if (parent / 'run_all.py').is_file())
    if folder != repo:
        return
    destination = repo / 'run/compiler-ai/l1/l1_branch2' / datetime.now(
        ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S-%f')
    destination.mkdir(parents=True, exist_ok=False)
    for relative in ('run/in', 'run/out'):
        shutil.copytree(folder / relative, destination / relative, ignore=shutil.ignore_patterns('*.vcd'))
    current = Path(os.environ.get('PUT_CASE_LOG') or folder / 'run/out/run_sim.log').resolve()
    if current.is_file() and current.is_relative_to(folder) and not current.is_relative_to(folder / 'run/out'):
        shutil.copy2(current, destination / 'simulation.log')
    for name in ('l1_branch2.v', 'l1_branch2.c', 'l1_branch2_check.py', 'l1_branch2_mapping.md'):
        if (source / name).is_file(): shutil.copy2(source / name, destination / name)
    print('case artifacts : ' + str(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--vcd-diagnostics', action='store_true', help='请求历史VCD诊断；当前两种新布局均不适用，会明确失败')
    args = parser.parse_args()
    folder = (args.root or args.directory or (Path.cwd() if (Path.cwd() / 'run/in').is_dir()
              else next(parent for parent in Path(__file__).resolve().parents
                        if (parent / 'run_all.py').is_file()))).resolve()
    atexit.register(save_public_artifacts, folder)
    output = folder / 'run/out'
    output.mkdir(parents=True, exist_ok=True)
    try:
        simulation = Path(os.environ.get('PUT_CASE_LOG') or (
            folder / 'simulation.log' if (folder / 'simulation.log').is_file() else output / 'run_sim.log'))
        simulation_text = simulation.read_text(encoding='utf-8')
        require('>> Simulation End' in simulation_text, '本次模型没有正常结束')
        require(not re.search(r'%Error|readmem.*(?:not found|error)', simulation_text, re.I),
                '模型报错或本次输入镜像缺失')
        heavy_banks, medm_banks = read_banks(folder, ''), read_banks(folder, 'upt1_')
        same(heavy_banks[0], medm_banks[0], '两套本次完整逻辑输入')
        same(heavy_banks[3][:3], medm_banks[3][:3], '两套本次N及布局')
        results = []
        for channel, banks in zip(CHANNELS, (heavy_banks, medm_banks)):
            try:
                result = check_channel(folder, channel, banks)
            except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError) as error:
                result = dict(status='失败', name=channel[1], implementation=channel[0],
                              upu_count=len(set(channel[3])), error=str(error))
            results.append(result)
            print_result(result)
        okay = all(result['status'] == '通过' for result in results)
        if okay:
            same([result['uctl_finish_cycle'] for result in results],
                 [results[0]['uctl_finish_cycle']] * 2, '两套UCTL共同结束观察点')
        summary = dict(status='通过' if okay else '失败', root=str(folder), channels=results,
                       bit_match=sum(result.get('bit_match', 0) for result in results),
                       bit_mismatch=sum(result.get('bit_mismatch', 0) for result in results),
                       scope='noVCD日志业务验收；本轮不证明物理RAM写沿、内部FIFO全空或内部退休')
        if args.vcd_diagnostics:
            raise ValueError('本轮两种核心布局均已变化，旧四拍/三拍VCD诊断不适用；完整日志检查仍已执行')
    except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError) as error:
        summary = dict(status='失败', error=str(error))
        print('ERROR: ' + str(error))
        okay = False
    (output / 'check-result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                            encoding='utf-8', newline='\n')
    print('=== SUMMARY ===')
    print('bit_match     : ' + str(summary.get('bit_match', 0)))
    print('bit_mismatch  : ' + str(summary.get('bit_mismatch', 0)))
    print('RESULT: ' + ('PASS' if okay else 'FAIL'))
    return int(not okay)


if __name__ == '__main__':
    raise SystemExit(main())
